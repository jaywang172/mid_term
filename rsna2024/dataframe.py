"""Load CSVs, reshape train labels to long form, merge coordinates and series metadata."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

SEVERITY_MAP = {"Normal/Mild": "normal_mild", "Moderate": "moderate", "Severe": "severe"}


def load_tables(data_dir: Path | str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    data_dir = Path(data_dir)
    train = pd.read_csv(data_dir / "train.csv")
    label = pd.read_csv(data_dir / "train_label_coordinates.csv")
    train_desc = pd.read_csv(data_dir / "train_series_descriptions.csv")
    test_desc = pd.read_csv(data_dir / "test_series_descriptions.csv")
    sub = pd.read_csv(data_dir / "sample_submission.csv")
    return train, label, train_desc, test_desc, sub


def reshape_train_row(row: pd.Series) -> pd.DataFrame:
    """Wide train.csv row -> long format (study_id, condition, level, severity)."""
    rows: dict = {"study_id": [], "condition": [], "level": [], "severity": []}
    for column, value in row.items():
        if column == "study_id" or pd.isna(value):
            continue
        parts = column.split("_")
        if len(parts) < 3:
            continue
        condition = " ".join(w.capitalize() for w in parts[:-2])
        level = parts[-2].capitalize() + "/" + parts[-1].capitalize()
        rows["study_id"].append(int(row["study_id"]))
        rows["condition"].append(condition)
        rows["level"].append(level)
        rows["severity"].append(value)
    return pd.DataFrame(rows)


def train_wide_to_long(train: pd.DataFrame) -> pd.DataFrame:
    chunks = []
    for _, row in train.iterrows():
        chunks.append(reshape_train_row(row))
    out = pd.concat(chunks, ignore_index=True)
    return out


def merge_train_labels_coordinates(
    train_long: pd.DataFrame,
    label: pd.DataFrame,
    train_desc: pd.DataFrame,
) -> pd.DataFrame:
    """Inner merge: labels + coordinates + series_description."""
    m = pd.merge(train_long, label, on=["study_id", "condition", "level"], how="inner")
    m = pd.merge(m, train_desc, on=["study_id", "series_id"], how="inner")
    return m


def add_row_id_and_image_path(df: pd.DataFrame, data_dir: Path | str) -> pd.DataFrame:
    """Add competition row_id slug and expected DICOM path for labeled instance."""
    data_dir = Path(data_dir)
    df = df.copy()
    cond_slug = df["condition"].str.lower().str.replace(r"\s+", "_", regex=True)
    level_slug = df["level"].str.lower().str.replace("/", "_", regex=False)
    df["row_id"] = df["study_id"].astype(str) + "_" + cond_slug + "_" + level_slug
    df["image_path"] = (
        data_dir
        / "train_images"
        / df["study_id"].astype(str)
        / df["series_id"].astype(str)
        / (df["instance_number"].astype(str) + ".dcm")
    ).astype(str)
    return df


def severity_to_id(series: pd.Series) -> pd.Series:
    s = series.map(SEVERITY_MAP)
    return s


def prepare_training_frame(data_dir: Path | str, filter_existing_files: bool = False) -> pd.DataFrame:
    """Full pipeline: wide train -> long -> merge labels -> row_id + paths -> severity codes."""
    data_dir = Path(data_dir)
    train, label, train_desc, _, _ = load_tables(data_dir)
    long_df = train_wide_to_long(train)
    merged = merge_train_labels_coordinates(long_df, label, train_desc)
    merged = add_row_id_and_image_path(merged, data_dir)
    merged["severity"] = merged["severity"].map(SEVERITY_MAP)
    merged = merged.dropna(subset=["severity"])
    if filter_existing_files:
        merged = merged[merged["image_path"].apply(lambda p: Path(p).is_file())].reset_index(drop=True)
    return merged


def analyze_label_uniqueness(merged: pd.DataFrame) -> pd.DataFrame:
    """Count rows per (study_id, condition, level) — duplicates indicate multiple series/instances."""
    g = merged.groupby(["study_id", "condition", "level"], as_index=False).size()
    g = g.rename(columns={"size": "n_annotation_rows"})
    return g


def train_csv_missingness(train: pd.DataFrame) -> pd.Series:
    """Per-column NaN rate for label columns."""
    label_cols = [c for c in train.columns if c != "study_id"]
    return train[label_cols].isna().mean().sort_values(ascending=False)
