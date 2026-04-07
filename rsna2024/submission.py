"""
Submission row_id alignment (train vs test).

Train: each labeled row in the merged table has a concrete
(study_id, condition, level) -> (series_id, instance_number, x, y).
So `row_id` maps to exactly one DICOM path for that annotation row.

Test: there are no coordinates. You must still emit one probability triple per
`row_id` in the hidden test `sample_submission`. Common strategies:

1. **Per-series slice model + aggregate**: Run the classifier on every slice in
   the series that matches the condition's typical modality (see
   `SERIES_FOR_CONDITION_KIND`), then aggregate (max/mean softmax) per
   (study, condition_kind, level). Mapping slice -> level without labels
   requires extra geometry (e.g. vertebral landmarking) or weak heuristics —
   document limitations in the thesis.

2. **Train-only baseline (not recommended as final)**: Duplicate predictions
   across slices and heuristically assign `row_id` levels; this does not align
   slice content with vertebral level on test.

Use `parse_row_id` and `row_id_from_parts` for consistent slug formatting.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Broad condition families -> which MRI series typically carries the signal (EDA should confirm).
CONDITION_KIND_TO_SERIES = {
    "neural_foraminal": {"Sagittal T1"},
    "subarticular": {"Axial T2"},
    "spinal_canal": {"Sagittal T2/STIR"},
}


def condition_to_kind(condition_slug: str) -> str:
    c = condition_slug.lower()
    if "neural_foraminal" in c:
        return "neural_foraminal"
    if "subarticular" in c:
        return "subarticular"
    if "spinal_canal" in c:
        return "spinal_canal"
    raise ValueError(f"Unknown condition slug: {condition_slug}")


def parse_row_id(row_id: str) -> tuple[int, str, str]:
    """Parse e.g. 12345_left_neural_foraminal_narrowing_l3_l4 -> (12345, left_neural_..., l3_l4)."""
    parts = row_id.strip().split("_")
    if len(parts) < 4:
        raise ValueError(f"Unexpected row_id format: {row_id}")
    study = int(parts[0])
    level = f"{parts[-2]}_{parts[-1]}"
    condition = "_".join(parts[1:-2])
    return study, condition, level


def row_id_from_parts(study_id: int, condition_snake: str, level_snake: str) -> str:
    """level_snake like l3_l4."""
    return f"{study_id}_{condition_snake}_{level_snake}"


def ensure_submission_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df[["row_id", "normal_mild", "moderate", "severe"]].copy()
    s = out[["normal_mild", "moderate", "severe"]].sum(axis=1)
    bad = (s <= 0).any() or out.isna().any().any()
    if bad:
        raise ValueError("Submission contains zeros/NaNs in probabilities")
    return out


def aggregate_duplicate_row_ids_max(sub: pd.DataFrame) -> pd.DataFrame:
    """If multiple rows per row_id (many slices), take max per class then renormalize rows to sum to 1."""
    g = sub.groupby("row_id", as_index=False)[["normal_mild", "moderate", "severe"]].max()
    vals = g[["normal_mild", "moderate", "severe"]].values.astype(np.float64)
    sums = vals.sum(axis=1, keepdims=True)
    sums = np.where(sums <= 0, 1.0, sums)
    vals = vals / sums
    out = g[["row_id"]].copy()
    out[["normal_mild", "moderate", "severe"]] = vals
    return out


def list_test_row_ids_from_sample(sample_path: Path | str) -> list[str]:
    s = pd.read_csv(sample_path)
    return s["row_id"].tolist()
