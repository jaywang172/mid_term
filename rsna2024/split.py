"""Group-wise train/validation splits by study_id to avoid leakage."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, train_test_split


def unique_study_ids(df: pd.DataFrame) -> np.ndarray:
    return df["study_id"].unique()


def train_val_split_by_study(
    df: pd.DataFrame,
    val_fraction: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Single holdout: no study appears in both train and val."""
    studies = unique_study_ids(df)
    rng = np.random.default_rng(random_state)
    n_val = max(1, int(len(studies) * val_fraction))
    val_studies = set(rng.choice(studies, size=n_val, replace=False))
    mask = df["study_id"].isin(val_studies)
    return df.loc[~mask].reset_index(drop=True), df.loc[mask].reset_index(drop=True)


def group_kfold_indices(
    df: pd.DataFrame,
    n_splits: int = 5,
    random_state: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return list of (train_idx, val_idx) arrays for GroupKFold on study_id."""
    groups = df["study_id"].values
    gkf = GroupKFold(n_splits=n_splits)
    out: list[tuple[np.ndarray, np.ndarray]] = []
    for train_idx, val_idx in gkf.split(np.zeros(len(df)), groups=groups):
        out.append((train_idx, val_idx))
    return out


def stratified_group_split(
    df: pd.DataFrame,
    y_col: str,
    val_fraction: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Approximate stratification: split studies by majority label (simple heuristic)."""
    maj = df.groupby("study_id")[y_col].agg(lambda s: s.mode().iloc[0])
    studies = maj.index.values
    y_study = maj.values
    s_train, s_val = train_test_split(
        studies,
        test_size=val_fraction,
        random_state=random_state,
        stratify=y_study,
    )
    s_val_set = set(s_val)
    tr = df[df["study_id"].isin(set(s_train))].reset_index(drop=True)
    va = df[df["study_id"].isin(s_val_set)].reset_index(drop=True)
    return tr, va
