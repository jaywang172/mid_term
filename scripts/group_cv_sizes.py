#!/usr/bin/env python3
"""Print GroupKFold fold sizes (study-level groups) for merged training table."""

from __future__ import annotations

from rsna2024.config import get_data_dir
from rsna2024.dataframe import prepare_training_frame
from rsna2024.split import group_kfold_indices


def main():
    df = prepare_training_frame(get_data_dir(), filter_existing_files=False)
    folds = group_kfold_indices(df, n_splits=5, random_state=42)
    for i, (tr, va) in enumerate(folds):
        print(f"fold {i}: train {len(tr)} val {len(va)} unique val studies {df.iloc[va]['study_id'].nunique()}")
    print("total rows", len(df), "studies", df["study_id"].nunique())


if __name__ == "__main__":
    main()
