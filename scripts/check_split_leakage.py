#!/usr/bin/env python3
"""Verify train/val split has no overlapping study_id."""

from __future__ import annotations

import os

from rsna2024.config import get_data_dir
from rsna2024.dataframe import prepare_training_frame
from rsna2024.split import train_val_split_by_study


def main():
    if os.environ.get("RSNA2024_DATA_DIR"):
        pass
    df = prepare_training_frame(get_data_dir(), filter_existing_files=False)
    tr, va = train_val_split_by_study(df, val_fraction=0.2, random_state=42)
    a = set(tr["study_id"].unique())
    b = set(va["study_id"].unique())
    assert not (a & b), "leakage: study overlap"
    print("no overlap; train studies", len(a), "val studies", len(b))


if __name__ == "__main__":
    main()
