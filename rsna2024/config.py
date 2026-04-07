"""Paths: set RSNA2024_DATA_DIR to your competition root (contains train.csv, train_images/, ...)."""

from __future__ import annotations

import os
from pathlib import Path


def get_data_dir() -> Path:
    env = os.environ.get("RSNA2024_DATA_DIR", "")
    if env:
        return Path(env).expanduser().resolve()
    # Default: package parent (project root)
    return Path(__file__).resolve().parent.parent
