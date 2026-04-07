"""DICOM read + optional PNG cache under RSNA2024_CACHE_DIR."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np

try:
    import pydicom
except ImportError as e:  # pragma: no cover
    raise ImportError("Install pydicom: pip install pydicom") from e

try:
    from PIL import Image
except ImportError:
    Image = None  # type: ignore


def load_dicom_normalized(path: str | Path) -> np.ndarray:
    """Load single slice, min-max to uint8 grayscale (H, W)."""
    path = Path(path)
    ds = pydicom.dcmread(str(path))
    data = ds.pixel_array.astype(np.float32)
    data = data - np.min(data)
    if np.max(data) > 0:
        data = data / np.max(data)
    return (data * 255.0).astype(np.uint8)


def _cache_key_for_path(path: str | Path) -> str:
    p = os.path.abspath(str(path))
    return hashlib.sha256(p.encode()).hexdigest()[:24]


def get_cache_dir() -> Path:
    root = os.environ.get("RSNA2024_CACHE_DIR", "")
    if root:
        return Path(root).expanduser().resolve()
    return Path(__file__).resolve().parent.parent / ".rsna_cache"


def cached_png_path(dicom_path: str | Path) -> Path:
    cache = get_cache_dir() / "png"
    cache.mkdir(parents=True, exist_ok=True)
    return cache / f"{_cache_key_for_path(dicom_path)}.png"


def load_dicom_cached(dicom_path: str | Path, use_cache: bool | None = None) -> np.ndarray:
    """If RSNA2024_USE_DICOM_CACHE=1 or use_cache True, read PNG from cache when present."""
    dicom_path = Path(dicom_path)
    if use_cache is None:
        use_cache = os.environ.get("RSNA2024_USE_DICOM_CACHE", "0") == "1"
    if not use_cache or Image is None:
        return load_dicom_normalized(dicom_path)
    cpath = cached_png_path(dicom_path)
    if cpath.is_file():
        return np.array(Image.open(cpath).convert("L"))
    arr = load_dicom_normalized(dicom_path)
    Image.fromarray(arr).save(cpath)
    return arr


def resolve_instance_path(series_dir: str | Path, instance_number: int) -> Path:
    """Prefer `{instance}.dcm`; else match `*-{instance}.dcm` if any."""
    series_dir = Path(series_dir)
    cand = series_dir / f"{int(instance_number)}.dcm"
    if cand.is_file():
        return cand
    for p in series_dir.glob("*.dcm"):
        stem = p.stem
        parts = stem.split("-")
        try:
            if int(parts[-1]) == int(instance_number):
                return p
        except (ValueError, IndexError):
            continue
    return cand


def load_triplet_slices(
    series_dir: str | Path,
    center_instance: int,
    use_cache: bool | None = None,
) -> tuple[object, object, object]:
    """
    Return three uint8 HxW arrays: prev, center, next (same shape).
    Missing neighbors use duplicate of center.
    """
    series_dir = Path(series_dir)
    c = int(center_instance)
    paths = (resolve_instance_path(series_dir, c - 1), resolve_instance_path(series_dir, c), resolve_instance_path(series_dir, c + 1))
    arrs = []
    for p in paths:
        if p.is_file():
            arrs.append(load_dicom_cached(p, use_cache=use_cache))
        else:
            arrs.append(None)
    if arrs[1] is None:
        raise FileNotFoundError(f"Center slice missing: {paths[1]}")
    if arrs[0] is None:
        arrs[0] = arrs[1].copy()
    if arrs[2] is None:
        arrs[2] = arrs[1].copy()
    h, w = arrs[1].shape[:2]
    for i in (0, 2):
        if arrs[i].shape != arrs[1].shape:
            x = np.asarray(arrs[i])
            x = np.pad(x, ((0, max(0, h - x.shape[0])), (0, max(0, w - x.shape[1]))), mode="edge")[:h, :w]
            arrs[i] = x.astype(np.uint8)
    return arrs[0], arrs[1], arrs[2]


def list_dicom_instances(series_dir: str | Path) -> list[Path]:
    """Sorted list of .dcm paths (by numeric stem if possible)."""
    series_dir = Path(series_dir)
    if not series_dir.is_dir():
        return []
    files = [p for p in series_dir.iterdir() if p.suffix.lower() == ".dcm"]

    def sort_key(p: Path):
        stem = p.stem
        parts = stem.split("-")
        try:
            return int(parts[-1])
        except (ValueError, IndexError):
            return stem

    return sorted(files, key=sort_key)
