"""PyTorch Dataset for single-slice classification."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from torchvision import transforms

from rsna2024.dicom_io import load_dicom_cached, load_dicom_normalized, load_triplet_slices

LABEL_TO_IDX = {"normal_mild": 0, "moderate": 1, "severe": 2}


def default_image_transform(image_size: int = 224) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Lambda(lambda x: x if isinstance(x, np.ndarray) else np.array(x)),
            transforms.ToPILImage(),
            transforms.Resize((image_size, image_size)),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
        ]
    )


def train_augment_transform(
    image_size: int = 224,
    random_crop_pad: int = 16,
    flip_p: float = 0.5,
    rot_deg: float = 7.0,
) -> transforms.Compose:
    """訓練集增強：輕量旋轉／翻轉／隨機裁切（MRI 不宜過強）。"""
    return transforms.Compose(
        [
            transforms.Lambda(lambda x: x if isinstance(x, np.ndarray) else np.array(x)),
            transforms.ToPILImage(),
            transforms.Resize((image_size + random_crop_pad, image_size + random_crop_pad)),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(p=flip_p),
            transforms.RandomRotation(degrees=rot_deg),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
        ]
    )


class SliceClassificationDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        transform: transforms.Compose | None = None,
        label_col: str = "severity",
        path_col: str = "image_path",
        use_dicom_cache: bool | None = None,
    ):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform or default_image_transform()
        self.label_col = label_col
        self.path_col = path_col
        self.use_dicom_cache = use_dicom_cache

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        path = row[self.path_col]
        if self.use_dicom_cache:
            img = load_dicom_cached(path, use_cache=True)
        else:
            img = load_dicom_normalized(path)
        if self.transform:
            img = self.transform(img)
        lab = row[self.label_col]
        if isinstance(lab, str):
            y = LABEL_TO_IDX[lab]
        else:
            y = int(lab)
        return img, torch.tensor(y, dtype=torch.long)


def transform_25d(image_size: int = 224) -> transforms.Compose:
    """三張切片 stacked 為 HWC uint8（三通道），不做灰階複製。"""
    return transforms.Compose(
        [
            transforms.ToPILImage(),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ]
    )


class Slice25DDataset(Dataset):
    """以 instance_number 為中心，取相鄰切片組成 3 通道輸入。"""

    def __init__(
        self,
        frame: pd.DataFrame,
        transform: transforms.Compose | None = None,
        label_col: str = "severity",
        path_col: str = "image_path",
        instance_col: str = "instance_number",
        use_dicom_cache: bool | None = None,
    ):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform or transform_25d()
        self.label_col = label_col
        self.path_col = path_col
        self.instance_col = instance_col
        self.use_dicom_cache = use_dicom_cache

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int):
        row = self.frame.iloc[index]
        series_dir = Path(row[self.path_col]).parent
        inst = int(row[self.instance_col])
        prev, center, nxt = load_triplet_slices(series_dir, inst, use_cache=self.use_dicom_cache)
        hwc = np.stack([prev, center, nxt], axis=-1)
        if self.transform:
            img = self.transform(hwc)
        lab = row[self.label_col]
        if isinstance(lab, str):
            y = LABEL_TO_IDX[lab]
        else:
            y = int(lab)
        return img, torch.tensor(y, dtype=torch.long)


def collate_skip_bad_paths(dataset: SliceClassificationDataset, indices: list[int]):
    """Optional: filter rows where file missing (call before DataLoader)."""
    keep = []
    for i in indices:
        p = Path(dataset.frame.iloc[i][dataset.path_col])
        if p.is_file():
            keep.append(i)
    return dataset.frame.iloc[keep].reset_index(drop=True)
