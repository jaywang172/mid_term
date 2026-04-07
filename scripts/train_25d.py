#!/usr/bin/env python3
"""
2.5D：相鄰三張切片（instance±1）堆成三通道，再接 ImageNet backbone。

  PYTHONPATH=. python scripts/train_25d.py --series "Axial T2" --model resnet18 --epochs 2
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from rsna2024.config import get_data_dir
from rsna2024.dataframe import prepare_training_frame
from rsna2024.dataset import Slice25DDataset, transform_25d
from rsna2024.metrics import CLASS_WEIGHTS, competition_metric_batch, weighted_cross_entropy_logits
from rsna2024.models import build_model
from rsna2024.split import train_val_split_by_study


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default=None)
    p.add_argument("--series", type=str, default="Sagittal T2/STIR")
    p.add_argument("--model", type=str, default="resnet18")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--dicom-cache", action="store_true")
    p.add_argument("--max-samples", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    if args.data_dir:
        os.environ["RSNA2024_DATA_DIR"] = args.data_dir
    if args.dicom_cache:
        os.environ["RSNA2024_USE_DICOM_CACHE"] = "1"

    data_dir = get_data_dir()
    frame = prepare_training_frame(data_dir, filter_existing_files=True)
    frame = frame[frame["series_description"] == args.series].reset_index(drop=True)
    if args.max_samples and args.max_samples > 0:
        frame = frame.iloc[: args.max_samples].reset_index(drop=True)
    if len(frame) == 0:
        raise SystemExit(
            f"No rows for series={args.series} with DICOM under {data_dir / 'train_images'}."
        )

    train_df, val_df = train_val_split_by_study(frame, val_fraction=0.2, random_state=42)
    tfm = transform_25d()
    use_cache = os.environ.get("RSNA2024_USE_DICOM_CACHE") == "1"
    train_ds = Slice25DDataset(train_df, transform=tfm, use_dicom_cache=use_cache)
    val_ds = Slice25DDataset(val_df, transform=tfm, use_dicom_cache=use_cache)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cpu" and torch.backends.mps.is_available():
        device = torch.device("mps")

    model = build_model(args.model, num_classes=3, pretrained=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    w = CLASS_WEIGHTS.to(device)

    out_dir = Path(__file__).resolve().parent.parent / "outputs" / "runs_25d"
    out_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for x, y in tqdm(train_loader, desc=f"25d train e{epoch+1}"):
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logits = model(x)
            loss = weighted_cross_entropy_logits(logits, y, w)
            loss.backward()
            opt.step()
            total += loss.item() * x.size(0)
        print("train loss (approx):", total / len(train_ds))

        model.eval()
        probs_all, y_all = [], []
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                logits = model(x)
                probs_all.append(torch.softmax(logits, dim=1).cpu().numpy())
                y_all.append(y.numpy())
        probs_all = np.concatenate(probs_all, axis=0)
        y_all = np.concatenate(y_all, axis=0)
        print("val weighted log loss (proxy):", competition_metric_batch(y_all, probs_all))

    slug = args.series.replace("/", "_").replace(" ", "_")
    ckpt = out_dir / f"{args.model}_25d_{slug}.pth"
    torch.save(model.state_dict(), ckpt)
    print("saved", ckpt)


if __name__ == "__main__":
    main()
