#!/usr/bin/env python3
"""
依序訓練多個經典 2D backbone（輕量版：無 early stopping / 混淆矩陣日誌）。

完整管線（scheduler、early stopping、增強、混淆矩陣等）請用：
  scripts/train_2d_complete.py

範例：
  PYTHONPATH=. python scripts/train_classic_2d.py \\
    --series "Sagittal T2/STIR" \\
    --models resnet18,resnet34,efficientnet_b0 \\
    --epochs 2
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from rsna2024.config import get_data_dir
from rsna2024.dataframe import prepare_training_frame
from rsna2024.dataset import SliceClassificationDataset, default_image_transform
from rsna2024.metrics import CLASS_WEIGHTS, competition_metric_batch, weighted_cross_entropy_logits
from rsna2024.models import CLASSIC_2D_MODELS, build_model
from rsna2024.split import train_val_split_by_study


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=str, default=None)
    p.add_argument("--series", type=str, default="Sagittal T2/STIR")
    p.add_argument(
        "--models",
        type=str,
        default="resnet18,resnet34,efficientnet_b0,densenet121",
        help="Comma-separated names (see rsna2024.models.CLASSIC_2D_MODELS)",
    )
    p.add_argument("--all-classic", action="store_true", help=f"Train all: {','.join(CLASSIC_2D_MODELS)}")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--dicom-cache", action="store_true")
    p.add_argument("--max-samples", type=int, default=0, help="If >0, use only first N rows (smoke test)")
    p.add_argument("--output-dir", type=str, default=None)
    return p.parse_args()


def pick_device(explicit: str | None) -> torch.device:
    if explicit:
        return torch.device(explicit)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_one(
    model_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    len_train: int,
    device: torch.device,
    epochs: int,
    lr: float,
    series_description: str,
    output_root: Path,
) -> tuple[float, Path]:
    model = build_model(model_name, num_classes=3, pretrained=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    w = CLASS_WEIGHTS.to(device)
    best_metric = float("inf")
    for epoch in range(epochs):
        model.train()
        total = 0.0
        for x, y in tqdm(train_loader, desc=f"{model_name} train e{epoch+1}/{epochs}"):
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logits = model(x)
            loss = weighted_cross_entropy_logits(logits, y, w)
            loss.backward()
            opt.step()
            total += loss.item() * x.size(0)
        train_loss = total / max(len_train, 1)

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
        metric = competition_metric_batch(y_all, probs_all)
        print(f"  [{model_name}] epoch {epoch+1} train_loss={train_loss:.4f} val_wlogloss={metric:.5f}")
        best_metric = min(best_metric, metric)

    output_root.mkdir(parents=True, exist_ok=True)
    slug = series_description.replace("/", "_").replace(" ", "_")
    ckpt = output_root / f"{model_name}_series_{slug}.pth"
    torch.save(model.state_dict(), ckpt)
    return best_metric, ckpt


if __name__ == "__main__":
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
            f"No rows for series={args.series} with DICOM under {data_dir / 'train_images'}. "
            "Download data or use --max-samples with local subset."
        )

    train_df, val_df = train_val_split_by_study(frame, val_fraction=0.2, random_state=42)
    tfm = default_image_transform()
    use_cache = os.environ.get("RSNA2024_USE_DICOM_CACHE") == "1"
    train_ds = SliceClassificationDataset(train_df, transform=tfm, use_dicom_cache=use_cache)
    val_ds = SliceClassificationDataset(val_df, transform=tfm, use_dicom_cache=use_cache)

    device = pick_device(args.device)
    print("device:", device, "train", len(train_ds), "val", len(val_ds))

    names = list(CLASSIC_2D_MODELS) if args.all_classic else [s.strip() for s in args.models.split(",") if s.strip()]
    out_root = Path(args.output_dir) if args.output_dir else Path(__file__).resolve().parent.parent / "outputs" / "classic_runs"
    out_root.mkdir(parents=True, exist_ok=True)

    results: list[dict] = []
    for name in names:
        try:
            train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
            val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
            m, ckpt = train_one(
                name,
                train_loader,
                val_loader,
                len(train_ds),
                device,
                args.epochs,
                args.lr,
                args.series,
                out_root,
            )
            results.append({"model": name, "best_val_weighted_logloss": m, "checkpoint": str(ckpt)})
            print(f"saved {ckpt}")
        except Exception as e:  # pragma: no cover
            results.append({"model": name, "error": str(e)})
            print(f"FAILED {name}: {e}")

    payload = {
        "series": args.series,
        "epochs": args.epochs,
        "train_rows": len(train_ds),
        "val_rows": len(val_ds),
        "device": str(device),
        "runs": results,
        "time_utc": datetime.now(timezone.utc).isoformat(),
    }
    with open(out_root / "results.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print("wrote", out_root / "results.json")
