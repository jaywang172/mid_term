#!/usr/bin/env python3
"""
完整 2D 訓練入口：study 切分、加權 CE、scheduler、early stopping、驗證指標、日誌、多序列／多模型。

範例（單一序列、兩個模型）：
  PYTHONPATH=. python scripts/train_2d_complete.py \\
    --series "Sagittal T2/STIR" --models resnet18,efficientnet_b0 \\
    --epochs 15 --scheduler cosine --early-stopping-patience 4 --augment

三種 MRI 序列各跑一輪：
  PYTHONPATH=. python scripts/train_2d_complete.py --series all --models resnet18 \\
    --epochs 10 --run-name exp1
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from rsna2024.config import get_data_dir
from rsna2024.dataframe import prepare_training_frame
from rsna2024.dataset import SliceClassificationDataset, default_image_transform, train_augment_transform
from rsna2024.models import CLASSIC_2D_MODELS, MRI_SERIES_ALL, build_model, freeze_backbone_train_head_only
from rsna2024.split import train_val_split_by_study
from rsna2024.training_2d import TrainConfig2D, set_seed, train_loop


def parse_args():
    p = argparse.ArgumentParser(description="RSNA 2024 full 2D training")
    p.add_argument("--data-dir", type=str, default=None)
    p.add_argument(
        "--series",
        type=str,
        default="Sagittal T2/STIR",
        help='MRI series_description, comma-separated, or "all" for T1/Axial/T2STIR',
    )
    p.add_argument("--models", type=str, default="resnet18,efficientnet_b0")
    p.add_argument("--all-models", action="store_true", help="Train every backbone in CLASSIC_2D_MODELS")
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument(
        "--scheduler",
        type=str,
        default="cosine",
        choices=("cosine", "step", "onecycle", "none"),
    )
    p.add_argument("--early-stopping-patience", type=int, default=5)
    p.add_argument("--early-stopping-min-delta", type=float, default=1e-5)
    p.add_argument("--grad-clip", type=float, default=0.0, help="0 = disabled")
    p.add_argument("--amp", action="store_true", help="CUDA mixed precision only")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--dicom-cache", action="store_true")
    p.add_argument("--augment", action="store_true", help="Random crop/flip/rotation on train set")
    p.add_argument("--weighted-sampler", action="store_true", help="Balance classes by sampling")
    p.add_argument("--freeze-backbone", action="store_true", help="Train classifier head only")
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--val-fraction", type=float, default=0.2)
    p.add_argument("--output-root", type=str, default=None, help="Default: outputs/train2d_runs/<timestamp>")
    p.add_argument("--run-name", type=str, default="", help="Subfolder under output-root")
    return p.parse_args()


def pick_device(explicit: str | None) -> torch.device:
    if explicit:
        return torch.device(explicit)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def parse_series_list(s: str) -> list[str]:
    s = s.strip()
    if s.lower() == "all":
        return list(MRI_SERIES_ALL)
    return [x.strip() for x in s.split(",") if x.strip()]


def make_loaders(
    train_df,
    val_df,
    batch_size: int,
    num_workers: int,
    augment: bool,
    use_cache: bool,
    weighted_sampler: bool,
):
    train_tf = train_augment_transform() if augment else default_image_transform()
    val_tf = default_image_transform()
    train_ds = SliceClassificationDataset(train_df, transform=train_tf, use_dicom_cache=use_cache)
    val_ds = SliceClassificationDataset(val_df, transform=val_tf, use_dicom_cache=use_cache)

    if weighted_sampler:
        counts = train_df["severity"].value_counts()
        inv = {c: 1.0 / counts[c] for c in counts.index}
        w = train_df["severity"].map(inv).values.astype(np.float64)
        sampler = WeightedRandomSampler(torch.from_numpy(w), len(w), replacement=True)
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            pin_memory=False,
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=False,
        )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )
    return train_loader, val_loader, train_ds, val_ds


def main():
    args = parse_args()
    if args.data_dir:
        os.environ["RSNA2024_DATA_DIR"] = args.data_dir
    if args.dicom_cache:
        os.environ["RSNA2024_USE_DICOM_CACHE"] = "1"

    set_seed(args.seed)
    data_dir = get_data_dir()
    device = pick_device(args.device)
    use_cache = os.environ.get("RSNA2024_USE_DICOM_CACHE") == "1"

    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    root = Path(args.output_root) if args.output_root else Path(__file__).resolve().parent.parent / "outputs" / "train2d_runs"
    run_dir = root / (args.run_name.strip() or f"run_{ts}")
    run_dir.mkdir(parents=True, exist_ok=True)

    series_list = parse_series_list(args.series)
    model_names = list(CLASSIC_2D_MODELS) if args.all_models else [m.strip() for m in args.models.split(",") if m.strip()]

    cfg = TrainConfig2D(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        scheduler=args.scheduler,
        early_stopping_patience=args.early_stopping_patience,
        early_stopping_min_delta=args.early_stopping_min_delta,
        grad_clip_norm=args.grad_clip,
        use_amp=args.amp and device.type == "cuda",
        num_workers=args.num_workers,
        seed=args.seed,
        freeze_backbone=args.freeze_backbone,
    )

    meta = {
        "args": vars(args),
        "train_config": cfg.__dict__.copy(),
        "data_dir": str(data_dir),
        "device": str(device),
        "series": series_list,
        "models": model_names,
        "time_utc": datetime.now(timezone.utc).isoformat(),
    }
    with open(run_dir / "run_config.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    all_results: list[dict] = []

    for ser in series_list:
        frame = prepare_training_frame(data_dir, filter_existing_files=True)
        frame = frame[frame["series_description"] == ser].reset_index(drop=True)
        if args.max_samples and args.max_samples > 0:
            frame = frame.iloc[: args.max_samples].reset_index(drop=True)
        if len(frame) == 0:
            print(f"SKIP series={ser}: no rows with DICOM")
            continue

        train_df, val_df = train_val_split_by_study(frame, val_fraction=args.val_fraction, random_state=args.seed)
        train_loader, val_loader, train_ds, val_ds = make_loaders(
            train_df,
            val_df,
            args.batch_size,
            args.num_workers,
            args.augment,
            use_cache,
            args.weighted_sampler,
        )
        print(f"\n=== Series: {ser} | train={len(train_ds)} val={len(val_ds)} ===\n")

        for model_name in model_names:
            slug_ser = ser.replace("/", "_").replace(" ", "_")
            out = run_dir / f"{slug_ser}__{model_name}"
            out.mkdir(parents=True, exist_ok=True)
            try:
                model = build_model(model_name, num_classes=3, pretrained=True).to(device)
                if args.freeze_backbone:
                    freeze_backbone_train_head_only(model, model_name)
                result = train_loop(model, train_loader, val_loader, device, cfg, out)
                torch.save(model.state_dict(), out / "final_model.pth")
                summary = {
                    "series": ser,
                    "model": model_name,
                    "best_val_weighted_logloss": result["best_val_weighted_logloss"],
                    "output_dir": str(out),
                }
                all_results.append(summary)
                print(f"Done {ser} / {model_name}: best val_wlogloss={summary['best_val_weighted_logloss']:.6f}")
            except Exception as e:
                print(f"FAILED {ser} / {model_name}: {e}")
                all_results.append({"series": ser, "model": model_name, "error": str(e)})

    with open(run_dir / "summary_all.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nAll runs saved under: {run_dir}")


if __name__ == "__main__":
    main()
