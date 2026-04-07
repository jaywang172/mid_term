"""完整 2D 訓練：scheduler、early stopping、可選 AMP、日誌與最佳檢查點。"""

from __future__ import annotations

import csv
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from rsna2024.evaluation import compute_metrics, format_metrics_table
from rsna2024.metrics import CLASS_WEIGHTS, competition_metric_batch, weighted_cross_entropy_logits


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class TrainConfig2D:
    epochs: int = 20
    batch_size: int = 8
    lr: float = 1e-3
    weight_decay: float = 1e-4
    scheduler: str = "cosine"  # cosine | step | onecycle | none
    warmup_epochs: int = 0
    early_stopping_patience: int = 5
    early_stopping_min_delta: float = 1e-5
    grad_clip_norm: float = 0.0
    use_amp: bool = False
    num_workers: int = 0
    seed: int = 42
    freeze_backbone: bool = False


def _scheduler(
    optimizer: torch.optim.Optimizer,
    cfg: TrainConfig2D,
    epochs: int,
    steps_per_epoch: int,
):
    if cfg.scheduler == "none":
        return None
    if cfg.scheduler == "cosine":
        eta_min = max(cfg.lr * 1e-3, 1e-7)
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=eta_min)
    if cfg.scheduler == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, epochs // 3), gamma=0.1)
    if cfg.scheduler == "onecycle":
        total_steps = max(1, epochs * steps_per_epoch)
        return torch.optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=cfg.lr,
            total_steps=total_steps,
            pct_start=0.1,
        )
    raise ValueError(cfg.scheduler)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    class_weights: torch.Tensor,
) -> dict[str, Any]:
    model.eval()
    ce_sum = 0.0
    n = 0
    probs_all = []
    y_all = []
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = weighted_cross_entropy_logits(logits, y, class_weights)
        ce_sum += loss.item() * x.size(0)
        n += x.size(0)
        probs_all.append(torch.softmax(logits, dim=1).cpu().numpy())
        y_all.append(y.cpu().numpy())
    probs_all = np.concatenate(probs_all, axis=0)
    y_all = np.concatenate(y_all, axis=0)
    y_all = y_all.astype(np.int64)
    val_ce = ce_sum / max(n, 1)
    wlog = competition_metric_batch(y_all, probs_all)
    extra = compute_metrics(y_all, probs_all)
    return {
        "loss_ce": float(val_ce),
        "weighted_logloss": float(wlog),
        **extra,
    }


def train_loop(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    cfg: TrainConfig2D,
    output_dir: Path,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    w = CLASS_WEIGHTS.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.cuda.amp.GradScaler() if cfg.use_amp and device.type == "cuda" else None

    sched = _scheduler(optimizer, cfg, cfg.epochs, len(train_loader))
    scheduler_step_each_batch = cfg.scheduler == "onecycle"

    history: list[dict[str, Any]] = []
    best_metric = float("inf")
    best_state: dict[str, Any] | None = None
    patience_counter = 0
    for epoch in range(cfg.epochs):
        model.train()
        total_loss = 0.0
        mcount = 0
        pbar = tqdm(train_loader, desc=f"epoch {epoch+1}/{cfg.epochs}")
        for x, y in pbar:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            if scaler is not None and device.type == "cuda":
                with torch.cuda.amp.autocast():
                    logits = model(x)
                    loss = weighted_cross_entropy_logits(logits, y, w)
                scaler.scale(loss).backward()
                if cfg.grad_clip_norm > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(x)
                loss = weighted_cross_entropy_logits(logits, y, w)
                loss.backward()
                if cfg.grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
                optimizer.step()
            if scheduler_step_each_batch and sched is not None:
                sched.step()
            total_loss += loss.item() * x.size(0)
            mcount += x.size(0)
        train_loss = total_loss / max(mcount, 1)

        metrics = evaluate_model(model, val_loader, device, w)
        if not scheduler_step_each_batch and sched is not None:
            sched.step()

        lr_now = optimizer.param_groups[0]["lr"]
        row: dict[str, Any] = {"epoch": epoch + 1, "train_loss_ce": train_loss, "lr": lr_now}
        for k, v in metrics.items():
            if k == "confusion_matrix":
                continue
            if k == "per_class_recall" and isinstance(v, dict):
                for kk, vv in v.items():
                    row[f"val_recall_{kk}"] = float(vv)
                continue
            if isinstance(v, (np.floating, np.integer, float, int)):
                row[f"val_{k}"] = float(v)
            else:
                row[f"val_{k}"] = v
        history.append(row)

        vm = metrics["weighted_logloss"]
        print(
            f"Epoch {epoch+1}: train_ce={train_loss:.5f} val_wlogloss={vm:.5f} "
            f"val_acc={metrics.get('accuracy', 0):.4f} lr={lr_now:.2e}"
        )

        if vm + cfg.early_stopping_min_delta < best_metric:
            best_metric = vm
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1

        if cfg.early_stopping_patience > 0 and patience_counter >= cfg.early_stopping_patience:
            print(f"Early stopping at epoch {epoch+1} (best val_wlogloss={best_metric:.6f})")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        torch.save(best_state, output_dir / "best_model.pth")

    # Save CSV history
    hist_path = output_dir / "history.csv"
    if history:
        keys = sorted({k for r in history for k in r.keys()})
        with open(hist_path, "w", newline="", encoding="utf-8") as f:
            wcsv = csv.DictWriter(f, fieldnames=keys)
            wcsv.writeheader()
            wcsv.writerows(history)

    # Final val metrics string
    final_metrics = evaluate_model(model, val_loader, device, CLASS_WEIGHTS.to(device))
    with open(output_dir / "val_metrics_final.json", "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in final_metrics.items() if k != "confusion_matrix"}, f, indent=2, ensure_ascii=False)
    if "confusion_matrix" in final_metrics:
        with open(output_dir / "confusion_matrix.json", "w", encoding="utf-8") as f:
            json.dump({"confusion_matrix": final_metrics["confusion_matrix"]}, f, indent=2)

    with open(output_dir / "metrics_report.txt", "w", encoding="utf-8") as f:
        f.write(format_metrics_table(final_metrics) + "\n")

    return {
        "best_val_weighted_logloss": best_metric,
        "history": history,
        "final_metrics": final_metrics,
    }
