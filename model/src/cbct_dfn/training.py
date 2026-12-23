from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

import torch
from torch.utils.data import DataLoader

from .engine import append_log, run_epoch
from .utils import save_checkpoint

LOGGER = logging.getLogger(__name__)


def train_model(
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_fn: Callable,
    metric_fn: Callable | None,
    device: torch.device,
    out_dir: str | Path,
    config: dict,
    epochs: int,
    amp: bool = True,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "training_log.csv"
    best = float("inf")
    best_path = out_dir / "best.pt"
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=amp and device.type == "cuda")
    except TypeError:
        scaler = torch.cuda.amp.GradScaler(enabled=amp and device.type == "cuda")

    for epoch in range(1, epochs + 1):
        train_stats = run_epoch(
            model, train_loader, device, loss_fn,
            optimizer=optimizer, metric_fn=metric_fn, amp=amp, scaler=scaler,
        )
        val_stats = run_epoch(
            model, val_loader, device, loss_fn,
            optimizer=None, metric_fn=metric_fn, amp=amp,
        )
        if scheduler is not None:
            scheduler.step()

        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            **{f"train_{k}": v for k, v in train_stats.items()},
            **{f"val_{k}": v for k, v in val_stats.items()},
        }
        append_log(log_path, row)
        LOGGER.info("Epoch %d: train loss %.4f, val loss %.4f", epoch, train_stats["loss"], val_stats["loss"])

        save_checkpoint(
            out_dir / "last.pt",
            model, optimizer, epoch, best, config,
        )
        if val_stats["loss"] < best:
            best = val_stats["loss"]
            save_checkpoint(
                best_path,
                model, optimizer, epoch, best, config,
            )
    return best_path
