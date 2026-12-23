from __future__ import annotations

import csv
import logging
from collections import defaultdict
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .utils import save_checkpoint

LOGGER = logging.getLogger(__name__)


def move_to_device(batch: dict, device: torch.device) -> dict:
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in batch.items()
    }


def _scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except TypeError:
        return torch.cuda.amp.GradScaler(enabled=enabled)


def run_custom_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    step_fn: Callable,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    amp: bool = True,
    grad_clip: float | None = 5.0,
    scaler=None,
    epoch: int = 0,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    if scaler is None:
        scaler = _scaler(training and amp and device.type == "cuda")
    totals: dict[str, list[float]] = defaultdict(list)
    context = torch.enable_grad if training else torch.no_grad

    with context():
        pbar = tqdm(loader, leave=False)
        for batch in pbar:
            batch = move_to_device(batch, device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16 if device.type == "cuda" else torch.bfloat16,
                enabled=amp and device.type == "cuda",
            ):
                loss, parts = step_fn(model, batch, epoch, training)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}: {loss}")
            if training:
                scaler.scale(loss).backward()
                if grad_clip is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()

            totals["loss"].append(float(loss.detach().cpu()))
            for key, value in parts.items():
                if torch.is_tensor(value):
                    value = float(value.detach().cpu())
                if np.isfinite(value):
                    totals[key].append(float(value))
            pbar.set_postfix(loss=f"{np.mean(totals['loss']):.4f}")
    return {key: float(np.mean(values)) for key, values in totals.items() if values}


def append_csv(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def fit_custom(
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
    out_dir: str | Path,
    config: dict,
    epochs: int,
    train_step: Callable,
    val_step: Callable | None = None,
    *,
    amp: bool = True,
    start_epoch: int = 1,
) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / "training_log.csv"
    best_path = out / "best.pt"
    best = float("inf")
    scaler = _scaler(amp and device.type == "cuda")
    val_step = val_step or train_step

    for epoch in range(start_epoch, epochs + 1):
        train_stats = run_custom_epoch(
            model, train_loader, device, train_step,
            optimizer=optimizer, amp=amp, scaler=scaler, epoch=epoch,
        )
        val_stats = run_custom_epoch(
            model, val_loader, device, val_step,
            optimizer=None, amp=amp, epoch=epoch,
        )
        if scheduler is not None:
            scheduler.step()

        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            **{f"train_{k}": v for k, v in train_stats.items()},
            **{f"val_{k}": v for k, v in val_stats.items()},
        }
        append_csv(log_path, row)
        LOGGER.info(
            "Epoch %d/%d: train=%.5f val=%.5f",
            epoch, epochs, train_stats["loss"], val_stats["loss"],
        )
        save_checkpoint(out / "last.pt", model, optimizer, epoch, best, config)
        if val_stats["loss"] < best:
            best = val_stats["loss"]
            save_checkpoint(best_path, model, optimizer, epoch, best, config)
    return best_path
