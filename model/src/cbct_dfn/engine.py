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

LOGGER = logging.getLogger(__name__)


def move_batch_to_device(batch: dict, device: torch.device) -> dict:
    out = {}
    for key, value in batch.items():
        out[key] = value.to(device, non_blocking=True) if torch.is_tensor(value) else value
    return out


def _make_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except TypeError:  # older torch
        return torch.cuda.amp.GradScaler(enabled=enabled)


def run_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    loss_fn: Callable,
    optimizer: torch.optim.Optimizer | None = None,
    metric_fn: Callable | None = None,
    amp: bool = True,
    grad_clip: float | None = 5.0,
    scaler=None,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    if scaler is None:
        scaler = _make_scaler(enabled=amp and device.type == "cuda" and training)
    totals: dict[str, list[float]] = defaultdict(list)

    context = torch.enable_grad if training else torch.no_grad
    with context():
        pbar = tqdm(loader, leave=False)
        for batch in pbar:
            batch = move_batch_to_device(batch, device)
            if training:
                optimizer.zero_grad(set_to_none=True)

            with torch.autocast(
                device_type=device.type,
                dtype=torch.float16 if device.type == "cuda" else torch.bfloat16,
                enabled=amp and device.type == "cuda",
            ):
                outputs = model(batch["image"])
                loss, parts = loss_fn(outputs, batch)

            if training:
                scaler.scale(loss).backward()
                if grad_clip is not None:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()

            totals["loss"].append(float(loss.detach().cpu()))
            for key, value in parts.items():
                totals[key].append(float(value.detach().cpu()))

            if metric_fn is not None:
                metrics = metric_fn(outputs, batch)
                for key, value in metrics.items():
                    if np.isfinite(value):
                        totals[key].append(float(value))

            pbar.set_postfix(loss=f"{np.mean(totals['loss']):.4f}")

    return {key: float(np.mean(values)) for key, values in totals.items() if values}


def append_log(path: str | Path, row: dict[str, float | int | str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with open(path, "a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)
