from __future__ import annotations

import hashlib
import json
import logging
import random
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import torch


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def set_seed(seed: int = 42, deterministic: bool = False) -> None:
    # Lazy import keeps label auditing usable before PyTorch is installed.
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def json_dump(data: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=_json_default)


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    raise TypeError(f"Cannot serialize {type(obj)!r}")


def stable_hash(text: str, salt: str = "") -> str:
    return hashlib.sha256(f"{salt}|{text}".encode("utf-8")).hexdigest()[:16]


def device_from_arg(value: str) -> "torch.device":
    import torch

    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def save_checkpoint(
    path: str | Path,
    model: "torch.nn.Module",
    optimizer: "torch.optim.Optimizer | None",
    epoch: int,
    best_metric: float,
    config: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> None:
    import torch

    payload = {
        "model": model.state_dict(),
        "epoch": int(epoch),
        "best_metric": float(best_metric),
        "config": config,
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    if extra:
        payload.update(extra)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)


def load_checkpoint(
    path: str | Path,
    model: "torch.nn.Module",
    optimizer: "torch.optim.Optimizer | None" = None,
    map_location: str | "torch.device" = "cpu",
    strict: bool = True,
) -> dict[str, Any]:
    import torch

    payload = torch.load(path, map_location=map_location)
    model.load_state_dict(payload["model"], strict=strict)
    if optimizer is not None and "optimizer" in payload:
        optimizer.load_state_dict(payload["optimizer"])
    return payload
