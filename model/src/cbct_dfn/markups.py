from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .constants import DEFAULT_LABEL_ALIASES
from .geometry import normalize_np, ras_to_lps


@dataclass
class LineMarkup:
    token: str
    prefix: str
    tooth_fdi: int | None
    points_lps: np.ndarray
    length_mm: float
    source_path: Path


@dataclass
class PlaneMarkup:
    token: str
    prefix: str
    tooth_fdi: int | None
    point_lps: np.ndarray
    normal_lps: np.ndarray
    orientation_lps: np.ndarray | None
    source_path: Path


def parse_token(filename: str) -> tuple[str, str, int | None]:
    token = re.sub(r"\.mrk\.json$", "", Path(filename).name, flags=re.I)
    match = re.match(r"^([A-Za-z]+)_?(\d{2,3})$", token)
    if not match:
        return token, "", None
    prefix = match.group(1).upper()
    digits = match.group(2)
    tooth = int(digits[:2]) if len(digits) >= 2 else None
    return token, prefix, tooth


def apply_alias(dataset: str, case_id: str, token: str, aliases: dict | None = None) -> str:
    aliases = aliases or DEFAULT_LABEL_ALIASES
    return aliases.get((dataset, case_id, token), token)


def _coordinate_system_name(value: Any) -> str:
    if isinstance(value, int):
        return "LPS" if value == 1 else "RAS"
    return str(value or "LPS").upper()


def _to_lps(points: np.ndarray, coordinate_system: str) -> np.ndarray:
    if coordinate_system == "RAS":
        return ras_to_lps(points)
    return points.astype(np.float64, copy=True)


def _defined_points(node: dict[str, Any]) -> np.ndarray:
    points = []
    for cp in node.get("controlPoints", []) or []:
        if str(cp.get("positionStatus", "defined")).lower() in {"undefined", "missing"}:
            continue
        pos = cp.get("position")
        if not isinstance(pos, list) or len(pos) != 3:
            continue
        xyz = np.asarray(pos, dtype=np.float64)
        if np.all(np.isfinite(xyz)):
            points.append(xyz)
    return np.asarray(points, dtype=np.float64)


def read_markup_file(
    path: str | Path,
    dataset: str = "",
    case_id: str = "",
    aliases: dict | None = None,
) -> list[LineMarkup | PlaneMarkup]:
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8-sig"))
    original_token, _, _ = parse_token(path.name)
    token = apply_alias(dataset, case_id, original_token, aliases)
    token, prefix, tooth = parse_token(token + ".mrk.json")
    records: list[LineMarkup | PlaneMarkup] = []

    for node in payload.get("markups", []) or []:
        markup_type = str(node.get("type", "")).lower()
        coord = _coordinate_system_name(node.get("coordinateSystem"))
        if markup_type == "line":
            points = _to_lps(_defined_points(node), coord)
            if points.shape != (2, 3):
                raise ValueError(f"{path}: Line requires exactly two defined points, got {points.shape}")
            length = None
            for measurement in node.get("measurements", []) or []:
                if str(measurement.get("name", "")).lower() == "length":
                    try:
                        length = float(measurement["value"])
                    except Exception:
                        pass
            if length is None or not math.isfinite(length):
                length = float(np.linalg.norm(points[1] - points[0]))
            records.append(LineMarkup(token, prefix, tooth, points, length, path))
        elif markup_type == "plane":
            point = np.asarray(node.get("center", []), dtype=np.float64)
            normal = np.asarray(node.get("normal", []), dtype=np.float64)
            if point.shape != (3,) or normal.shape != (3,):
                raise ValueError(f"{path}: Plane center/normal is incomplete.")
            point = _to_lps(point[None], coord)[0]
            normal = _to_lps(normal[None], coord)[0]
            normal = normalize_np(normal)
            orientation = node.get("orientation")
            orientation_arr = None
            if isinstance(orientation, list) and len(orientation) == 9:
                orientation_arr = np.asarray(orientation, dtype=np.float64).reshape(3, 3)
                if coord == "RAS":
                    flip = np.diag([-1.0, -1.0, 1.0])
                    orientation_arr = flip @ orientation_arr
            records.append(PlaneMarkup(token, prefix, tooth, point, normal, orientation_arr, path))
    return records


def discover_markups(case_dir: str | Path) -> list[Path]:
    return sorted(Path(case_dir).rglob("*.mrk.json"))
