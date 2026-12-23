from __future__ import annotations

import json
import logging
import re
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .constants import ANTERIOR_FDI, DEFAULT_LABEL_ALIASES
from .geometry import (
    ordered_line_direction,
    plane_offset_from_reference,
    point_to_plane_abs_distance,
)
from .markups import LineMarkup, PlaneMarkup, discover_markups, read_markup_file
from .tabular import finite_float, flag_is_one

LOGGER = logging.getLogger(__name__)


def parse_dataset_arg(text: str) -> tuple[str, Path]:
    parts = text.split("|", 1)
    if len(parts) != 2:
        raise ValueError('Dataset must be formatted as "NAME|PATH".')
    return parts[0].strip(), Path(parts[1].strip()).expanduser()


def parse_case_number(name: str) -> int | None:
    m = re.match(r"^\s*(\d+)", name)
    return int(m.group(1)) if m else None


def discover_cases(root: Path) -> list[Path]:
    cases = [
        p for p in root.iterdir()
        if p.is_dir() and (next(p.rglob("*.mrk.json"), None) is not None or next(p.rglob("*.dcm"), None) is not None)
    ]
    return sorted(
        cases,
        key=lambda p: (
            parse_case_number(p.name) is None,
            parse_case_number(p.name) if parse_case_number(p.name) is not None else 10**9,
            p.name,
        ),
    )


def make_case_id(dataset: str, folder_name: str, ordinal: int) -> str:
    n = parse_case_number(folder_name)
    return f"{dataset}_{n:03d}" if n is not None else f"{dataset}_{ordinal:04d}"


def _line_fields(prefix: str, line: LineMarkup | None) -> dict[str, Any]:
    fields: dict[str, Any] = {
        f"{prefix}_present": int(line is not None),
        f"{prefix}_length_mm": np.nan,
    }
    for endpoint_name in ("coronal", "apical"):
        for axis in ("x", "y", "z"):
            fields[f"{prefix}_{endpoint_name}_{axis}_lps_mm"] = np.nan
    if line is None:
        return fields
    p0, p1 = line.points_lps
    fields[f"{prefix}_length_mm"] = float(line.length_mm)
    for endpoint_name, point in (("coronal", p0), ("apical", p1)):
        for axis, value in zip(("x", "y", "z"), point):
            fields[f"{prefix}_{endpoint_name}_{axis}_lps_mm"] = float(value)
    return fields


def _plane_fields(plane: PlaneMarkup | None) -> dict[str, Any]:
    fields: dict[str, Any] = {
        "P_present": int(plane is not None),
        "P_center_is_arbitrary_in_plane": 1,
    }
    for key in ("point", "normal"):
        for axis in ("x", "y", "z"):
            fields[f"P_{key}_{axis}_lps"] = np.nan
    for r in range(3):
        for c in range(3):
            fields[f"P_orientation_{r}{c}"] = np.nan
    if plane is None:
        return fields
    for axis, value in zip(("x", "y", "z"), plane.point_lps):
        fields[f"P_point_{axis}_lps"] = float(value)
    for axis, value in zip(("x", "y", "z"), plane.normal_lps):
        fields[f"P_normal_{axis}_lps"] = float(value)
    if plane.orientation_lps is not None:
        for r in range(3):
            for c in range(3):
                fields[f"P_orientation_{r}{c}"] = float(plane.orientation_lps[r, c])
    return fields


def _get_point(row: dict[str, Any], prefix: str, endpoint: str) -> np.ndarray | None:
    vals = [row.get(f"{prefix}_{endpoint}_{axis}_lps_mm", np.nan) for axis in ("x", "y", "z")]
    arr = np.asarray(vals, dtype=np.float64)
    return arr if np.all(np.isfinite(arr)) else None


def build_tooth_level_labels(
    dataset_specs: list[tuple[str, Path]],
    overrides_csv: str | Path | None = None,
    aliases: dict | None = None,
    d_threshold_mm: float = 2.0,
    plane_tolerance_mm: float = 0.5,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Build one row per case and anterior tooth.

    Clinical conventions encoded:
    - L: root-surface longitudinal reference line, ordered coronal -> apical.
    - P: expert-selected maximal labiolingual/buccolingual diagnostic plane.
      Its in-plane center is not a meaningful target.
    - D: dehiscence chord, ordered coronal -> apical; D > 2 mm is positive.
    - F: fenestration chord; the file is created only when F is positive.
    - D/F were confirmed across P and adjacent planes.
    - Current labels concern the labial surface.
    """
    aliases = aliases or DEFAULT_LABEL_ALIASES
    rows: list[dict[str, Any]] = []
    qc: list[dict[str, Any]] = []
    cases_out: list[dict[str, Any]] = []

    override_df = pd.DataFrame()
    if overrides_csv:
        override_df = pd.read_csv(overrides_csv, dtype={"tooth_fdi": "Int64"})
        required = {"case_id", "tooth_fdi"}
        if not required.issubset(override_df.columns):
            raise ValueError(f"Overrides CSV needs columns: {sorted(required)}")

    for dataset, root in dataset_specs:
        case_dirs = discover_cases(root)
        for ordinal, case_dir in enumerate(case_dirs, start=1):
            case_id = make_case_id(dataset, case_dir.name, ordinal)
            by_key: dict[tuple[str, int], list[LineMarkup | PlaneMarkup]] = defaultdict(list)
            parse_errors = 0
            for path in discover_markups(case_dir):
                try:
                    records = read_markup_file(path, dataset=dataset, case_id=case_id, aliases=aliases)
                except Exception as exc:
                    parse_errors += 1
                    qc.append({
                        "dataset": dataset, "case_id": case_id, "tooth_fdi": pd.NA,
                        "severity": "ERROR", "code": "MARKUP_PARSE_FAILED",
                        "message": f"{path.name}: {type(exc).__name__}: {exc}",
                    })
                    continue
                for record in records:
                    if record.tooth_fdi is None:
                        qc.append({
                            "dataset": dataset, "case_id": case_id, "tooth_fdi": pd.NA,
                            "severity": "WARNING", "code": "UNPARSED_TOOTH",
                            "message": record.token,
                        })
                        continue
                    by_key[(record.prefix, int(record.tooth_fdi))].append(record)

            d_count = sum(bool(by_key.get(("D", tooth))) for tooth in ANTERIOR_FDI)
            p_count = sum(bool(by_key.get(("P", tooth))) for tooth in ANTERIOR_FDI)
            l_count = sum(bool(by_key.get(("L", tooth))) for tooth in ANTERIOR_FDI)
            # Conservative inference: G01 is a D/P/F annotation cohort if it
            # has near-complete D and P labels. Manual overrides take priority.
            annotation_complete_inferred = int(d_count >= 11 and p_count >= 11)

            cases_out.append({
                "dataset": dataset,
                "case_id": case_id,
                "case_folder": str(case_dir),
                "D_count": d_count,
                "F_count": sum(bool(by_key.get(("F", tooth))) for tooth in ANTERIOR_FDI),
                "L_count": l_count,
                "P_count": p_count,
                "annotation_complete_inferred": annotation_complete_inferred,
                "markup_parse_error_count": parse_errors,
            })

            for tooth in ANTERIOR_FDI:
                rec: dict[str, Any] = {
                    "dataset": dataset,
                    "case_id": case_id,
                    "case_folder": str(case_dir),
                    "tooth_fdi": tooth,
                    "surface_side": "labial",
                    "diagnostic_plane_rule": "expert_maximal_buccolingual",
                    "three_plane_confirmation": 1,
                    "D_threshold_mm": float(d_threshold_mm),
                    "F_length_definition": "euclidean_chord",
                    "D_length_definition": "euclidean_chord",
                    "L_definition": "root_surface_intersection_on_P_coronal_to_apical",
                    "annotation_complete": annotation_complete_inferred,
                }

                selected: dict[str, Any] = {}
                for prefix, expected_type in (("D", LineMarkup), ("F", LineMarkup), ("L", LineMarkup), ("P", PlaneMarkup)):
                    candidates = by_key.get((prefix, tooth), [])
                    if len(candidates) > 1:
                        qc.append({
                            "dataset": dataset, "case_id": case_id, "tooth_fdi": tooth,
                            "severity": "WARNING", "code": "DUPLICATE_LABEL",
                            "message": f"{prefix}{tooth}: {len(candidates)} records; first retained.",
                        })
                    selected[prefix] = next((x for x in candidates if isinstance(x, expected_type)), None)

                d = selected["D"]
                f = selected["F"]
                l = selected["L"]
                p = selected["P"]

                rec.update(_line_fields("D", d))
                rec.update(_line_fields("F", f))
                rec.update(_line_fields("L", l))
                rec.update(_plane_fields(p))

                # Presence/readability is unknown unless there is direct evidence.
                any_tooth_markup = any(x is not None for x in (d, f, l, p))
                rec["tooth_present"] = 1 if any_tooth_markup else pd.NA
                rec["tooth_readable"] = 1 if any_tooth_markup else pd.NA

                # Apply manual overrides before diagnostic label derivation.
                if not override_df.empty:
                    match = override_df[
                        (override_df["case_id"].astype(str) == case_id)
                        & (override_df["tooth_fdi"].astype("Int64") == tooth)
                    ]
                    if len(match) > 1:
                        raise ValueError(f"Duplicate override rows for {case_id}, tooth {tooth}")
                    if len(match) == 1:
                        for col, value in match.iloc[0].items():
                            if col not in {"case_id", "tooth_fdi"} and not pd.isna(value):
                                rec[col] = value

                d_length = finite_float(rec.get("D_length_mm"))
                d_present = flag_is_one(rec.get("D_present"))
                d_known = d_present and np.isfinite(d_length)
                rec["D_label_known"] = int(d_known)
                rec["D_positive"] = int(d_length > d_threshold_mm) if d_known else pd.NA
                rec["D_valid_zero"] = int(d_known and abs(d_length) < 1e-6)

                # Missing F is negative only in a complete, readable, present tooth.
                # Never use ``value or 0`` here: pd.NA has an ambiguous truth value.
                f_present = flag_is_one(rec.get("F_present"))
                f_length = finite_float(rec.get("F_length_mm"))
                complete_negative_context = (
                    flag_is_one(rec.get("annotation_complete"))
                    and flag_is_one(rec.get("tooth_present"))
                    and flag_is_one(rec.get("tooth_readable"))
                    and d_present
                    and flag_is_one(rec.get("P_present"))
                )
                f_known = (f_present and np.isfinite(f_length)) or (
                    (not f_present) and complete_negative_context
                )
                rec["F_label_known"] = int(f_known)
                rec["F_positive"] = (
                    int(f_present and f_length > 0.0) if f_known else pd.NA
                )
                if f_present and not np.isfinite(f_length):
                    qc.append({
                        "dataset": dataset, "case_id": case_id, "tooth_fdi": tooth,
                        "severity": "ERROR", "code": "F_PRESENT_WITHOUT_VALID_LENGTH",
                        "message": "F file exists but its length is missing or non-finite.",
                    })

                d_pos = rec["D_positive"]
                f_pos = rec["F_positive"]
                if pd.isna(d_pos) or pd.isna(f_pos):
                    rec["diagnosis_state"] = "unknown"
                elif int(d_pos) == 0 and int(f_pos) == 0:
                    rec["diagnosis_state"] = "N"
                elif int(d_pos) == 1 and int(f_pos) == 0:
                    rec["diagnosis_state"] = "D_only"
                elif int(d_pos) == 0 and int(f_pos) == 1:
                    rec["diagnosis_state"] = "F_only"
                else:
                    rec["diagnosis_state"] = "D_and_F"

                # By protocol, D and F recorded together are spatially separate;
                # connected defects are merged into a larger D and no separate F.
                rec["DF_relation_observed"] = (
                    "separate" if rec["diagnosis_state"] == "D_and_F"
                    else "not_directly_observed"
                )

                # Anchor used only to crop a tooth ROI, not as an anatomical center.
                anchor = None
                anchor_source = ""
                if l is not None:
                    anchor = l.points_lps.mean(axis=0)
                    anchor_source = "L_midpoint"
                elif d is not None:
                    anchor = d.points_lps.mean(axis=0)
                    anchor_source = "D_midpoint"
                elif p is not None:
                    anchor = p.point_lps
                    anchor_source = "P_arbitrary_center"
                if anchor is not None:
                    for axis, value in zip(("x", "y", "z"), anchor):
                        rec[f"anchor_{axis}_lps_mm"] = float(value)
                else:
                    for axis in ("x", "y", "z"):
                        rec[f"anchor_{axis}_lps_mm"] = np.nan
                rec["anchor_source"] = anchor_source

                # Plane-coordinate invariant checks and derived values.
                if p is not None and anchor is not None:
                    rec["P_offset_from_anchor_mm"] = plane_offset_from_reference(
                        p.point_lps, p.normal_lps, anchor
                    )
                else:
                    rec["P_offset_from_anchor_mm"] = np.nan

                if p is not None:
                    for prefix, line in (("D", d), ("F", f), ("L", l)):
                        if line is not None:
                            distances = point_to_plane_abs_distance(
                                line.points_lps, p.point_lps, p.normal_lps
                            )
                            rec[f"{prefix}_max_distance_to_P_mm"] = float(distances.max())
                            if distances.max() > plane_tolerance_mm:
                                qc.append({
                                    "dataset": dataset, "case_id": case_id, "tooth_fdi": tooth,
                                    "severity": "WARNING", "code": f"{prefix}_OFF_P_PLANE",
                                    "message": f"max distance={distances.max():.3f} mm",
                                })
                        else:
                            rec[f"{prefix}_max_distance_to_P_mm"] = np.nan
                else:
                    for prefix in ("D", "F", "L"):
                        rec[f"{prefix}_max_distance_to_P_mm"] = np.nan

                if d is None and annotation_complete_inferred:
                    qc.append({
                        "dataset": dataset, "case_id": case_id, "tooth_fdi": tooth,
                        "severity": "WARNING", "code": "MISSING_D_IN_COMPLETE_CASE",
                        "message": "Do not infer D-negative; verify missing tooth/readability/annotation.",
                    })
                if p is None and annotation_complete_inferred:
                    qc.append({
                        "dataset": dataset, "case_id": case_id, "tooth_fdi": tooth,
                        "severity": "WARNING", "code": "MISSING_P_IN_COMPLETE_CASE",
                        "message": "Plane label missing.",
                    })
                if f is not None and f.length_mm <= 0:
                    qc.append({
                        "dataset": dataset, "case_id": case_id, "tooth_fdi": tooth,
                        "severity": "ERROR", "code": "NONPOSITIVE_F_LENGTH",
                        "message": f"F length={f.length_mm}",
                    })

                rows.append(rec)

    labels = pd.DataFrame(rows)
    qc_df = pd.DataFrame(qc)
    cases_df = pd.DataFrame(cases_out)
    return labels, qc_df, cases_df



def build_raw_markup_audit(
    dataset_specs: list[tuple[str, Path]],
    aliases: dict | None = None,
) -> pd.DataFrame:
    """Return one row per parsed Markups node with clinical interpretation."""
    aliases = aliases or DEFAULT_LABEL_ALIASES
    rows: list[dict[str, Any]] = []
    role_map = {
        "L": "root_surface_longitudinal_reference_line",
        "P": "expert_maximal_buccolingual_diagnostic_plane",
        "D": "labial_dehiscence_coronal_to_apical_chord",
        "F": "labial_fenestration_coronal_to_apical_chord",
    }
    for dataset, root in dataset_specs:
        for ordinal, case_dir in enumerate(discover_cases(root), start=1):
            case_id = make_case_id(dataset, case_dir.name, ordinal)
            for path in discover_markups(case_dir):
                original_token = re.sub(r"\\.mrk\\.json$", "", path.name, flags=re.I)
                try:
                    records = read_markup_file(path, dataset=dataset, case_id=case_id, aliases=aliases)
                except Exception as exc:
                    rows.append({
                        "dataset": dataset,
                        "case_id": case_id,
                        "source_file": str(path),
                        "source_token": original_token,
                        "parse_status": "error",
                        "parse_error": f"{type(exc).__name__}: {exc}",
                    })
                    continue
                for record in records:
                    row: dict[str, Any] = {
                        "dataset": dataset,
                        "case_id": case_id,
                        "source_file": str(path),
                        "source_token": original_token,
                        "canonical_token": record.token,
                        "label_prefix": record.prefix,
                        "tooth_fdi": record.tooth_fdi,
                        "is_target_anterior_tooth": int(record.tooth_fdi in ANTERIOR_FDI),
                        "clinical_role": role_map.get(record.prefix, "unmapped"),
                        "parse_status": "ok",
                        "coordinate_system": "LPS",
                    }
                    if isinstance(record, LineMarkup):
                        row.update({
                            "markup_type": "Line",
                            "supervision_level": "ordered_two_endpoint_line",
                            "is_segmentation_ground_truth": 0,
                            "point_order": "coronal_to_apical" if record.prefix in {"L", "D", "F"} else "unspecified",
                            "length_mm": float(record.length_mm),
                            "points_lps_json": json.dumps(record.points_lps.tolist(), separators=(",", ":")),
                            "plane_point_lps_json": "",
                            "plane_normal_lps_json": "",
                            "P_center_in_plane_is_arbitrary": 0,
                        })
                    elif isinstance(record, PlaneMarkup):
                        row.update({
                            "markup_type": "Plane",
                            "supervision_level": "plane_pose_normal_and_offset",
                            "is_segmentation_ground_truth": 0,
                            "point_order": "",
                            "length_mm": np.nan,
                            "points_lps_json": "",
                            "plane_point_lps_json": json.dumps(record.point_lps.tolist(), separators=(",", ":")),
                            "plane_normal_lps_json": json.dumps(record.normal_lps.tolist(), separators=(",", ":")),
                            "P_center_in_plane_is_arbitrary": int(record.prefix == "P"),
                        })
                    rows.append(row)
    return pd.DataFrame(rows)


def save_label_outputs(
    labels: pd.DataFrame,
    qc: pd.DataFrame,
    cases: pd.DataFrame,
    out_dir: str | Path,
) -> None:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels.to_csv(out_dir / "tooth_labels.csv", index=False, encoding="utf-8-sig")
    qc.to_csv(out_dir / "annotation_qc.csv", index=False, encoding="utf-8-sig")
    cases.to_csv(out_dir / "case_annotation_summary.csv", index=False, encoding="utf-8-sig")

    summary = (
        labels.groupby(["dataset", "diagnosis_state"], dropna=False)
        .size()
        .reset_index(name="tooth_count")
    )
    summary.to_csv(out_dir / "diagnosis_summary.csv", index=False, encoding="utf-8-sig")
