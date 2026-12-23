from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from scipy import ndimage


@dataclass
class SupportFieldTargets:
    root_surface_mask: np.ndarray
    support_presence: np.ndarray
    support_distance_mm: np.ndarray
    support_thickness_mm: np.ndarray


def root_surface(root_mask: np.ndarray) -> np.ndarray:
    root = np.asarray(root_mask, dtype=bool)
    eroded = ndimage.binary_erosion(root, structure=ndimage.generate_binary_structure(3, 1))
    return root & ~eroded


def _signed_distance_and_normal(root_mask: np.ndarray, spacing_zyx_mm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    root = np.asarray(root_mask, dtype=bool)
    outside = ndimage.distance_transform_edt(~root, sampling=spacing_zyx_mm)
    inside = ndimage.distance_transform_edt(root, sampling=spacing_zyx_mm)
    signed = outside - inside
    gradients = np.gradient(signed, *spacing_zyx_mm, edge_order=1)
    normal = np.stack(gradients, axis=-1)
    norm = np.linalg.norm(normal, axis=-1, keepdims=True)
    normal = normal / np.maximum(norm, 1e-8)
    return signed.astype(np.float32), normal.astype(np.float32)


def derive_root_bone_support_field(
    root_mask: np.ndarray,
    bone_mask: np.ndarray,
    spacing_xyz_mm: Iterable[float],
    *,
    max_search_mm: float = 5.0,
    step_mm: float = 0.1,
    contact_threshold_mm: float = 0.3,
    chunk_size: int = 50000,
) -> SupportFieldTargets:
    """
    Derive a root-surface bone-support field from aligned 3D masks.

    The outward root normal is estimated from the signed root distance field.
    Bone is sampled along each surface normal. Outputs are dense 3D maps but are
    valid only where root_surface_mask == 1.
    """
    root = np.asarray(root_mask, dtype=bool)
    bone = np.asarray(bone_mask, dtype=bool)
    if root.shape != bone.shape:
        raise ValueError(f"root and bone shapes differ: {root.shape} vs {bone.shape}")

    spacing_xyz = np.asarray(list(spacing_xyz_mm), dtype=np.float64)
    if spacing_xyz.shape != (3,) or np.any(spacing_xyz <= 0):
        raise ValueError(f"Invalid spacing_xyz_mm: {spacing_xyz}")
    spacing_zyx = spacing_xyz[::-1]

    surface = root_surface(root)
    _, normal_zyx = _signed_distance_and_normal(root, spacing_zyx)
    points = np.argwhere(surface).astype(np.float64)
    normals = normal_zyx[surface].astype(np.float64)

    steps_mm = np.arange(0.0, max_search_mm + 0.5 * step_mm, step_mm, dtype=np.float64)
    distance = np.full(root.shape, max_search_mm, dtype=np.float32)
    thickness = np.zeros(root.shape, dtype=np.float32)
    support = np.zeros(root.shape, dtype=np.float32)

    for start in range(0, len(points), chunk_size):
        pts = points[start : start + chunk_size]
        nrm = normals[start : start + chunk_size]
        # Convert physical displacement along z,y,x to voxel displacement.
        offsets_vox = (
            nrm[:, None, :] * steps_mm[None, :, None] / spacing_zyx[None, None, :]
        )
        sample_points = pts[:, None, :] + offsets_vox
        coords = np.moveaxis(sample_points, -1, 0).reshape(3, -1)
        sampled = ndimage.map_coordinates(
            bone.astype(np.float32), coords, order=0, mode="constant", cval=0.0
        ).reshape(len(pts), len(steps_mm)) > 0.5

        any_bone = sampled.any(axis=1)
        first_idx = np.argmax(sampled, axis=1)
        first_dist = np.where(any_bone, steps_mm[first_idx], max_search_mm)

        # Contiguous bone thickness after the first encountered bone sample.
        contig = np.zeros(len(pts), dtype=np.float64)
        for i in range(len(pts)):
            if not any_bone[i]:
                continue
            segment = sampled[i, first_idx[i] :]
            false_idx = np.where(~segment)[0]
            run = false_idx[0] if len(false_idx) else len(segment)
            contig[i] = run * step_mm

        idx = tuple(pts.astype(int).T)
        distance[idx] = first_dist.astype(np.float32)
        thickness[idx] = contig.astype(np.float32)
        support[idx] = (first_dist <= contact_threshold_mm).astype(np.float32)

    return SupportFieldTargets(
        root_surface_mask=surface.astype(np.float32)[None],
        support_presence=support[None],
        support_distance_mm=distance[None],
        support_thickness_mm=thickness[None],
    )


def connected_defect_components(
    unsupported_surface_mask: np.ndarray,
    *,
    crest_contact_mask: np.ndarray | None = None,
    min_voxels: int = 3,
) -> list[dict]:
    """
    Label unsupported root-surface components.

    If a clinically curated crest_contact_mask is supplied, components touching
    it are classified as dehiscence; isolated components are fenestrations.
    Without a crest mask, lesion_type is 'unclassified_defect' to avoid an
    anatomically unsupported shortcut.
    """
    unsupported = np.asarray(unsupported_surface_mask, dtype=bool)
    structure = ndimage.generate_binary_structure(3, 2)
    labels, count = ndimage.label(unsupported, structure=structure)
    objects = ndimage.find_objects(labels)
    results: list[dict] = []
    crest = None if crest_contact_mask is None else np.asarray(crest_contact_mask, dtype=bool)

    for component_id in range(1, count + 1):
        mask = labels == component_id
        voxels = int(mask.sum())
        if voxels < min_voxels:
            continue
        coords = np.argwhere(mask)
        touches_crest = bool(crest is not None and np.any(mask & crest))
        lesion_type = (
            "dehiscence" if touches_crest
            else "fenestration" if crest is not None
            else "unclassified_defect"
        )
        results.append({
            "component_id": component_id,
            "lesion_type": lesion_type,
            "voxel_count": voxels,
            "touches_crest": touches_crest,
            "centroid_zyx": coords.mean(axis=0).tolist(),
            "bbox_min_zyx": coords.min(axis=0).tolist(),
            "bbox_max_zyx": coords.max(axis=0).tolist(),
        })
    return results
