from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F


EPS = 1e-8


def normalize_np(v: np.ndarray, eps: float = EPS) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    if n < eps:
        raise ValueError("Cannot normalize a near-zero vector.")
    return v / n


def normalize_torch(v: torch.Tensor, dim: int = -1, eps: float = EPS) -> torch.Tensor:
    return v / v.norm(dim=dim, keepdim=True).clamp_min(eps)


def ras_to_lps(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64).copy()
    points[..., 0] *= -1
    points[..., 1] *= -1
    return points


def plane_signed_distance(points: np.ndarray, plane_point: np.ndarray, normal: np.ndarray) -> np.ndarray:
    normal = normalize_np(normal)
    return (np.asarray(points) - np.asarray(plane_point)) @ normal


def point_to_plane_abs_distance(points: np.ndarray, plane_point: np.ndarray, normal: np.ndarray) -> np.ndarray:
    return np.abs(plane_signed_distance(points, plane_point, normal))


def plane_offset_from_reference(
    plane_point: np.ndarray,
    normal: np.ndarray,
    reference_point: np.ndarray,
) -> float:
    normal = normalize_np(normal)
    return float(np.dot(normal, np.asarray(plane_point) - np.asarray(reference_point)))


def canonical_point_on_plane(
    reference_point: np.ndarray,
    plane_point: np.ndarray,
    normal: np.ndarray,
) -> np.ndarray:
    """Project a reference point orthogonally onto a plane."""
    normal = normalize_np(normal)
    signed = np.dot(np.asarray(reference_point) - np.asarray(plane_point), normal)
    return np.asarray(reference_point, dtype=np.float64) - signed * normal


def sign_invariant_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    a = normalize_np(a)
    b = normalize_np(b)
    cos = float(np.clip(abs(np.dot(a, b)), -1.0, 1.0))
    return float(np.degrees(np.arccos(cos)))


def ordered_line_direction(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    if points.shape != (2, 3):
        raise ValueError(f"Expected line points shape (2,3), got {points.shape}")
    return normalize_np(points[1] - points[0])


def choose_inplane_basis(
    normal: np.ndarray,
    longitudinal_hint: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Return (u, v, n), where v is the coronal-to-apical image direction and
    u is the transverse in-plane direction. All vectors are in LPS coordinates.

    If the longitudinal hint is degenerate or nearly parallel to n, a stable
    world-axis fallback is used.
    """
    n = normalize_np(normal)
    candidates: list[np.ndarray] = []
    if longitudinal_hint is not None:
        candidates.append(np.asarray(longitudinal_hint, dtype=np.float64))
    # Prefer superior-inferior, then anterior-posterior, then left-right.
    candidates.extend([
        np.array([0.0, 0.0, 1.0]),
        np.array([0.0, 1.0, 0.0]),
        np.array([1.0, 0.0, 0.0]),
    ])
    v = None
    for candidate in candidates:
        projected = candidate - np.dot(candidate, n) * n
        if np.linalg.norm(projected) > 1e-5:
            v = normalize_np(projected)
            break
    if v is None:
        raise RuntimeError("Failed to construct an in-plane basis.")
    u = normalize_np(np.cross(v, n))
    # Re-orthogonalize v to minimize numerical drift.
    v = normalize_np(np.cross(n, u))
    return u, v, n


def physical_to_continuous_index(
    points_lps: np.ndarray,
    origin: Iterable[float],
    spacing: Iterable[float],
    direction: Iterable[float],
) -> np.ndarray:
    """
    Vectorized LPS physical point -> continuous SimpleITK index (x,y,z).
    """
    points = np.asarray(points_lps, dtype=np.float64)
    origin = np.asarray(origin, dtype=np.float64)
    spacing = np.asarray(spacing, dtype=np.float64)
    direction = np.asarray(direction, dtype=np.float64).reshape(3, 3)
    inv_direction = np.linalg.inv(direction)
    return ((points - origin) @ inv_direction.T) / spacing


def continuous_index_to_physical(
    indices_xyz: np.ndarray,
    origin: Iterable[float],
    spacing: Iterable[float],
    direction: Iterable[float],
) -> np.ndarray:
    indices = np.asarray(indices_xyz, dtype=np.float64)
    origin = np.asarray(origin, dtype=np.float64)
    spacing = np.asarray(spacing, dtype=np.float64)
    direction = np.asarray(direction, dtype=np.float64).reshape(3, 3)
    return origin + (indices * spacing) @ direction.T


def index_xyz_to_normalized(
    indices_xyz: np.ndarray,
    size_xyz: Iterable[int],
    align_corners: bool = True,
) -> np.ndarray:
    idx = np.asarray(indices_xyz, dtype=np.float64)
    size = np.asarray(size_xyz, dtype=np.float64)
    if align_corners:
        denom = np.maximum(size - 1.0, 1.0)
        return 2.0 * idx / denom - 1.0
    return 2.0 * (idx + 0.5) / size - 1.0


def normalized_to_index_xyz(
    normalized_xyz: np.ndarray,
    size_xyz: Iterable[int],
    align_corners: bool = True,
) -> np.ndarray:
    norm = np.asarray(normalized_xyz, dtype=np.float64)
    size = np.asarray(size_xyz, dtype=np.float64)
    if align_corners:
        return (norm + 1.0) * np.maximum(size - 1.0, 1.0) / 2.0
    return ((norm + 1.0) * size - 1.0) / 2.0


def gaussian_heatmap_3d(
    shape_zyx: tuple[int, int, int],
    center_xyz: np.ndarray,
    sigma_vox: float,
) -> np.ndarray:
    z, y, x = np.indices(shape_zyx, dtype=np.float32)
    cx, cy, cz = map(float, center_xyz)
    d2 = (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2
    return np.exp(-0.5 * d2 / max(sigma_vox**2, EPS)).astype(np.float32)


def gaussian_heatmap_2d(
    shape_hw: tuple[int, int],
    center_xy: np.ndarray,
    sigma_px: float,
) -> np.ndarray:
    y, x = np.indices(shape_hw, dtype=np.float32)
    cx, cy = map(float, center_xy)
    d2 = (x - cx) ** 2 + (y - cy) ** 2
    return np.exp(-0.5 * d2 / max(sigma_px**2, EPS)).astype(np.float32)


def soft_argmax_2d(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Return x,y coordinates in pixel units for B,C,H,W logits."""
    if logits.ndim != 4:
        raise ValueError("Expected B,C,H,W logits.")
    b, c, h, w = logits.shape
    probs = torch.softmax(logits.flatten(2) / temperature, dim=-1)
    ys = torch.arange(h, device=logits.device, dtype=logits.dtype)
    xs = torch.arange(w, device=logits.device, dtype=logits.dtype)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    gx = grid_x.flatten()
    gy = grid_y.flatten()
    x = torch.sum(probs * gx, dim=-1)
    y = torch.sum(probs * gy, dim=-1)
    return torch.stack([x, y], dim=-1)


def soft_argmax_3d(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """Return x,y,z coordinates in voxel units for B,C,D,H,W logits."""
    if logits.ndim != 5:
        raise ValueError("Expected B,C,D,H,W logits.")
    b, c, d, h, w = logits.shape
    probs = torch.softmax(logits.flatten(2) / temperature, dim=-1)
    zs = torch.arange(d, device=logits.device, dtype=logits.dtype)
    ys = torch.arange(h, device=logits.device, dtype=logits.dtype)
    xs = torch.arange(w, device=logits.device, dtype=logits.dtype)
    grid_z, grid_y, grid_x = torch.meshgrid(zs, ys, xs, indexing="ij")
    x = torch.sum(probs * grid_x.flatten(), dim=-1)
    y = torch.sum(probs * grid_y.flatten(), dim=-1)
    z = torch.sum(probs * grid_z.flatten(), dim=-1)
    return torch.stack([x, y, z], dim=-1)


def endpoint_length_mm(coords_xy: torch.Tensor, spacing_xy_mm: torch.Tensor) -> torch.Tensor:
    """Compute Euclidean endpoint distance in millimetres.

    Args:
        coords_xy: Tensor shaped ``[..., 2 endpoints, 2 coordinates]``.
        spacing_xy_mm: Pixel spacing shaped ``[2]``, ``[B, 2]``, or any
            leading shape that is broadcastable to ``coords_xy[..., 0, :]``.

    Returns:
        Tensor with shape ``coords_xy.shape[:-2]``.

    Important:
        Do not unconditionally insert a dimension into a batched ``[B, 2]``
        spacing tensor. Doing so changes it to ``[B, 1, 2]`` and can
        accidentally broadcast a ``[B, 2]`` delta to ``[B, B, 2]``.
    """
    if coords_xy.ndim < 2 or tuple(coords_xy.shape[-2:]) != (2, 2):
        raise ValueError(
            "coords_xy must have shape [..., 2, 2], "
            f"got {tuple(coords_xy.shape)}"
        )

    delta_px = coords_xy[..., 1, :] - coords_xy[..., 0, :]
    spacing = torch.as_tensor(
        spacing_xy_mm, device=coords_xy.device, dtype=coords_xy.dtype
    )
    if spacing.ndim < 1 or spacing.shape[-1] != 2:
        raise ValueError(
            "spacing_xy_mm must end in two x/y spacing values, "
            f"got {tuple(spacing.shape)}"
        )
    if spacing.ndim > delta_px.ndim:
        raise ValueError(
            "spacing_xy_mm has too many dimensions for coords_xy: "
            f"spacing={tuple(spacing.shape)}, delta={tuple(delta_px.shape)}"
        )

    # Examples:
    #   delta [B,2],   spacing [B,2]   -> unchanged
    #   delta [B,C,2], spacing [B,2]   -> spacing [B,1,2]
    #   delta [B,2],   spacing [2]     -> spacing [1,2]
    while spacing.ndim < delta_px.ndim:
        spacing = spacing.unsqueeze(-2)

    try:
        delta_mm = delta_px * spacing
    except RuntimeError as exc:
        raise ValueError(
            "spacing_xy_mm is not broadcastable to endpoint deltas: "
            f"spacing={tuple(spacing.shape)}, delta={tuple(delta_px.shape)}"
        ) from exc

    return torch.linalg.vector_norm(delta_mm, dim=-1).clamp_min(EPS)


def plane_normal_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Sign-invariant plane-normal loss."""
    pred = normalize_torch(pred)
    target = normalize_torch(target)
    return 1.0 - torch.abs((pred * target).sum(dim=-1))



def make_mpr_grid_normalized(
    center_xyz_norm: torch.Tensor,
    normal_xyz: torch.Tensor,
    longitudinal_xyz: torch.Tensor,
    offsets_mm: torch.Tensor,
    output_hw: tuple[int, int],
    roi_half_extent_mm_xyz: torch.Tensor,
    mpr_half_width_mm: torch.Tensor,
    mpr_half_height_mm: torch.Tensor,
) -> torch.Tensor:
    """
    Construct a physically scaled grid for torch.grid_sample.

    Args:
        center_xyz_norm: B,3 normalized x,y,z coordinates.
        normal_xyz: B,3 in the axis-aligned ROI's LPS basis.
        longitudinal_xyz: B,3 coronal-to-apical direction.
        offsets_mm: B,S physical offsets along the plane normal.
        output_hw: output H,W.
        roi_half_extent_mm_xyz: B,3 physical half extents of the ROI.
        mpr_half_width_mm: B or scalar physical half width.
        mpr_half_height_mm: B or scalar physical half height.

    Returns:
        B,S,H,W,3 normalized x,y,z sampling grid.
    """
    n = normalize_torch(normal_xyz)
    long_proj = longitudinal_xyz - (longitudinal_xyz * n).sum(-1, keepdim=True) * n

    # Use the least-parallel world axis as a per-sample fallback.
    axes = torch.eye(3, device=n.device, dtype=n.dtype)
    dots = torch.abs(n @ axes.T)
    fallback_axis = axes[torch.argmin(dots, dim=-1)]
    fallback = fallback_axis - (fallback_axis * n).sum(-1, keepdim=True) * n
    need_fallback = long_proj.norm(dim=-1, keepdim=True) < 1e-5
    long_proj = torch.where(need_fallback, fallback, long_proj)
    v = normalize_torch(long_proj)
    u = normalize_torch(torch.cross(v, n, dim=-1))
    v = normalize_torch(torch.cross(n, u, dim=-1))

    b = n.shape[0]
    h, w = output_hw
    ys = torch.linspace(-1.0, 1.0, h, device=n.device, dtype=n.dtype)
    xs = torch.linspace(-1.0, 1.0, w, device=n.device, dtype=n.dtype)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    xx = xx.view(1, 1, h, w, 1)
    yy = yy.view(1, 1, h, w, 1)

    roi_half = roi_half_extent_mm_xyz.clamp_min(EPS)
    width = torch.as_tensor(mpr_half_width_mm, device=n.device, dtype=n.dtype).reshape(-1)
    height = torch.as_tensor(mpr_half_height_mm, device=n.device, dtype=n.dtype).reshape(-1)
    if width.numel() == 1:
        width = width.expand(b)
    if height.numel() == 1:
        height = height.expand(b)

    u_norm = u * width[:, None] / roi_half
    v_norm = v * height[:, None] / roi_half
    offset_norm = n[:, None, :] * offsets_mm[:, :, None] / roi_half[:, None, :]

    center = center_xyz_norm[:, None, None, None, :]
    grid = (
        center
        + xx * u_norm[:, None, None, None, :]
        + yy * v_norm[:, None, None, None, :]
        + offset_norm[:, :, None, None, :]
    )
    return grid


def sample_three_plane_mpr(
    roi: torch.Tensor,
    center_xyz_norm: torch.Tensor,
    normal_xyz: torch.Tensor,
    longitudinal_xyz: torch.Tensor,
    offsets_mm: torch.Tensor,
    output_hw: tuple[int, int],
    roi_half_extent_mm_xyz: torch.Tensor,
    mpr_half_width_mm: torch.Tensor,
    mpr_half_height_mm: torch.Tensor,
    align_corners: bool = True,
) -> torch.Tensor:
    """
    Differentiable oblique MPR sampler.

    roi: B,1,D,H,W. Returns B,S,H,W.
    """
    grid = make_mpr_grid_normalized(
        center_xyz_norm=center_xyz_norm,
        normal_xyz=normal_xyz,
        longitudinal_xyz=longitudinal_xyz,
        offsets_mm=offsets_mm,
        output_hw=output_hw,
        roi_half_extent_mm_xyz=roi_half_extent_mm_xyz,
        mpr_half_width_mm=mpr_half_width_mm,
        mpr_half_height_mm=mpr_half_height_mm,
    )
    b, s, h, w, _ = grid.shape
    volume = roi.repeat_interleave(s, dim=0)
    grid_flat = grid.reshape(b * s, h, w, 3).unsqueeze(1)
    sampled = F.grid_sample(
        volume,
        grid_flat,
        mode="bilinear",
        padding_mode="border",
        align_corners=align_corners,
    )
    return sampled[:, :, 0].reshape(b, s, h, w)
