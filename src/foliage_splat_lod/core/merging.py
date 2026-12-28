"""Bottom-up hierarchical covariance merging (Parallel-Axis Theorem / Moment Matching)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .clustering import (
    assert_cloud_finite,
    covariance_to_ellipsoid,
    partition_points_kd,
    quaternion_wxyz_to_rotation_matrix,
)
from .types import SplatCloud, SplatConfig

Float32Array = NDArray[np.float32]
Float64Array = NDArray[np.float64]


def merge_gaussian_group(
    positions: Float32Array,
    raw_scales: Float32Array,
    rotations: Float32Array,
    weights: Float32Array,
    albedo: Float32Array,
    canopy_normals: Float32Array,
    ao: Float32Array,
    opacity: Float32Array,
    canopy_center: Float64Array,
    half_extents: Float64Array,
    config: SplatConfig,
) -> tuple[
    Float32Array,
    Float32Array,
    Float32Array,
    Float32Array,
    Float32Array,
    Float32Array,
    float,
    float,
    float,
]:
    """Merge a group of child Gaussians in intrinsic (unmultiplied) variance space.

    Uses the Parallel-Axis Theorem:
        mu    = sum(w_i * p_i)
        Sigma = sum(w_i * (Sigma_i + (p_i - mu)(p_i - mu)^T))
    and applies ``config.pca_scale_multiplier`` once to the merged eigen-scales
    to prevent scale-space drift across LOD levels.
    """
    w = weights.astype(np.float64)
    w_sum = float(np.sum(w))
    if w_sum <= 1e-12:
        w = np.full(len(weights), 1.0 / max(len(weights), 1), dtype=np.float64)
        w_sum = float(len(weights))
    else:
        w = w / w_sum

    pos64 = positions.astype(np.float64)
    mu = np.sum(pos64 * w[:, None], axis=0)

    cov_total = np.zeros((3, 3), dtype=np.float64)
    rs64 = raw_scales.astype(np.float64)
    for i in range(len(weights)):
        rot_i = quaternion_wxyz_to_rotation_matrix(rotations[i])
        var_i = rs64[i] * rs64[i]
        # R_i @ diag(var_i) @ R_i.T without allocating a 3x3 diagonal matrix
        sigma_i = (rot_i * var_i[None, :]) @ rot_i.T
        diff_i = pos64[i] - mu
        cov_total += w[i] * (sigma_i + np.outer(diff_i, diff_i))

    s_clamped, s_raw, quat = covariance_to_ellipsoid(
        cov_total,
        scale_multiplier=config.pca_scale_multiplier,
        min_scale=config.min_scale,
        max_scale=config.max_scale,
        max_anisotropy=config.max_anisotropy,
    )

    col_out = np.clip(np.sum(albedo.astype(np.float64) * w[:, None], axis=0), 0.0, 1.0).astype(
        np.float32
    )

    n_sum = np.sum(canopy_normals.astype(np.float64) * w[:, None], axis=0)
    n_len = float(np.linalg.norm(n_sum))
    if not np.isfinite(n_len) or n_len < 1e-8:
        grad = (mu - canopy_center) / (half_extents * half_extents + 1e-6)
        g_len = float(np.linalg.norm(grad))
        n_out = (grad / g_len) if g_len > 1e-8 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        n_out = n_sum / n_len

    ao_out = float(np.clip(np.sum(ao.astype(np.float64) * w), 0.0, 1.0))

    # Bounded overlap-aware opacity combination avoids saturating LOD2/LOD3 to solid 1.0
    k = max(len(weights), 1)
    gamma = float(config.merge_opacity_gamma) / (float(k) ** 0.35)
    transmittance = float(
        np.prod(np.power(np.clip(1.0 - opacity.astype(np.float64), 1e-4, 1.0), gamma))
    )
    op_out = float(np.clip(1.0 - transmittance, config.min_opacity, config.max_opacity))

    return (
        mu.astype(np.float32),
        s_clamped,
        s_raw,
        quat,
        col_out,
        n_out.astype(np.float32),
        ao_out,
        op_out,
        w_sum,
    )


def merge_splat_cloud(
    child: SplatCloud,
    target_count: int,
    canopy_bbox_min: Float32Array,
    canopy_bbox_max: Float32Array,
    config: SplatConfig,
) -> SplatCloud:
    """Coarsen a SplatCloud to ``target_count`` parent splats via hierarchical moment matching."""
    if child.count <= 1:
        raise ValueError("Cannot merge a SplatCloud with <= 1 splat")
    k = max(1, min(int(target_count), child.count - 1))

    groups = partition_points_kd(child.positions, k, weights=child.weights)
    m = len(groups)
    center = 0.5 * (canopy_bbox_min.astype(np.float64) + canopy_bbox_max.astype(np.float64))
    half_extents = np.maximum(
        0.5 * (canopy_bbox_max.astype(np.float64) - canopy_bbox_min.astype(np.float64)),
        1e-4,
    )

    positions = np.empty((m, 3), dtype=np.float32)
    scales = np.empty((m, 3), dtype=np.float32)
    raw_scales = np.empty((m, 3), dtype=np.float32)
    rotations = np.empty((m, 4), dtype=np.float32)
    albedo = np.empty((m, 3), dtype=np.float32)
    canopy_normals = np.empty((m, 3), dtype=np.float32)
    ao = np.empty(m, dtype=np.float32)
    opacity = np.empty(m, dtype=np.float32)
    weights = np.empty(m, dtype=np.float32)

    for i, idx in enumerate(groups):
        mu, s_cl, s_raw, quat, col, nrm, ao_v, op_v, w_out = merge_gaussian_group(
            positions=child.positions[idx],
            raw_scales=child.raw_scales[idx],
            rotations=child.rotations[idx],
            weights=child.weights[idx],
            albedo=child.albedo[idx],
            canopy_normals=child.canopy_normals[idx],
            ao=child.ao[idx],
            opacity=child.opacity[idx],
            canopy_center=center,
            half_extents=half_extents,
            config=config,
        )
        positions[i] = mu
        scales[i] = s_cl
        raw_scales[i] = s_raw
        rotations[i] = quat
        albedo[i] = col
        canopy_normals[i] = nrm
        ao[i] = np.float32(ao_v)
        opacity[i] = np.float32(op_v)
        weights[i] = np.float32(w_out)

    merged = SplatCloud(
        positions=positions,
        scales=scales,
        raw_scales=raw_scales,
        rotations=rotations,
        albedo=albedo,
        canopy_normals=canopy_normals,
        ao=ao,
        opacity=opacity,
        weights=weights,
    )
    assert_cloud_finite(merged)
    return merged
