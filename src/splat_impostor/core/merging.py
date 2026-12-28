"""Bottom-up hierarchical covariance merging (Parallel-Axis Theorem / Moment Matching)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .clustering import (
    _partition_with_normal_split,
    assert_cloud_finite,
    covariance_to_ellipsoid,
    quaternion_wxyz_to_rotation_matrix,
    relax_clusters_slic_3d,
)
from .models import AoMode, NormalMode, SplatCloud, SplatConfig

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
    *,
    min_scale: float | None = None,
    max_scale: float | None = None,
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
    """Merge child Gaussians in intrinsic (unmultiplied) variance space via moment matching."""
    diag = float(np.linalg.norm(2.0 * half_extents))
    eff_min, eff_max = config.resolve_scale_bounds(diag)
    if min_scale is not None:
        eff_min = float(min_scale)
    if max_scale is not None:
        eff_max = float(max_scale)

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
        sigma_i = (rot_i * var_i[None, :]) @ rot_i.T
        diff_i = pos64[i] - mu
        cov_total += w[i] * (sigma_i + np.outer(diff_i, diff_i))

    s_clamped, s_raw, quat = covariance_to_ellipsoid(
        cov_total,
        scale_multiplier=config.pca_scale_multiplier,
        min_scale=eff_min,
        max_scale=eff_max,
        max_anisotropy=config.max_anisotropy,
    )

    col_out = np.clip(np.sum(albedo.astype(np.float64) * w[:, None], axis=0), 0.0, 1.0).astype(
        np.float32
    )

    n_sum = np.sum(canopy_normals.astype(np.float64) * w[:, None], axis=0)
    n_len = float(np.linalg.norm(n_sum))
    if not np.isfinite(n_len) or n_len < 1e-8:
        if config.normal_mode == NormalMode.SURFACE:
            # Keep heaviest child's oriented surface normal rather than fabricating a radial normal
            heaviest = int(np.argmax(w))
            hn = canopy_normals[heaviest].astype(np.float64)
            hn_len = float(np.linalg.norm(hn))
            n_out = (hn / hn_len) if hn_len > 1e-8 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
        else:
            grad = (mu - canopy_center) / (half_extents * half_extents + 1e-6)
            g_len = float(np.linalg.norm(grad))
            n_out = (
                (grad / g_len) if g_len > 1e-8 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
            )
    else:
        n_out = n_sum / n_len

    ao_out = 1.0 if config.ao_mode == AoMode.NONE else float(np.clip(np.sum(ao.astype(np.float64) * w), 0.0, 1.0))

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


def merge_splat_cloud_with_mapping(
    child: SplatCloud,
    target_count: int,
    bbox_min: Float32Array,
    bbox_max: Float32Array,
    config: SplatConfig,
) -> tuple[SplatCloud, NDArray[np.int32]]:
    """Coarsen a SplatCloud and return ``(parent_cloud, child_to_parent_indices)``."""
    if child.count <= 1:
        raise ValueError("Cannot merge a SplatCloud with <= 1 splat")
    k = max(1, min(int(target_count), child.count - 1))

    diag = float(np.linalg.norm((bbox_max - bbox_min).astype(np.float64)))
    eff_min, eff_max = config.resolve_scale_bounds(diag)
    is_surface = config.normal_mode == NormalMode.SURFACE
    groups = _partition_with_normal_split(
        child.positions,
        k,
        normals=child.canopy_normals if is_surface else None,
        weights=child.weights,
        albedo=child.albedo,
        feature_split_weight=config.feature_split_weight * 0.5,
        normal_octant_split=is_surface,
    )
    if config.lloyd_iterations > 0 and len(groups) > 1:
        ext = np.maximum((bbox_max - bbox_min).astype(np.float64), 1e-4)
        est_area = float(np.sum(np.pi * child.scales[:, 0] * child.scales[:, 1]))
        if est_area <= 1e-8:
            est_area = float(ext[0] * ext[1] + ext[1] * ext[2] + ext[2] * ext[0])
        groups = relax_clusters_slic_3d(
            positions=child.positions,
            normals=child.canopy_normals,
            albedo=child.albedo,
            clusters=groups,
            total_area=est_area,
            bbox_min=bbox_min,
            bbox_max=bbox_max,
            min_scale=eff_min,
            iterations=min(2, config.lloyd_iterations),
            normal_weight=(config.normal_weight * 0.75) if is_surface else 0.0,
            color_weight=config.color_weight * 0.75,
            weights=child.weights,
        )
    m = len(groups)
    center = 0.5 * (bbox_min.astype(np.float64) + bbox_max.astype(np.float64))
    half_extents = np.maximum(
        0.5 * (bbox_max.astype(np.float64) - bbox_min.astype(np.float64)),
        1e-4,
    )

    positions = np.empty((m, 3), dtype=np.float32)
    scales = np.empty((m, 3), dtype=np.float32)
    raw_scales = np.empty((m, 3), dtype=np.float32)
    rotations = np.empty((m, 4), dtype=np.float32)
    albedo = np.empty((m, 3), dtype=np.float32)
    normals_out = np.empty((m, 3), dtype=np.float32)
    ao = np.empty(m, dtype=np.float32)
    opacity = np.empty(m, dtype=np.float32)
    weights = np.empty(m, dtype=np.float32)
    child_to_parent = np.empty(child.count, dtype=np.int32)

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
            min_scale=eff_min,
            max_scale=eff_max,
        )
        positions[i] = mu
        scales[i] = s_cl
        raw_scales[i] = s_raw
        rotations[i] = quat
        albedo[i] = col
        normals_out[i] = nrm
        ao[i] = np.float32(ao_v)
        opacity[i] = np.float32(op_v)
        weights[i] = np.float32(w_out)
        child_to_parent[idx] = np.int32(i)

    merged = SplatCloud(
        positions=positions,
        scales=scales,
        raw_scales=raw_scales,
        rotations=rotations,
        albedo=albedo,
        canopy_normals=normals_out,
        ao=ao,
        opacity=opacity,
        weights=weights,
    )
    assert_cloud_finite(merged)
    return merged, child_to_parent


def merge_splat_cloud(
    child: SplatCloud,
    target_count: int,
    bbox_min: Float32Array,
    bbox_max: Float32Array,
    config: SplatConfig,
) -> SplatCloud:
    """Coarsen a SplatCloud to ``target_count`` parent splats via hierarchical moment matching."""
    merged, _mapping = merge_splat_cloud_with_mapping(
        child=child,
        target_count=target_count,
        bbox_min=bbox_min,
        bbox_max=bbox_max,
        config=config,
    )
    return merged
