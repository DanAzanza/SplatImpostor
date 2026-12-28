"""Deterministic variance-weighted k-d clustering and PCA ellipsoid fitting."""

from __future__ import annotations

import heapq

import numpy as np
from numpy.typing import NDArray

from .models import AoMode, NormalMode, SampledPoints, SplatCloud, SplatConfig

Float32Array = NDArray[np.float32]
Float64Array = NDArray[np.float64]


def rotation_matrix_to_quaternion_wxyz(rot: Float64Array) -> Float32Array:
    """Convert a proper 3x3 SO(3) rotation matrix to a unit quaternion (w, x, y, z)."""
    m00, m01, m02 = float(rot[0, 0]), float(rot[0, 1]), float(rot[0, 2])
    m10, m11, m12 = float(rot[1, 0]), float(rot[1, 1]), float(rot[1, 2])
    m20, m21, m22 = float(rot[2, 0]), float(rot[2, 1]), float(rot[2, 2])
    trace = m00 + m11 + m22

    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (m21 - m12) / s
        qy = (m02 - m20) / s
        qz = (m10 - m01) / s
    elif m00 > m11 and m00 > m22:
        s = np.sqrt(max(1.0 + m00 - m11 - m22, 1e-18)) * 2.0
        qw = (m21 - m12) / s
        qx = 0.25 * s
        qy = (m01 + m10) / s
        qz = (m02 + m20) / s
    elif m11 > m22:
        s = np.sqrt(max(1.0 + m11 - m00 - m22, 1e-18)) * 2.0
        qw = (m02 - m20) / s
        qx = (m01 + m10) / s
        qy = 0.25 * s
        qz = (m12 + m21) / s
    else:
        s = np.sqrt(max(1.0 + m22 - m00 - m11, 1e-18)) * 2.0
        qw = (m10 - m01) / s
        qx = (m02 + m20) / s
        qy = (m12 + m21) / s
        qz = 0.25 * s

    q = np.array([qw, qx, qy, qz], dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if not np.isfinite(norm) or norm < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    q /= norm
    if q[0] < 0.0:
        q = -q
    return q.astype(np.float32)


def quaternion_wxyz_to_rotation_matrix(quat: NDArray[np.floating]) -> Float64Array:
    """Convert a unit quaternion (w, x, y, z) to its 3x3 SO(3) rotation matrix."""
    q = np.asarray(quat, dtype=np.float64)
    norm = float(np.linalg.norm(q))
    if norm < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = q / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def covariance_to_ellipsoid(
    cov: Float64Array,
    scale_multiplier: float,
    min_scale: float,
    max_scale: float,
    max_anisotropy: float,
) -> tuple[Float32Array, Float32Array, Float32Array]:
    """Decompose a 3x3 covariance matrix into ``(clamped_scales, raw_scales, quat_wxyz)``."""
    sym = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals[::-1], 0.0)
    eigvecs = eigvecs[:, ::-1].copy()

    if float(np.linalg.det(eigvecs)) < 0.0:
        eigvecs[:, 2] *= -1.0

    raw_scales = np.sqrt(eigvals).astype(np.float32)
    scales = np.clip(raw_scales * np.float32(scale_multiplier), min_scale, max_scale)
    floor_axis = np.maximum(
        np.float32(min_scale), scales[0] / np.float32(max(max_anisotropy, 1.0))
    )
    scales = np.clip(np.maximum(scales, floor_axis), min_scale, max_scale).astype(np.float32)
    quat = rotation_matrix_to_quaternion_wxyz(eigvecs)
    return scales, raw_scales, quat


def _cluster_spread(
    pts: Float32Array,
    weights: Float32Array | None,
) -> tuple[float, Float64Array]:
    default_axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if len(pts) < 2:
        return 0.0, default_axis
    p64 = pts.astype(np.float64)
    if weights is None:
        mu = np.mean(p64, axis=0)
        diff = p64 - mu
        cov = diff.T @ diff
    else:
        w = weights.astype(np.float64)
        w_sum = float(np.sum(w))
        if w_sum <= 1e-12:
            return 0.0, default_axis
        mu = np.sum(p64 * w[:, None], axis=0) / w_sum
        diff = p64 - mu
        cov = (diff * w[:, None]).T @ diff
    total_sse = float(np.trace(cov))
    if not np.isfinite(total_sse) or total_sse <= 0.0:
        return 0.0, default_axis
    sym = 0.5 * (cov + cov.T)
    _eigvals, eigvecs = np.linalg.eigh(sym)
    axis_vec = eigvecs[:, -1].astype(np.float64)
    dom_i = int(np.argmax(np.abs(axis_vec)))
    if axis_vec[dom_i] < 0.0:
        axis_vec = -axis_vec
    return total_sse, axis_vec


def _partition_with_normal_split(
    positions: Float32Array,
    target_clusters: int,
    normals: Float32Array | None = None,
    weights: Float32Array | None = None,
) -> list[NDArray[np.intp]]:
    """Deterministically partition points into compact clusters in O(N log K) time.

    When ``normals`` are provided (``NormalMode.SURFACE``), sharp creases whose
    face normals oppose each other are separated first so hard-surface corners
    never average opposite normals into zero-length vectors.
    """
    n = int(positions.shape[0])
    k = max(1, min(int(target_clusters), n))
    all_idx = np.arange(n, dtype=np.intp)
    if k == 1 or n <= 1:
        return [all_idx]

    counter = 0
    heap: list[tuple[float, int, Float64Array, NDArray[np.intp]]] = []

    if normals is not None and k >= 6:
        # Group into the 6 axis-aligned normal octants (only non-empty buckets)
        abs_n = np.abs(normals)
        dom = np.argmax(abs_n, axis=1)
        sign = np.where(normals[np.arange(n), dom] >= 0.0, 1, 0)
        bucket_id = dom * 2 + sign
        unique_buckets = np.unique(bucket_id)
        if len(unique_buckets) <= k:
            for b in unique_buckets:
                b_idx = np.nonzero(bucket_id == b)[0].astype(np.intp)
                w_sub = weights[b_idx] if weights is not None else None
                sse, axis_vec = _cluster_spread(positions[b_idx], w_sub)
                counter += 1
                heapq.heappush(heap, (-sse, counter, axis_vec, b_idx))

    if not heap:
        sse0, axis0 = _cluster_spread(positions, weights)
        heap.append((-sse0, counter, axis0, all_idx))

    while len(heap) < k:
        neg_sse, cid, axis_vec, idx = heapq.heappop(heap)
        if len(idx) < 2 or -neg_sse <= 0.0:
            heapq.heappush(heap, (neg_sse, cid, axis_vec, idx))
            break
        coords = positions[idx].astype(np.float64) @ axis_vec
        order = np.argsort(coords, kind="mergesort")
        mid = len(idx) // 2
        for part in (idx[order[:mid]], idx[order[mid:]]):
            w_sub = weights[part] if weights is not None else None
            p_sse, p_axis = _cluster_spread(positions[part], w_sub)
            counter += 1
            heapq.heappush(heap, (-p_sse, counter, p_axis, part))

    heap.sort(key=lambda item: item[1])
    return [item[3] for item in heap]


def partition_points_kd(
    positions: Float32Array,
    target_clusters: int,
    weights: Float32Array | None = None,
) -> list[NDArray[np.intp]]:
    """Deterministically partition points spatially via variance-weighted k-d splits."""
    return _partition_with_normal_split(positions, target_clusters, normals=None, weights=weights)


def _safe_unit_vector(vec: Float64Array, fallback: Float64Array) -> Float64Array:
    length = float(np.linalg.norm(vec))
    if not np.isfinite(length) or length < 1e-8:
        return fallback
    return vec / length


def _ellipsoidal_radial_normal(
    position: Float64Array,
    center: Float64Array,
    half_extents: Float64Array,
) -> Float64Array:
    grad = (position - center) / (half_extents * half_extents + 1e-6)
    return _safe_unit_vector(grad, np.array([0.0, 0.0, 1.0], dtype=np.float64))


def fit_splats_lod1(
    points: SampledPoints,
    bbox_min: Float32Array,
    bbox_max: Float32Array,
    config: SplatConfig,
) -> SplatCloud:
    """Build the finest Gaussian Splat LOD (LOD1) using preset-aware normals, AO, and scales."""
    config.validate()
    if points.count == 0:
        raise ValueError("Cannot fit LOD1 splats from 0 sampled points")

    diagonal = float(np.linalg.norm((bbox_max - bbox_min).astype(np.float64)))
    min_scale, max_scale = config.resolve_scale_bounds(diagonal)

    split_normals = points.normals if config.normal_mode == NormalMode.SURFACE else None
    clusters = _partition_with_normal_split(
        points.positions, config.lod_counts[0], normals=split_normals
    )
    m = len(clusters)

    center = 0.5 * (bbox_min.astype(np.float64) + bbox_max.astype(np.float64))
    half_extents = np.maximum(
        0.5 * (bbox_max.astype(np.float64) - bbox_min.astype(np.float64)),
        1e-4,
    )
    mean_cluster_size = float(points.count) / float(max(m, 1))
    min_raw_var = float((min_scale / max(config.pca_scale_multiplier, 1e-3)) ** 2)

    positions = np.empty((m, 3), dtype=np.float32)
    scales = np.empty((m, 3), dtype=np.float32)
    raw_scales = np.empty((m, 3), dtype=np.float32)
    rotations = np.empty((m, 4), dtype=np.float32)
    albedo = np.empty((m, 3), dtype=np.float32)
    normals_out = np.empty((m, 3), dtype=np.float32)
    ao = np.empty(m, dtype=np.float32)
    opacity = np.empty(m, dtype=np.float32)
    weights = np.empty(m, dtype=np.float32)

    for i, idx in enumerate(clusters):
        pts = points.positions[idx].astype(np.float64)
        mu = np.mean(pts, axis=0)
        centered = pts - mu
        cov = (centered.T @ centered) / float(len(idx))
        if len(idx) == 1 or float(np.trace(cov)) < min_raw_var:
            cov = cov + np.eye(3, dtype=np.float64) * min_raw_var

        s_clamped, s_raw, quat = covariance_to_ellipsoid(
            cov,
            scale_multiplier=config.pca_scale_multiplier,
            min_scale=min_scale,
            max_scale=max_scale,
            max_anisotropy=config.max_anisotropy,
        )

        n_pts = points.normals[idx].astype(np.float64)
        if config.normal_mode == NormalMode.SURFACE:
            # Preserve true oriented mesh normals without hemisphere flip or radial pull
            fallback_n = _safe_unit_vector(n_pts[0], np.array([0.0, 0.0, 1.0], dtype=np.float64))
            n_final = _safe_unit_vector(np.mean(n_pts, axis=0), fallback_n)
        else:
            n_radial = _ellipsoidal_radial_normal(mu, center, half_extents)
            dots = np.sum(n_pts * n_radial[None, :], axis=1, keepdims=True)
            aligned = np.where(dots < 0.0, -n_pts, n_pts)
            n_surf = _safe_unit_vector(np.mean(aligned, axis=0), n_radial)
            w_smooth = float(config.normal_smoothing)
            n_final = _safe_unit_vector(
                w_smooth * n_radial + (1.0 - w_smooth) * n_surf, n_radial
            )

        if config.ao_mode == AoMode.NONE:
            ao_val = 1.0
        else:
            r_norm = float(np.linalg.norm((mu - center) / half_extents))
            shell = float(np.clip(r_norm, 0.0, 1.0))
            ao_val = config.ao_min + (1.0 - config.ao_min) * shell

        density_ratio = float(len(idx)) / max(mean_cluster_size, 1.0)
        op_factor = float(np.clip(0.35 + 0.50 * density_ratio, 0.0, 1.0))
        op_val = config.min_opacity + (config.max_opacity - config.min_opacity) * op_factor

        positions[i] = mu.astype(np.float32)
        scales[i] = s_clamped
        raw_scales[i] = s_raw
        rotations[i] = quat
        albedo[i] = np.clip(np.mean(points.albedo[idx], axis=0), 0.0, 1.0).astype(np.float32)
        normals_out[i] = n_final.astype(np.float32)
        ao[i] = np.float32(np.clip(ao_val, 0.0, 1.0))
        opacity[i] = np.float32(np.clip(op_val, 0.0, 1.0))
        weights[i] = np.float32(len(idx))

    cloud = SplatCloud(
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
    assert_cloud_finite(cloud)
    return cloud


def assert_cloud_finite(cloud: SplatCloud) -> None:
    """Fail fast if any numeric array in a SplatCloud contains NaN or Inf."""
    for name, arr in (
        ("positions", cloud.positions),
        ("scales", cloud.scales),
        ("raw_scales", cloud.raw_scales),
        ("rotations", cloud.rotations),
        ("albedo", cloud.albedo),
        ("canopy_normals", cloud.canopy_normals),
        ("ao", cloud.ao),
        ("opacity", cloud.opacity),
        ("weights", cloud.weights),
    ):
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Non-finite value detected in SplatCloud.{name}")
