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
    albedo: Float32Array | None = None,
    normals: Float32Array | None = None,
    feature_split_weight: float = 0.0,
) -> tuple[float, Float64Array]:
    default_axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if len(pts) < 2:
        return 0.0, default_axis
    p64 = pts.astype(np.float64)
    if weights is None:
        mu = np.mean(p64, axis=0)
        diff = p64 - mu
        cov = diff.T @ diff
        w_sum = float(len(pts))
        w = None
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

    priority = total_sse
    if feature_split_weight > 0.0:
        feat_var = 0.0
        if albedo is not None:
            a64 = albedo.astype(np.float64)
            if w is None:
                a_mu = np.mean(a64, axis=0)
                feat_var += float(np.sum(np.mean((a64 - a_mu) ** 2, axis=0)))
            else:
                a_mu = np.sum(a64 * w[:, None], axis=0) / w_sum
                feat_var += float(np.sum(np.sum(((a64 - a_mu) ** 2) * w[:, None], axis=0) / w_sum))
        if normals is not None:
            n64 = normals.astype(np.float64)
            if w is None:
                n_mu = np.mean(n64, axis=0)
                feat_var += float(np.sum(np.mean((n64 - n_mu) ** 2, axis=0)))
            else:
                n_mu = np.sum(n64 * w[:, None], axis=0) / w_sum
                feat_var += float(np.sum(np.sum(((n64 - n_mu) ** 2) * w[:, None], axis=0) / w_sum))
        priority *= 1.0 + feature_split_weight * feat_var

    return priority, axis_vec


def _partition_with_normal_split(
    positions: Float32Array,
    target_clusters: int,
    normals: Float32Array | None = None,
    weights: Float32Array | None = None,
    albedo: Float32Array | None = None,
    feature_split_weight: float = 0.0,
    normal_octant_split: bool = True,
) -> list[NDArray[np.intp]]:
    """Deterministically partition points into compact clusters in O(N log K) time.

    When ``normal_octant_split`` is enabled with ``normals`` (``NormalMode.SURFACE``),
    opposing face normals are separated first so hard-surface creases never cancel.
    Optional ``albedo``/``normals`` boost split priority in high-detail regions.
    """
    n = int(positions.shape[0])
    k = max(1, min(int(target_clusters), n))
    all_idx = np.arange(n, dtype=np.intp)
    if k == 1 or n <= 1:
        return [all_idx]

    counter = 0
    heap: list[tuple[float, int, Float64Array, NDArray[np.intp]]] = []

    if normal_octant_split and normals is not None and k >= 6:
        abs_n = np.abs(normals)
        dom = np.argmax(abs_n, axis=1)
        sign = np.where(normals[np.arange(n), dom] >= 0.0, 1, 0)
        bucket_id = dom * 2 + sign
        unique_buckets = np.unique(bucket_id)
        if len(unique_buckets) <= k:
            for b in unique_buckets:
                b_idx = np.nonzero(bucket_id == b)[0].astype(np.intp)
                w_sub = weights[b_idx] if weights is not None else None
                a_sub = albedo[b_idx] if albedo is not None else None
                n_sub = normals[b_idx] if normals is not None else None
                sse, axis_vec = _cluster_spread(
                    positions[b_idx], w_sub, a_sub, n_sub, feature_split_weight
                )
                counter += 1
                heapq.heappush(heap, (-sse, counter, axis_vec, b_idx))

    if not heap:
        sse0, axis0 = _cluster_spread(
            positions, weights, albedo, normals, feature_split_weight
        )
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
            a_sub = albedo[part] if albedo is not None else None
            n_sub = normals[part] if (normal_octant_split and normals is not None) else None
            p_sse, p_axis = _cluster_spread(
                positions[part], w_sub, a_sub, n_sub, feature_split_weight
            )
            counter += 1
            heapq.heappush(heap, (-p_sse, counter, p_axis, part))

    heap.sort(key=lambda item: item[1])
    return [item[3] for item in heap]


def relax_clusters_slic_3d(
    positions: Float32Array,
    normals: Float32Array,
    albedo: Float32Array,
    clusters: list[NDArray[np.intp]],
    total_area: float,
    bbox_min: Float32Array,
    bbox_max: Float32Array,
    min_scale: float,
    iterations: int = 4,
    normal_weight: float = 2.5,
    color_weight: float = 3.0,
    weights: Float32Array | None = None,
    max_per_cell: int = 16,
) -> list[NDArray[np.intp]]:
    """Grid-accelerated pure-NumPy 3D-SLIC local Lloyd relaxation over pos/normal/albedo."""
    n = int(positions.shape[0])
    k = len(clusters)
    if iterations <= 0 or k <= 1 or n <= k:
        return clusters

    labels = np.zeros(n, dtype=np.int32)
    for cid, idx in enumerate(clusters):
        labels[idx] = np.int32(cid)

    w = (
        np.ones(n, dtype=np.float32)
        if weights is None
        else np.maximum(weights.astype(np.float32), np.float32(1e-6))
    )
    pos = positions.astype(np.float32)
    nrm = normals.astype(np.float32)
    col = albedo.astype(np.float32)
    bmin = bbox_min.astype(np.float32)
    extent = np.maximum((bbox_max - bbox_min).astype(np.float32), np.float32(1e-4))

    r0 = max(float(np.sqrt(max(total_area, 1e-8) / (np.pi * float(k)))), float(min_scale), 1e-4)
    inv_r0_sq = np.float32(1.0 / (r0 * r0))
    nw = np.float32(max(normal_weight, 0.0))
    cw = np.float32(max(color_weight, 0.0))

    max_ext = float(np.max(extent))
    cell_size = max(2.2 * r0, max_ext / 24.0)
    grid_shape = np.clip(np.ceil(extent / np.float32(cell_size)).astype(np.int32), 1, 24)
    gx, gy, gz = int(grid_shape[0]), int(grid_shape[1]), int(grid_shape[2])
    n_cells = gx * gy * gz
    inv_cell = np.float32(1.0 / cell_size)

    p_cell = np.clip(((pos - bmin[None, :]) * inv_cell).astype(np.int32), 0, grid_shape - 1)
    px_i, py_i, pz_i = p_cell[:, 0], p_cell[:, 1], p_cell[:, 2]

    c_pos = np.zeros((k, 3), dtype=np.float32)
    c_nrm = np.zeros((k, 3), dtype=np.float32)
    c_col = np.zeros((k, 3), dtype=np.float32)
    prev_valid = np.zeros(k, dtype=bool)
    cids = np.arange(k, dtype=np.int32)
    neighbor_offsets = tuple(
        (dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
    )

    for _it in range(int(iterations)):
        w_sum = np.bincount(labels, weights=w, minlength=k).astype(np.float32)
        non_empty = w_sum > 1e-12
        inv_w = np.where(non_empty, 1.0 / np.maximum(w_sum, 1e-12), 0.0).astype(np.float32)
        for ax in range(3):
            p_acc = np.bincount(labels, weights=pos[:, ax] * w, minlength=k).astype(np.float32)
            c_acc = np.bincount(labels, weights=col[:, ax] * w, minlength=k).astype(np.float32)
            n_acc = np.bincount(labels, weights=nrm[:, ax] * w, minlength=k).astype(np.float32)
            c_pos[:, ax] = np.where(non_empty, p_acc * inv_w, np.where(prev_valid, c_pos[:, ax], 0.0))
            c_col[:, ax] = np.where(non_empty, c_acc * inv_w, np.where(prev_valid, c_col[:, ax], 0.0))
            c_nrm[:, ax] = np.where(non_empty, n_acc * inv_w, np.where(prev_valid, c_nrm[:, ax], 0.0))
        prev_valid |= non_empty

        if nw > 0.0:
            n_len = np.linalg.norm(c_nrm, axis=1, keepdims=True)
            c_nrm = np.where(n_len > 1e-6, c_nrm / np.maximum(n_len, 1e-6), np.array([0.0, 0.0, 1.0], dtype=np.float32)).astype(np.float32)

        # Pack active centroids into cell_table (n_cells, cap)
        c_cell_3d = np.clip(((c_pos - bmin[None, :]) * inv_cell).astype(np.int32), 0, grid_shape - 1)
        c_flat = (c_cell_3d[:, 0] * gy + c_cell_3d[:, 1]) * gz + c_cell_3d[:, 2]
        active_mask = non_empty
        active_cells = c_flat[active_mask]
        active_ids = cids[active_mask]
        order = np.argsort(active_cells, kind="mergesort")
        s_cells = active_cells[order]
        s_ids = active_ids[order]

        counts = np.bincount(s_cells, minlength=n_cells)
        cap = int(min(max(int(np.max(counts)), 1), max_per_cell))
        cell_table = np.full((n_cells, cap), -1, dtype=np.int32)
        starts = np.zeros(n_cells, dtype=np.int32)
        if n_cells > 1:
            starts[1:] = np.cumsum(counts[:-1], dtype=np.int32)
        slots = np.arange(len(s_cells), dtype=np.int32) - starts[s_cells]
        fit = slots < cap
        cell_table[s_cells[fit], slots[fit]] = s_ids[fit]

        # Initialize best distance against each point's current centroid (monotone descent)
        dp0 = pos - c_pos[labels]
        best_dist = np.sum(dp0 * dp0, axis=1) * inv_r0_sq
        if nw > 0.0:
            dn0 = nrm - c_nrm[labels]
            best_dist += nw * np.sum(dn0 * dn0, axis=1)
        if cw > 0.0:
            dc0 = col - c_col[labels]
            best_dist += cw * np.sum(dc0 * dc0, axis=1)
        best_label = labels.copy()

        for dx, dy, dz in neighbor_offsets:
            nx_i = px_i + dx
            ny_i = py_i + dy
            nz_i = pz_i + dz
            in_grid = (
                (nx_i >= 0) & (nx_i < gx) & (ny_i >= 0) & (ny_i < gy) & (nz_i >= 0) & (nz_i < gz)
            )
            if not bool(np.any(in_grid)):
                continue
            pts_in = np.nonzero(in_grid)[0]
            nc_flat = (nx_i[pts_in] * gy + ny_i[pts_in]) * gz + nz_i[pts_in]
            for slot in range(cap):
                cand = cell_table[nc_flat, slot]
                has_c = cand >= 0
                if not bool(np.any(has_c)):
                    break
                pi = pts_in[has_c]
                ci = cand[has_c]
                dp = pos[pi] - c_pos[ci]
                d2 = np.sum(dp * dp, axis=1) * inv_r0_sq
                if nw > 0.0:
                    dn = nrm[pi] - c_nrm[ci]
                    d2 += nw * np.sum(dn * dn, axis=1)
                if cw > 0.0:
                    dc = col[pi] - c_col[ci]
                    d2 += cw * np.sum(dc * dc, axis=1)
                better = d2 < best_dist[pi]
                if bool(np.any(better)):
                    upd_p = pi[better]
                    best_dist[upd_p] = d2[better]
                    best_label[upd_p] = ci[better]

        if bool(np.array_equal(best_label, labels)):
            break
        labels = best_label

    # Re-group non-empty clusters in deterministic ID order
    sort_ord = np.argsort(labels, kind="mergesort")
    sorted_labels = labels[sort_ord]
    boundaries = np.nonzero(np.diff(sorted_labels))[0] + 1
    parts = [p for p in np.split(sort_ord.astype(np.intp), boundaries) if len(p) > 0]

    # Preserve exact requested cluster budget k if any cluster emptied during relaxation
    while len(parts) < k:
        largest_i = int(max(range(len(parts)), key=lambda i: len(parts[i])))
        if len(parts[largest_i]) < 2:
            break
        idx_big = parts.pop(largest_i)
        _sse, axis_vec = _cluster_spread(pos[idx_big], weights[idx_big] if weights is not None else None)
        coords = pos[idx_big].astype(np.float64) @ axis_vec
        ord_b = np.argsort(coords, kind="mergesort")
        mid = len(idx_big) // 2
        parts.append(idx_big[ord_b[:mid]])
        parts.append(idx_big[ord_b[mid:]])
    return parts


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

    is_surface = config.normal_mode == NormalMode.SURFACE
    clusters = _partition_with_normal_split(
        points.positions,
        config.lod_counts[0],
        normals=points.normals if is_surface else None,
        albedo=points.albedo,
        feature_split_weight=config.feature_split_weight,
        normal_octant_split=is_surface,
    )
    if config.lloyd_iterations > 0 and len(clusters) > 1:
        clusters = relax_clusters_slic_3d(
            positions=points.positions,
            normals=points.normals,
            albedo=points.albedo,
            clusters=clusters,
            total_area=points.total_area,
            bbox_min=bbox_min,
            bbox_max=bbox_max,
            min_scale=min_scale,
            iterations=config.lloyd_iterations,
            normal_weight=config.normal_weight if is_surface else 0.0,
            color_weight=config.color_weight,
        )
    m = len(clusters)
    area_per_sample = points.total_area / float(max(points.count, 1))
    bmin_64 = bbox_min.astype(np.float64)
    bmax_64 = bbox_max.astype(np.float64)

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
            if config.area_calibration:
                cluster_area = float(len(idx)) * area_per_sample
                target_prod = 0.22 * cluster_area
                cur_prod = max(float(s_clamped[0]) * float(s_clamped[1]), 1e-12)
                k_area = float(np.clip(np.sqrt(target_prod / cur_prod), 0.85, 1.35))
                s0 = float(np.clip(float(s_clamped[0]) * k_area, min_scale, max_scale))
                s1 = float(np.clip(float(s_clamped[1]) * k_area, min_scale, max_scale))
                s2_cap = max(min_scale, s0 / max(config.max_anisotropy, 1.0))
                s2 = float(np.clip(float(s_clamped[2]), min_scale, s2_cap))
                s_clamped = np.array([s0, s1, s2], dtype=np.float32)
            # Bounded curvature sagitta offset along outward normal (clamped strictly to bbox)
            if len(idx) >= 4:
                proj = centered @ n_final
                q70 = float(np.percentile(proj, 70))
                if q70 > 0.0:
                    shift = min(0.45 * q70, 0.5 * float(s_clamped[2]))
                    mu = np.clip(mu + n_final * shift, bmin_64, bmax_64)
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
