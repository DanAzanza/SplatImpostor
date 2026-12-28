"""Area-weighted surface sampling supporting solid meshes, vertex colors, and alpha clipping."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .color import rec709_luminance, srgb_to_linear
from .models import (
    NEUTRAL_FALLBACK_ALBEDO,
    AlphaMode,
    MaterialSampleSource,
    MeshTriangleData,
    SampledPoints,
    TextureBuffer,
)

Float32Array = NDArray[np.float32]


def _normalize_tex_linear_rgba(tex: TextureBuffer) -> Float32Array:
    rgba = np.asarray(tex.rgba, dtype=np.float32)
    if tex.is_linear:
        return np.clip(rgba, 0.0, 1.0)
    out = np.empty_like(rgba, dtype=np.float32)
    out[..., :3] = srgb_to_linear(rgba[..., :3])
    out[..., 3] = np.clip(rgba[..., 3], 0.0, 1.0)
    return out


def sample_texture_bilinear(
    rgba: Float32Array,
    uv: Float32Array,
    origin_bottom_left: bool = True,
) -> Float32Array:
    """Sample an RGBA image with repeat wrapping and alpha-weighted bilinear RGB filtering."""
    h, w, _ = rgba.shape
    u = np.mod(uv[:, 0], 1.0)
    v = np.mod(uv[:, 1], 1.0)
    x = u * np.float32(w - 1)
    y = v * np.float32(h - 1) if origin_bottom_left else (1.0 - v) * np.float32(h - 1)

    x0 = np.floor(x).astype(np.int32)
    y0 = np.floor(y).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (x - x0)[:, None].astype(np.float32)
    fy = (y - y0)[:, None].astype(np.float32)

    c00 = rgba[y0, x0]
    c10 = rgba[y0, x1]
    c01 = rgba[y1, x0]
    c11 = rgba[y1, x1]

    w00 = (1.0 - fx) * (1.0 - fy)
    w10 = fx * (1.0 - fy)
    w01 = (1.0 - fx) * fy
    w11 = fx * fy

    alpha = w00 * c00[:, 3:4] + w10 * c10[:, 3:4] + w01 * c01[:, 3:4] + w11 * c11[:, 3:4]
    aw00 = w00 * c00[:, 3:4]
    aw10 = w10 * c10[:, 3:4]
    aw01 = w01 * c01[:, 3:4]
    aw11 = w11 * c11[:, 3:4]
    aw_sum = aw00 + aw10 + aw01 + aw11
    rgb_num = aw00 * c00[:, :3] + aw10 * c10[:, :3] + aw01 * c01[:, :3] + aw11 * c11[:, :3]
    rgb_fallback = w00 * c00[:, :3] + w10 * c10[:, :3] + w01 * c01[:, :3] + w11 * c11[:, :3]
    rgb = np.where(aw_sum > 1e-6, rgb_num / np.maximum(aw_sum, 1e-6), rgb_fallback)

    out = np.empty((int(uv.shape[0]), 4), dtype=np.float32)
    out[:, :3] = np.clip(rgb, 0.0, 1.0)
    out[:, 3:4] = np.clip(alpha, 0.0, 1.0)
    return out


def _evaluate_material_batch(
    mat_ids: NDArray[np.int32],
    uvs: Float32Array,
    vertex_colors: Float32Array | None,
    materials: dict[int, MaterialSampleSource],
    linear_cache: dict[int, tuple[Float32Array | None, Float32Array | None]],
    alpha_mode: AlphaMode,
) -> tuple[Float32Array, Float32Array]:
    """Evaluate albedo and alpha with priority: Texture -> Vertex Color -> Base Color -> Gray."""
    n = int(uvs.shape[0])
    neutral = np.asarray(NEUTRAL_FALLBACK_ALBEDO[:3], dtype=np.float32)
    albedo = np.empty((n, 3), dtype=np.float32)
    alpha = np.ones(n, dtype=np.float32)

    for mat_id in np.unique(mat_ids):
        mask = mat_ids == mat_id
        src = materials.get(int(mat_id))
        if src is None:
            albedo[mask] = vertex_colors[mask] if vertex_colors is not None else neutral
            alpha[mask] = 1.0
            continue

        cached_tex, cached_alpha = linear_cache[int(mat_id)]
        uv_sub = uvs[mask]
        if cached_tex is not None and src.texture is not None:
            sampled = sample_texture_bilinear(
                cached_tex, uv_sub, origin_bottom_left=src.texture.origin_bottom_left
            )
            albedo[mask] = sampled[:, :3]
            a_vals = sampled[:, 3]
        else:
            if vertex_colors is not None:
                albedo[mask] = vertex_colors[mask]
            else:
                albedo[mask] = np.asarray(src.base_color_linear[:3], dtype=np.float32)
            a_vals = np.full(int(mask.sum()), float(src.base_color_linear[3]), dtype=np.float32)

        if alpha_mode == AlphaMode.ALPHA_CLIP:
            if cached_alpha is not None and src.alpha_texture is not None:
                a_sampled = sample_texture_bilinear(
                    cached_alpha,
                    uv_sub,
                    origin_bottom_left=src.alpha_texture.origin_bottom_left,
                )
                ch = src.alpha_channel.upper() or ("LUMA" if src.alpha_from_luma else "A")
                if ch == "R":
                    a_vals = a_sampled[:, 0]
                elif ch == "G":
                    a_vals = a_sampled[:, 1]
                elif ch == "B":
                    a_vals = a_sampled[:, 2]
                elif ch == "LUMA":
                    a_vals = rec709_luminance(a_sampled[:, :3])
                else:
                    a_vals = a_sampled[:, 3]
            alpha[mask] = np.clip(a_vals, 0.0, 1.0)
        else:
            alpha[mask] = 1.0

    return albedo, alpha


def _interpolate_normals(
    mesh: MeshTriangleData,
    tri_idx: NDArray[np.intp],
    b0: Float32Array,
    b1: Float32Array,
    b2: Float32Array,
    safe_face_normals: Float32Array,
) -> Float32Array:
    if mesh.n0 is not None and mesh.n1 is not None and mesh.n2 is not None:
        raw = b0 * mesh.n0[tri_idx] + b1 * mesh.n1[tri_idx] + b2 * mesh.n2[tri_idx]
        lengths = np.linalg.norm(raw, axis=1, keepdims=True)
        return np.where(
            lengths > 1e-8,
            raw / np.maximum(lengths, 1e-8),
            safe_face_normals[tri_idx],
        ).astype(np.float32)
    return safe_face_normals[tri_idx]


def sample_surface(
    mesh: MeshTriangleData,
    materials: dict[int, MaterialSampleSource],
    target_samples: int,
    alpha_mode: AlphaMode = AlphaMode.IGNORE,
    alpha_threshold: float = 0.5,
    seed: int = 42,
    max_rounds: int = 12,
) -> SampledPoints:
    """Draw area-weighted surface points honoring ``alpha_mode`` and optional corner attributes."""
    if mesh.triangle_count == 0:
        raise ValueError("Cannot sample surface: mesh has 0 triangles")
    if target_samples <= 0:
        raise ValueError(f"target_samples must be > 0, got {target_samples}")

    e1 = mesh.v1 - mesh.v0
    e2 = mesh.v2 - mesh.v0
    cross = np.cross(e1, e2)
    areas = (0.5 * np.linalg.norm(cross, axis=1)).astype(np.float64)
    total_area = float(np.sum(areas))
    if not np.isfinite(total_area) or total_area <= 1e-12:
        raise ValueError("Cannot sample surface: total triangle area is zero")

    cdf = np.cumsum(areas / total_area)
    cdf[-1] = 1.0

    n_len = np.linalg.norm(mesh.face_normals, axis=1, keepdims=True)
    safe_face_normals = np.where(
        n_len > 1e-8,
        mesh.face_normals / np.maximum(n_len, 1e-8),
        np.array([0.0, 0.0, 1.0], dtype=np.float32),
    ).astype(np.float32)

    linear_cache: dict[int, tuple[Float32Array | None, Float32Array | None]] = {}
    for mat_id, src in materials.items():
        tex_arr = _normalize_tex_linear_rgba(src.texture) if src.texture is not None else None
        alpha_arr = (
            _normalize_tex_linear_rgba(src.alpha_texture)
            if src.alpha_texture is not None
            else None
        )
        linear_cache[mat_id] = (tex_arr, alpha_arr)

    has_vcols = mesh.c0 is not None and mesh.c1 is not None and mesh.c2 is not None
    rng = np.random.default_rng(seed)

    # Solid fast-path: exact single draw without alpha rejection
    if alpha_mode == AlphaMode.IGNORE:
        tri_idx = np.searchsorted(cdf, rng.random(target_samples), side="right")
        tri_idx = np.minimum(tri_idx, mesh.triangle_count - 1)
        r1 = np.sqrt(rng.random(target_samples)).astype(np.float32)
        u2 = rng.random(target_samples).astype(np.float32)
        b0 = (np.float32(1.0) - r1)[:, None].astype(np.float32)
        b1 = (r1 * (np.float32(1.0) - u2))[:, None].astype(np.float32)
        b2 = (r1 * u2)[:, None].astype(np.float32)

        pts = (b0 * mesh.v0[tri_idx] + b1 * mesh.v1[tri_idx] + b2 * mesh.v2[tri_idx]).astype(
            np.float32
        )
        uvs = (b0 * mesh.uv0[tri_idx] + b1 * mesh.uv1[tri_idx] + b2 * mesh.uv2[tri_idx]).astype(
            np.float32
        )
        vcols = (
            np.clip(
                b0 * mesh.c0[tri_idx] + b1 * mesh.c1[tri_idx] + b2 * mesh.c2[tri_idx], 0.0, 1.0
            ).astype(np.float32)
            if has_vcols and mesh.c0 is not None and mesh.c1 is not None and mesh.c2 is not None
            else None
        )
        nrms = _interpolate_normals(mesh, tri_idx, b0, b1, b2, safe_face_normals)
        albedo, alpha = _evaluate_material_batch(
            mesh.material_indices[tri_idx],
            uvs,
            vcols,
            materials,
            linear_cache,
            alpha_mode=AlphaMode.IGNORE,
        )
        return SampledPoints(
            positions=pts,
            normals=nrms,
            albedo=np.clip(albedo, 0.0, 1.0).astype(np.float32),
            alpha=alpha,
            total_area=total_area,
        )

    pos_chunks: list[Float32Array] = []
    nrm_chunks: list[Float32Array] = []
    col_chunks: list[Float32Array] = []
    alp_chunks: list[Float32Array] = []
    collected = 0
    est_hit_rate = 0.5

    for _round_idx in range(max_rounds):
        remaining = target_samples - collected
        if remaining <= 0:
            break
        batch_size = int(min(max(remaining / max(est_hit_rate, 0.05) * 1.15, remaining), 250_000))
        tri_idx = np.searchsorted(cdf, rng.random(batch_size), side="right")
        tri_idx = np.minimum(tri_idx, mesh.triangle_count - 1)

        r1 = np.sqrt(rng.random(batch_size)).astype(np.float32)
        u2 = rng.random(batch_size).astype(np.float32)
        b0 = (np.float32(1.0) - r1)[:, None].astype(np.float32)
        b1 = (r1 * (np.float32(1.0) - u2))[:, None].astype(np.float32)
        b2 = (r1 * u2)[:, None].astype(np.float32)

        uvs = (b0 * mesh.uv0[tri_idx] + b1 * mesh.uv1[tri_idx] + b2 * mesh.uv2[tri_idx]).astype(
            np.float32
        )
        vcols = (
            np.clip(
                b0 * mesh.c0[tri_idx] + b1 * mesh.c1[tri_idx] + b2 * mesh.c2[tri_idx], 0.0, 1.0
            ).astype(np.float32)
            if has_vcols and mesh.c0 is not None and mesh.c1 is not None and mesh.c2 is not None
            else None
        )
        mat_ids = mesh.material_indices[tri_idx]
        albedo, alpha = _evaluate_material_batch(
            mat_ids, uvs, vcols, materials, linear_cache, alpha_mode=AlphaMode.ALPHA_CLIP
        )

        keep = alpha >= np.float32(alpha_threshold)
        hit_count = int(np.count_nonzero(keep))
        est_hit_rate = max(hit_count / max(batch_size, 1), 0.02)
        if hit_count == 0:
            continue

        kept_tri = tri_idx[keep]
        kb0, kb1, kb2 = b0[keep], b1[keep], b2[keep]
        pts = (
            kb0 * mesh.v0[kept_tri] + kb1 * mesh.v1[kept_tri] + kb2 * mesh.v2[kept_tri]
        ).astype(np.float32)
        nrms = _interpolate_normals(mesh, kept_tri, kb0, kb1, kb2, safe_face_normals)
        cols = np.clip(albedo[keep], 0.0, 1.0).astype(np.float32)
        alps = alpha[keep].astype(np.float32)

        take = min(hit_count, remaining)
        pos_chunks.append(pts[:take])
        nrm_chunks.append(nrms[:take])
        col_chunks.append(cols[:take])
        alp_chunks.append(alps[:take])
        collected += take

    if collected == 0:
        raise ValueError(
            "Alpha-aware sampling produced 0 points above threshold "
            f"{alpha_threshold:.3f}. Check alpha masks or lower alpha_threshold."
        )

    return SampledPoints(
        positions=np.concatenate(pos_chunks, axis=0),
        normals=np.concatenate(nrm_chunks, axis=0),
        albedo=np.concatenate(col_chunks, axis=0),
        alpha=np.concatenate(alp_chunks, axis=0),
        total_area=total_area,
    )


def filter_spatial_outliers(
    points: SampledPoints,
    bbox_min: Float32Array,
    bbox_max: Float32Array,
    grid_res: int = 24,
) -> SampledPoints:
    """Drop isolated stray samples using an O(N) 3D voxel-grid 26-neighbor density filter."""
    n = points.count
    if n <= 64:
        return points

    extent = np.maximum(bbox_max - bbox_min, np.float32(1e-4))
    margin = extent * np.float32(0.05)
    in_bounds = np.all(
        (points.positions >= (bbox_min - margin)) & (points.positions <= (bbox_max + margin)),
        axis=1,
    )

    norm_coords = np.clip((points.positions - bbox_min) / extent, 0.0, 1.0)
    idx = np.minimum((norm_coords * (grid_res - 1)).astype(np.int32), grid_res - 1)
    flat_idx = (idx[:, 0] * grid_res + idx[:, 1]) * grid_res + idx[:, 2]
    occ = np.bincount(flat_idx, minlength=grid_res**3).reshape((grid_res, grid_res, grid_res))

    padded = np.pad((occ > 0).astype(np.int32), 1, mode="constant")
    neighbor_occ = np.zeros_like(occ, dtype=np.int32)
    for dx in (0, 1, 2):
        for dy in (0, 1, 2):
            for dz in (0, 1, 2):
                neighbor_occ += padded[dx : dx + grid_res, dy : dy + grid_res, dz : dz + grid_res]

    cell_count = occ[idx[:, 0], idx[:, 1], idx[:, 2]]
    n_occ = neighbor_occ[idx[:, 0], idx[:, 1], idx[:, 2]]
    keep = in_bounds & ((cell_count >= 2) | (n_occ >= 2))

    kept = int(np.count_nonzero(keep))
    if kept == 0 or kept < int(0.75 * n):
        keep = in_bounds if int(np.count_nonzero(in_bounds)) > 0 else np.ones(n, dtype=bool)

    return SampledPoints(
        positions=points.positions[keep],
        normals=points.normals[keep],
        albedo=points.albedo[keep],
        alpha=points.alpha[keep],
        total_area=points.total_area,
    )
