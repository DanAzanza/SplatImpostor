"""Unit tests for surface sampling (solid, vertex colors, alpha clip) and outlier filtering."""

from __future__ import annotations

import numpy as np
import pytest

from splat_impostor.core import (
    AlphaMode,
    MaterialSampleSource,
    MeshTriangleData,
    SampledPoints,
    TextureBuffer,
    filter_spatial_outliers,
    sample_surface,
)


def _make_unit_quad() -> MeshTriangleData:
    v0 = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32)
    v1 = np.array([[2.0, 0.0, 0.0], [2.0, 0.0, 2.0]], dtype=np.float32)
    v2 = np.array([[2.0, 0.0, 2.0], [0.0, 0.0, 2.0]], dtype=np.float32)
    uv0 = np.array([[0.0, 0.0], [0.0, 0.0]], dtype=np.float32)
    uv1 = np.array([[1.0, 0.0], [1.0, 1.0]], dtype=np.float32)
    uv2 = np.array([[1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
    nrm = np.array([[0.0, -1.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float32)
    mat_idx = np.array([0, 0], dtype=np.int32)
    return MeshTriangleData(v0, v1, v2, uv0, uv1, uv2, nrm, mat_idx)


def test_alpha_masking_excludes_100pct_of_transparent_half() -> None:
    quad = _make_unit_quad()
    tex = np.zeros((64, 64, 4), dtype=np.float32)
    tex[:, :32, :] = np.array([0.1, 0.6, 0.1, 1.0], dtype=np.float32)
    tex[:, 32:, :] = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    materials = {
        0: MaterialSampleSource(
            0, "HalfMask", texture=TextureBuffer(tex, is_linear=True, origin_bottom_left=True)
        )
    }

    pts = sample_surface(
        quad,
        materials,
        target_samples=4000,
        alpha_mode=AlphaMode.ALPHA_CLIP,
        alpha_threshold=0.5,
        seed=7,
    )
    assert pts.count == 4000
    assert int(np.count_nonzero(pts.positions[:, 0] > 1.0)) == 0
    assert np.all(pts.alpha >= 0.5)
    assert np.allclose(pts.albedo[:, 1], 0.6, atol=1e-4)
    assert np.allclose(pts.albedo[:, 0], 0.1, atol=1e-4)


def test_solid_ignore_alpha_keeps_transparent_half() -> None:
    quad = _make_unit_quad()
    zero_alpha = np.full((16, 16, 4), [0.3, 0.4, 0.5, 0.0], dtype=np.float32)
    materials = {0: MaterialSampleSource(0, "Solid", texture=TextureBuffer(zero_alpha))}
    pts = sample_surface(quad, materials, target_samples=500, alpha_mode=AlphaMode.IGNORE, seed=1)
    assert pts.count == 500
    assert np.all(pts.alpha == 1.0)
    assert np.allclose(pts.albedo, [0.3, 0.4, 0.5], atol=1e-4)


def test_vertical_v_origin_bottom_left_matches_blender_image_pixels() -> None:
    quad = _make_unit_quad()
    tex = np.zeros((64, 64, 4), dtype=np.float32)
    tex[32:, :, :] = np.array([0.2, 0.8, 0.2, 1.0], dtype=np.float32)
    materials = {
        0: MaterialSampleSource(
            0, "TopHalf", texture=TextureBuffer(tex, is_linear=True, origin_bottom_left=True)
        )
    }

    pts = sample_surface(
        quad, materials, target_samples=2000, alpha_mode=AlphaMode.ALPHA_CLIP, seed=11
    )
    assert pts.count == 2000
    assert int(np.count_nonzero(pts.positions[:, 2] < 0.99)) == 0


def test_srgb_texture_is_linearized_without_touching_alpha() -> None:
    quad = _make_unit_quad()
    tex = np.full((16, 16, 4), [0.5, 0.5, 0.5, 0.75], dtype=np.float32)
    materials = {
        0: MaterialSampleSource(
            0, "SRGBLeaf", texture=TextureBuffer(tex, is_linear=False, origin_bottom_left=True)
        )
    }
    pts = sample_surface(
        quad, materials, target_samples=200, alpha_mode=AlphaMode.ALPHA_CLIP, seed=1
    )
    assert np.allclose(pts.albedo, 0.21404, atol=1e-3)
    assert np.allclose(pts.alpha, 0.75, atol=1e-4)


def test_area_weighted_sampling_matches_triangle_area_ratio() -> None:
    v0 = np.array([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], dtype=np.float32)
    v1 = np.array([[1.0, 0.0, 0.0], [13.0, 0.0, 0.0]], dtype=np.float32)
    v2 = np.array([[0.0, 0.0, 1.0], [10.0, 0.0, 3.0]], dtype=np.float32)
    uv = np.zeros((2, 2), dtype=np.float32)
    nrm = np.array([[0.0, -1.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float32)
    mesh = MeshTriangleData(v0, v1, v2, uv, uv, uv, nrm, np.array([0, 0], dtype=np.int32))
    materials = {0: MaterialSampleSource(0, "Solid", base_color_linear=(0.2, 0.5, 0.1, 1.0))}

    pts = sample_surface(mesh, materials, target_samples=5000, alpha_mode=AlphaMode.IGNORE, seed=3)
    big_fraction = float(np.mean(pts.positions[:, 0] > 5.0))
    assert abs(big_fraction - 0.9) < 0.025


def test_separate_alpha_luma_map() -> None:
    quad = _make_unit_quad()
    rgb_tex = np.full((16, 16, 4), [0.3, 0.7, 0.2, 1.0], dtype=np.float32)
    alpha_tex = np.zeros((16, 16, 4), dtype=np.float32)
    alpha_tex[:, :8, :3] = 1.0
    alpha_tex[:, :, 3] = 1.0
    materials = {
        0: MaterialSampleSource(
            0,
            "SepAlpha",
            texture=TextureBuffer(rgb_tex, is_linear=True),
            alpha_texture=TextureBuffer(alpha_tex, is_linear=True),
            alpha_from_luma=True,
        )
    }
    pts = sample_surface(
        quad, materials, target_samples=500, alpha_mode=AlphaMode.ALPHA_CLIP, seed=5
    )
    assert int(np.count_nonzero(pts.positions[:, 0] > 1.0)) == 0


def test_separate_red_channel_alpha_mask() -> None:
    quad = _make_unit_quad()
    rgb_tex = np.full((16, 16, 4), [0.3, 0.7, 0.2, 1.0], dtype=np.float32)
    alpha_tex = np.zeros((16, 16, 4), dtype=np.float32)
    # Left half: red-only mask (1, 0, 0); right half: green-only (0, 1, 0)
    alpha_tex[:, :8, 0] = 1.0
    alpha_tex[:, 8:, 1] = 1.0
    alpha_tex[:, :, 3] = 1.0
    materials = {
        0: MaterialSampleSource(
            0,
            "RedMask",
            texture=TextureBuffer(rgb_tex, is_linear=True),
            alpha_texture=TextureBuffer(alpha_tex, is_linear=True),
            alpha_channel="R",
        )
    }
    pts = sample_surface(
        quad, materials, target_samples=500, alpha_mode=AlphaMode.ALPHA_CLIP, seed=7
    )
    assert pts.count == 500
    assert int(np.count_nonzero(pts.positions[:, 0] > 1.0)) == 0


def test_sampling_negative_zero_triangles_and_all_transparent() -> None:
    empty = MeshTriangleData(
        np.zeros((0, 3), np.float32),
        np.zeros((0, 3), np.float32),
        np.zeros((0, 3), np.float32),
        np.zeros((0, 2), np.float32),
        np.zeros((0, 2), np.float32),
        np.zeros((0, 2), np.float32),
        np.zeros((0, 3), np.float32),
        np.zeros((0,), np.int32),
    )
    with pytest.raises(ValueError, match="0 triangles"):
        sample_surface(empty, {}, target_samples=100)

    quad = _make_unit_quad()
    zero_alpha = np.zeros((16, 16, 4), dtype=np.float32)
    materials = {0: MaterialSampleSource(0, "EmptyAlpha", texture=TextureBuffer(zero_alpha))}
    with pytest.raises(ValueError, match="0 points"):
        sample_surface(
            quad,
            materials,
            target_samples=100,
            alpha_mode=AlphaMode.ALPHA_CLIP,
            alpha_threshold=0.5,
            max_rounds=3,
        )

    with pytest.raises(ValueError, match="target_samples"):
        sample_surface(quad, materials, target_samples=0)

    z_pts = np.zeros((1, 3), dtype=np.float32)
    z_uv = np.zeros((1, 2), dtype=np.float32)
    degenerate = MeshTriangleData(
        z_pts, z_pts, z_pts, z_uv, z_uv, z_uv,
        np.array([[0.0, 0.0, 1.0]], np.float32), np.zeros(1, np.int32),
    )
    with pytest.raises(ValueError, match="zero"):
        sample_surface(degenerate, {}, target_samples=10)


def test_outlier_filter_removes_far_stray_point() -> None:
    rng = np.random.default_rng(12)
    core = rng.uniform(-1.0, 1.0, size=(300, 3)).astype(np.float32)
    stray = np.array([[5.0, 5.0, 5.0]], dtype=np.float32)
    pos = np.concatenate([core, stray], axis=0)
    nrm = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (301, 1))
    col = np.tile(np.array([0.2, 0.6, 0.1], dtype=np.float32), (301, 1))
    alp = np.ones(301, dtype=np.float32)
    pts = SampledPoints(pos, nrm, col, alp, total_area=1.0)
    filtered = filter_spatial_outliers(
        pts,
        bbox_min=np.array([-1.0, -1.0, -1.0], dtype=np.float32),
        bbox_max=np.array([1.0, 1.0, 1.0], dtype=np.float32),
    )
    assert filtered.count == 300
    assert float(np.max(np.abs(filtered.positions))) <= 1.05
