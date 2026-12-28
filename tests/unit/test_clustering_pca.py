"""Unit tests for k-d clustering, PCA ellipsoid fitting, quaternions, and normals."""

from __future__ import annotations

import numpy as np
import pytest

from splat_impostor.core import (
    AssetPreset,
    SampledPoints,
    SplatCloud,
    SplatConfig,
    assert_cloud_finite,
    covariance_to_ellipsoid,
    fit_splats_lod1,
    quaternion_wxyz_to_rotation_matrix,
    rotation_matrix_to_quaternion_wxyz,
)


def test_quaternion_covariance_roundtrip_on_tilted_ellipsoid() -> None:
    rng = np.random.default_rng(101)
    q_rand = rng.normal(size=4)
    q_rand /= np.linalg.norm(q_rand)
    rot_true = quaternion_wxyz_to_rotation_matrix(q_rand)
    sigmas = np.array([0.6, 0.25, 0.08], dtype=np.float64)
    cov_true = (rot_true * (sigmas**2)[None, :]) @ rot_true.T

    _clamped, raw_scales, quat = covariance_to_ellipsoid(
        cov_true, scale_multiplier=1.4, min_scale=0.01, max_scale=2.0, max_anisotropy=10.0
    )
    assert abs(float(np.linalg.norm(quat)) - 1.0) < 1e-5
    rot_rec = quaternion_wxyz_to_rotation_matrix(quat)
    cov_rec = (rot_rec * (raw_scales.astype(np.float64) ** 2)[None, :]) @ rot_rec.T
    assert np.allclose(cov_rec, cov_true, atol=1e-5)
    assert np.allclose(raw_scales, sigmas, atol=1e-5)


def test_rotation_matrix_to_quaternion_all_shepperd_branches() -> None:
    mats = [
        np.eye(3, dtype=np.float64),
        np.diag([1.0, -1.0, -1.0]),
        np.diag([-1.0, 1.0, -1.0]),
        np.diag([-1.0, -1.0, 1.0]),
    ]
    for m in mats:
        q = rotation_matrix_to_quaternion_wxyz(m)
        assert abs(float(np.linalg.norm(q)) - 1.0) < 1e-6
        assert q[0] >= 0.0
        assert np.allclose(quaternion_wxyz_to_rotation_matrix(q), m, atol=1e-5)


def test_lod1_invariants_coplanar_single_point_and_hemisphere_alignment() -> None:
    rng = np.random.default_rng(77)
    pts_a = rng.uniform([-1.0, -1.0, 0.5], [1.0, 1.0, 0.5], size=(120, 3)).astype(np.float32)
    pts_b = np.array([[0.9, 0.8, 1.5]], dtype=np.float32)
    positions = np.concatenate([pts_a, pts_b], axis=0)
    normals = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (121, 1))
    normals[::2] *= -1.0
    albedo = np.tile(np.array([0.15, 0.45, 0.12], dtype=np.float32), (121, 1))
    alpha = np.ones(121, dtype=np.float32)
    sampled = SampledPoints(positions, normals, albedo, alpha, total_area=4.0)

    cfg = SplatConfig.for_preset(
        AssetPreset.FOLIAGE_HYBRID,
        lod_counts=(25, 10, 4),
        min_scale_override=0.02,
        max_scale_override=0.6,
        max_anisotropy=4.0,
        min_opacity=0.5,
        max_opacity=0.95,
    )
    bmin = np.min(positions, axis=0)
    bmax = np.max(positions, axis=0)
    cloud = fit_splats_lod1(sampled, bmin, bmax, cfg)

    assert cloud.count == 25
    for arr in (
        cloud.positions, cloud.scales, cloud.raw_scales, cloud.rotations,
        cloud.albedo, cloud.canopy_normals, cloud.ao, cloud.opacity,
    ):
        assert bool(np.all(np.isfinite(arr)))

    assert np.all(np.abs(np.linalg.norm(cloud.rotations, axis=1) - 1.0) < 1e-5)
    assert np.all(np.abs(np.linalg.norm(cloud.canopy_normals, axis=1) - 1.0) < 1e-5)
    assert np.all(cloud.scales >= 0.02 - 1e-6)
    assert np.all(cloud.scales <= 0.6 + 1e-6)
    aniso = np.max(cloud.scales, axis=1) / np.min(cloud.scales, axis=1)
    assert np.all(aniso <= cfg.max_anisotropy + 1e-4)
    assert np.all((cloud.ao >= 0.0) & (cloud.ao <= 1.0))
    assert np.all((cloud.opacity >= 0.0) & (cloud.opacity <= 1.0))


def test_lod1_is_bit_identical_deterministic() -> None:
    rng = np.random.default_rng(55)
    pos = rng.normal(loc=[0.0, 0.0, 3.0], scale=1.0, size=(500, 3)).astype(np.float32)
    nrm = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (500, 1))
    col = np.tile(np.array([0.2, 0.5, 0.1], dtype=np.float32), (500, 1))
    alp = np.ones(500, dtype=np.float32)
    pts = SampledPoints(pos, nrm, col, alp, total_area=5.0)
    cfg = SplatConfig(lod_counts=(40, 15, 5), seed=42)
    bmin, bmax = np.min(pos, axis=0), np.max(pos, axis=0)

    c1 = fit_splats_lod1(pts, bmin, bmax, cfg)
    c2 = fit_splats_lod1(pts, bmin, bmax, cfg)
    assert np.array_equal(c1.positions, c2.positions)
    assert np.array_equal(c1.scales, c2.scales)
    assert np.array_equal(c1.rotations, c2.rotations)
    assert np.array_equal(c1.albedo, c2.albedo)


def test_lod1_rejects_empty_samples_and_non_finite_cloud() -> None:
    empty = SampledPoints(
        positions=np.zeros((0, 3), dtype=np.float32),
        normals=np.zeros((0, 3), dtype=np.float32),
        albedo=np.zeros((0, 3), dtype=np.float32),
        alpha=np.zeros((0,), dtype=np.float32),
        total_area=0.0,
    )
    with pytest.raises(ValueError, match="0 sampled points"):
        fit_splats_lod1(empty, np.zeros(3, np.float32), np.ones(3, np.float32), SplatConfig())

    one = np.ones((1, 3), dtype=np.float32)
    bad_cloud = SplatCloud(
        positions=np.array([[np.nan, 0.0, 0.0]], dtype=np.float32),
        scales=one, raw_scales=one,
        rotations=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        albedo=one * 0.5,
        canopy_normals=np.array([[0.0, 0.0, 1.0]], dtype=np.float32),
        ao=np.array([0.5], dtype=np.float32),
        opacity=np.array([0.8], dtype=np.float32),
        weights=np.array([1.0], dtype=np.float32),
    )
    with pytest.raises(ValueError, match="Non-finite"):
        assert_cloud_finite(bad_cloud)

    inf_cloud = SplatCloud(
        positions=np.zeros((1, 3), dtype=np.float32),
        scales=np.array([[np.inf, 0.1, 0.1]], dtype=np.float32),
        raw_scales=one,
        rotations=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        albedo=one * 0.5,
        canopy_normals=np.array([[0.0, 0.0, 1.0]], dtype=np.float32),
        ao=np.array([0.5], dtype=np.float32),
        opacity=np.array([0.8], dtype=np.float32),
        weights=np.array([1.0], dtype=np.float32),
    )
    with pytest.raises(ValueError, match="Non-finite"):
        assert_cloud_finite(inf_cloud)


def test_slic_3d_lloyd_reduces_color_bleed_and_is_deterministic() -> None:
    rng = np.random.default_rng(2026)
    xs = rng.uniform(-1.0, 1.0, size=1200).astype(np.float32)
    ys = rng.uniform(-0.5, 0.5, size=1200).astype(np.float32)
    zs = np.zeros_like(xs)
    positions = np.stack([xs, ys, zs], axis=1)
    normals = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (1200, 1))
    # Diagonal two-color seam so axis/initial splits straddle the boundary
    blue = np.array([0.05, 0.12, 0.70], dtype=np.float32)
    yellow = np.array([0.92, 0.85, 0.10], dtype=np.float32)
    is_yellow = (xs + 0.6 * ys) > 0.0
    albedo = np.where(is_yellow[:, None], yellow[None, :], blue[None, :]).astype(np.float32)
    pts = SampledPoints(positions, normals, albedo, np.ones(1200, np.float32), total_area=2.0)
    bmin, bmax = np.min(positions, axis=0), np.max(positions, axis=0)

    cfg_no_lloyd = SplatConfig.for_preset(
        AssetPreset.SOLID_ASSET, lod_counts=(64, 24, 8), lloyd_iterations=0, feature_split_weight=0.0
    )
    cfg_slic = SplatConfig.for_preset(
        AssetPreset.SOLID_ASSET, lod_counts=(64, 24, 8), lloyd_iterations=4, color_weight=3.0
    )
    c_base = fit_splats_lod1(pts, bmin, bmax, cfg_no_lloyd)
    c_slic_1 = fit_splats_lod1(pts, bmin, bmax, cfg_slic)
    c_slic_2 = fit_splats_lod1(pts, bmin, bmax, cfg_slic)

    assert np.array_equal(c_slic_1.positions, c_slic_2.positions)
    assert np.array_equal(c_slic_1.albedo, c_slic_2.albedo)
    # Distance to nearest pure color measures boundary bleed across the seam
    def _mean_bleed(cols: np.ndarray) -> float:
        db = np.linalg.norm(cols - blue[None, :], axis=1)
        dy = np.linalg.norm(cols - yellow[None, :], axis=1)
        return float(np.mean(np.minimum(db, dy)))

    assert _mean_bleed(c_slic_1.albedo) < _mean_bleed(c_base.albedo)
    assert np.all(np.abs(np.linalg.norm(c_slic_1.rotations, axis=1) - 1.0) < 1e-5)
    assert np.all(np.abs(np.linalg.norm(c_slic_1.canopy_normals, axis=1) - 1.0) < 1e-5)


def test_feature_adaptive_split_allocates_more_splats_to_detail_region() -> None:
    rng = np.random.default_rng(99)
    n_half = 800
    x_l = rng.uniform(-1.0, -0.01, size=n_half).astype(np.float32)
    y_l = rng.uniform(-0.5, 0.5, size=n_half).astype(np.float32)
    x_r = rng.uniform(0.01, 1.0, size=n_half).astype(np.float32)
    y_r = rng.uniform(-0.5, 0.5, size=n_half).astype(np.float32)
    positions = np.stack(
        [np.concatenate([x_l, x_r]), np.concatenate([y_l, y_r]), np.zeros(2 * n_half, np.float32)],
        axis=1,
    )
    normals = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float32), (2 * n_half, 1))
    col_l = np.full((n_half, 3), 0.5, dtype=np.float32)
    checker = ((np.floor(x_r * 6.0) + np.floor(y_r * 6.0)) % 2 == 0).astype(np.float32)
    col_r = np.where(checker[:, None] > 0.5, 0.95, 0.05).astype(np.float32)
    col_r = np.broadcast_to(col_r, (n_half, 3)).copy()
    albedo = np.concatenate([col_l, col_r], axis=0)
    pts = SampledPoints(positions, normals, albedo, np.ones(2 * n_half, np.float32), total_area=2.0)

    cfg = SplatConfig.for_preset(
        AssetPreset.SOLID_ASSET,
        lod_counts=(80, 24, 8),
        lloyd_iterations=0,
        feature_split_weight=2.0,
    )
    cloud = fit_splats_lod1(pts, np.min(positions, axis=0), np.max(positions, axis=0), cfg)
    flat_cnt = int(np.count_nonzero(cloud.positions[:, 0] < 0.0))
    detail_cnt = int(np.count_nonzero(cloud.positions[:, 0] >= 0.0))
    assert detail_cnt > flat_cnt, f"Expected more splats on textured half: {detail_cnt} vs {flat_cnt}"
