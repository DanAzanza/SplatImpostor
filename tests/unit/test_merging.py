"""Unit tests for hierarchical covariance merging (Parallel-Axis Theorem)."""

from __future__ import annotations

import numpy as np
import pytest

from foliage_splat_lod.core import (
    SplatCloud,
    SplatConfig,
    merge_gaussian_group,
    merge_splat_cloud,
    quaternion_wxyz_to_rotation_matrix,
)


def test_parallel_axis_theorem_matches_analytical_reference() -> None:
    positions = np.array([[-2.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float32)
    sigmas = np.array([0.5, 0.3, 0.2], dtype=np.float32)  # variances = [0.25, 0.09, 0.04]
    raw_scales = np.tile(sigmas, (2, 1))
    rotations = np.array([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    weights = np.array([1.0, 3.0], dtype=np.float32)
    albedo = np.array([[0.0, 0.4, 0.0], [0.4, 0.8, 0.4]], dtype=np.float32)
    normals = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    ao = np.array([0.4, 0.8], dtype=np.float32)
    opacity = np.array([0.6, 0.8], dtype=np.float32)

    cfg = SplatConfig(
        pca_scale_multiplier=1.4,
        min_scale=0.01,
        max_scale=10.0,
        max_anisotropy=20.0,
    )

    mu, scales, raw_out, quat, col_out, nrm_out, ao_out, _op_out, w_out = merge_gaussian_group(
        positions=positions,
        raw_scales=raw_scales,
        rotations=rotations,
        weights=weights,
        albedo=albedo,
        canopy_normals=normals,
        ao=ao,
        opacity=opacity,
        canopy_center=np.zeros(3, dtype=np.float64),
        half_extents=np.ones(3, dtype=np.float64),
        config=cfg,
    )

    # Expected weighted mean: 0.25*(-2) + 0.75*(2) = +1.0
    assert np.allclose(mu, np.array([1.0, 0.0, 0.0], dtype=np.float32), atol=1e-6)
    assert abs(w_out - 4.0) < 1e-6

    # Expected covariance = diag(0.25, 0.09, 0.04) + (0.25*(-3)^2 + 0.75*(1)^2) on X
    #                     = diag(0.25 + 3.0, 0.09, 0.04) = diag(3.25, 0.09, 0.04)
    expected_cov = np.diag([3.25, 0.09, 0.04])
    rot_rec = quaternion_wxyz_to_rotation_matrix(quat)
    cov_rec = (rot_rec * (raw_out.astype(np.float64) ** 2)[None, :]) @ rot_rec.T
    assert np.allclose(cov_rec, expected_cov, atol=1e-5)

    # Multiplier applied ONCE at output (not compounded onto raw_scales)
    assert np.allclose(scales, raw_out * np.float32(cfg.pca_scale_multiplier), atol=1e-5)
    assert abs(float(np.linalg.norm(quat)) - 1.0) < 1e-5
    assert abs(float(np.linalg.norm(nrm_out)) - 1.0) < 1e-5
    assert np.allclose(col_out, np.array([0.3, 0.7, 0.3], dtype=np.float32), atol=1e-5)
    assert abs(ao_out - 0.7) < 1e-5


def test_multilevel_merge_strictly_reduces_count_without_drift() -> None:
    rng = np.random.default_rng(19)
    n = 120
    pos = rng.uniform(-1.5, 1.5, size=(n, 3)).astype(np.float32)
    raw = np.full((n, 3), 0.12, dtype=np.float32)
    cfg = SplatConfig(
        lod_counts=(120, 40, 12),
        pca_scale_multiplier=1.4,
        min_scale=0.02,
        max_scale=2.0,
    )
    rot = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n, 1))
    col = np.tile(np.array([0.2, 0.5, 0.1], dtype=np.float32), (n, 1))
    nrm = pos / np.maximum(np.linalg.norm(pos, axis=1, keepdims=True), 1e-5)
    ao = np.full(n, 0.7, dtype=np.float32)
    op = np.full(n, 0.7, dtype=np.float32)
    w = np.ones(n, dtype=np.float32)

    lod1 = SplatCloud(pos, raw * 1.4, raw, rot, col, nrm, ao, op, w)
    bmin, bmax = np.min(pos, axis=0), np.max(pos, axis=0)
    lod2 = merge_splat_cloud(lod1, 40, bmin, bmax, cfg)
    lod3 = merge_splat_cloud(lod2, 12, bmin, bmax, cfg)

    assert lod1.count > lod2.count > lod3.count > 0
    assert lod2.count == 40
    assert lod3.count == 12
    # Major axis scales / raw_scales remains anchored to pca_scale_multiplier (no m^k drift)
    assert np.allclose(lod2.scales[:, 0] / lod2.raw_scales[:, 0], cfg.pca_scale_multiplier, atol=1e-4)
    assert np.allclose(lod3.scales[:, 0] / lod3.raw_scales[:, 0], cfg.pca_scale_multiplier, atol=1e-4)
    assert np.all(np.abs(np.linalg.norm(lod3.rotations, axis=1) - 1.0) < 1e-5)
    assert np.all(np.abs(np.linalg.norm(lod3.canopy_normals, axis=1) - 1.0) < 1e-5)
    assert np.all((lod3.opacity >= cfg.min_opacity) & (lod3.opacity <= cfg.max_opacity))


def test_merge_rejects_single_splat_and_handles_zero_weights_and_cancelling_normals() -> None:
    one_pos = np.array([[0.0, 0.0, 1.0]], dtype=np.float32)
    one_vec = np.array([[0.1, 0.1, 0.1]], dtype=np.float32)
    single = SplatCloud(
        positions=one_pos,
        scales=one_vec,
        raw_scales=one_vec,
        rotations=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        albedo=np.array([[0.2, 0.5, 0.1]], dtype=np.float32),
        canopy_normals=np.array([[0.0, 0.0, 1.0]], dtype=np.float32),
        ao=np.array([0.7], dtype=np.float32),
        opacity=np.array([0.8], dtype=np.float32),
        weights=np.array([1.0], dtype=np.float32),
    )
    with pytest.raises(ValueError, match="<= 1 splat"):
        merge_splat_cloud(single, 1, np.zeros(3, np.float32), np.ones(3, np.float32), SplatConfig())

    mu, scales, raw_out, quat, col_out, nrm_out, ao_out, op_out, _w_out = merge_gaussian_group(
        positions=np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 2.0]], dtype=np.float32),
        raw_scales=np.full((2, 3), 0.2, dtype=np.float32),
        rotations=np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (2, 1)),
        weights=np.array([0.0, 0.0], dtype=np.float32),
        albedo=np.array([[0.2, 0.4, 0.1], [0.4, 0.6, 0.2]], dtype=np.float32),
        canopy_normals=np.array([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float32),
        ao=np.array([0.5, 0.9], dtype=np.float32),
        opacity=np.array([0.8, 0.8], dtype=np.float32),
        canopy_center=np.array([0.0, 0.0, 1.0], dtype=np.float64),
        half_extents=np.ones(3, dtype=np.float64),
        config=SplatConfig(),
    )
    for arr in (mu, scales, raw_out, quat, col_out, nrm_out):
        assert bool(np.all(np.isfinite(arr)))
    assert abs(float(np.linalg.norm(nrm_out)) - 1.0) < 1e-5
    # Cancelling opposite normals should fall back to radial outward (+X)
    assert float(nrm_out[0]) > 0.99
    assert 0.0 <= ao_out <= 1.0
    assert 0.0 <= op_out <= 1.0
