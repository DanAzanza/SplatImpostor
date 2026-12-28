"""Unit tests for SOLID_ASSET SURFACE normals, AO=NONE, scale invariance, and fallbacks."""

from __future__ import annotations

import numpy as np
import pytest

from splat_impostor.core import (
    NEUTRAL_FALLBACK_ALBEDO,
    AssetPreset,
    MaterialSampleSource,
    MeshTriangleData,
    SplatConfig,
    generate_splat_lods,
)


def _make_unit_cube(scale: float = 1.0) -> MeshTriangleData:
    s = 0.5 * scale
    faces = [
        # (v0, v1, v2, v3, outward_normal)
        ((-s, -s, s), (s, -s, s), (s, s, s), (-s, s, s), (0.0, 0.0, 1.0)),      # +Z
        ((-s, s, -s), (s, s, -s), (s, -s, -s), (-s, -s, -s), (0.0, 0.0, -1.0)),  # -Z
        ((s, -s, -s), (s, s, -s), (s, s, s), (s, -s, s), (1.0, 0.0, 0.0)),       # +X
        ((-s, s, -s), (-s, -s, -s), (-s, -s, s), (-s, s, s), (-1.0, 0.0, 0.0)),  # -X
        ((-s, s, -s), (-s, s, s), (s, s, s), (s, s, -s), (0.0, 1.0, 0.0)),       # +Y
        ((-s, -s, s), (-s, -s, -s), (s, -s, -s), (s, -s, s), (0.0, -1.0, 0.0)),  # -Y
    ]
    v0s, v1s, v2s, nrms = [], [], [], []
    for p0, p1, p2, p3, n in faces:
        v0s.extend([p0, p0])
        v1s.extend([p1, p2])
        v2s.extend([p2, p3])
        nrms.extend([n, n])
    nt = len(v0s)
    uv = np.zeros((nt, 2), dtype=np.float32)
    n_arr = np.asarray(nrms, dtype=np.float32)
    return MeshTriangleData(
        v0=np.asarray(v0s, dtype=np.float32),
        v1=np.asarray(v1s, dtype=np.float32),
        v2=np.asarray(v2s, dtype=np.float32),
        uv0=uv,
        uv1=uv,
        uv2=uv,
        face_normals=n_arr,
        material_indices=np.zeros(nt, dtype=np.int32),
        n0=n_arr.copy(),
        n1=n_arr.copy(),
        n2=n_arr.copy(),
    )


def test_solid_asset_surface_normals_preserved_without_hemisphere_flip() -> None:
    cube = _make_unit_cube(scale=1.0)
    cfg = SplatConfig.for_preset(
        AssetPreset.SOLID_ASSET, lod_counts=(120, 48, 12), sample_multiplier=16, seed=42
    )
    result = generate_splat_lods(cube, {}, cfg)
    lod1 = result.lods[0]

    # AO must stay strictly 1.0 in AoMode.NONE
    assert np.allclose(lod1.ao, 1.0, atol=1e-6)
    # Neutral gray fallback when no material and no vertex colors exist
    assert np.allclose(lod1.albedo, NEUTRAL_FALLBACK_ALBEDO[:3], atol=1e-5)

    # Every splat must match its cube face normal (dot > 0.98) with zero hemisphere flip
    expected_normals = np.array(
        [
            [0.0, 0.0, 1.0], [0.0, 0.0, -1.0],
            [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0], [0.0, -1.0, 0.0],
        ],
        dtype=np.float32,
    )
    # Determine face axis from splat position (closest face at +-0.5)
    for i in range(lod1.count):
        pos = lod1.positions[i]
        axis = int(np.argmax(np.abs(pos)))
        target = np.zeros(3, dtype=np.float32)
        target[axis] = 1.0 if pos[axis] >= 0.0 else -1.0
        dot = float(np.dot(lod1.canopy_normals[i], target))
        assert dot > 0.98, f"Splat {i} at {pos} had normal {lod1.canopy_normals[i]}, dot={dot}"
    # Confirm all 6 face normal directions are represented
    for fn in expected_normals:
        assert bool(np.any(np.sum(lod1.canopy_normals * fn[None, :], axis=1) > 0.98))


def test_scale_invariance_20cm_prop_vs_40m_building() -> None:
    cfg = SplatConfig.for_preset(
        AssetPreset.SOLID_ASSET, lod_counts=(600, 180, 48), sample_multiplier=12, seed=7
    )
    res_small = generate_splat_lods(_make_unit_cube(scale=0.2), {}, cfg)
    res_large = generate_splat_lods(_make_unit_cube(scale=40.0), {}, cfg)

    ratio = 40.0 / 0.2
    assert res_large.resolved_min_scale / res_small.resolved_min_scale == pytest.approx(
        ratio, rel=1e-4
    )
    assert res_large.resolved_max_scale / res_small.resolved_max_scale == pytest.approx(
        ratio, rel=1e-4
    )
    assert res_large.resolved_lod_distances[0] / res_small.resolved_lod_distances[0] == pytest.approx(
        ratio, rel=1e-3
    )

    for t_s, t_l in zip(res_small.telemetry, res_large.telemetry):
        assert t_s.floater_pct == 0.0 and t_l.floater_pct == 0.0
        assert t_s.bbox_deviation_pct == pytest.approx(t_l.bbox_deviation_pct, abs=0.2)
        # Coarser tangent surfels (48 splats = 8/face) legitimately overhang sharp cube edges at 2-sigma
        if t_s.level == 1:
            assert t_s.bbox_deviation_pct < 15.0, (
                f"0.2m {t_s.name} bbox deviation {t_s.bbox_deviation_pct:.2f}% >= 15%"
            )


def test_vertex_color_used_when_no_material_exists() -> None:
    cube = _make_unit_cube(scale=1.0)
    red = np.tile(np.array([0.85, 0.15, 0.05], dtype=np.float32), (cube.triangle_count, 1))
    vcol_cube = MeshTriangleData(
        v0=cube.v0, v1=cube.v1, v2=cube.v2,
        uv0=cube.uv0, uv1=cube.uv1, uv2=cube.uv2,
        face_normals=cube.face_normals,
        material_indices=cube.material_indices,
        n0=cube.n0, n1=cube.n1, n2=cube.n2,
        c0=red, c1=red, c2=red,
    )
    res = generate_splat_lods(
        vcol_cube, {}, SplatConfig.for_preset(AssetPreset.SOLID_ASSET, lod_counts=(60, 24, 8))
    )
    assert np.allclose(res.lods[0].albedo, [0.85, 0.15, 0.05], atol=1e-4)


def test_pbr_metallic_specular_caps_and_preset_opacity() -> None:
    cube = _make_unit_cube(scale=1.0)
    # 8 triangles on material 0 (metallic=1.0, spec=0.45), 4 on material 1 (metallic=0.0, spec=0.35)
    mat_idx = np.array([0] * 8 + [1] * 4, dtype=np.int32)
    m_cube = MeshTriangleData(
        v0=cube.v0, v1=cube.v1, v2=cube.v2,
        uv0=cube.uv0, uv1=cube.uv1, uv2=cube.uv2,
        face_normals=cube.face_normals,
        material_indices=mat_idx,
        n0=cube.n0, n1=cube.n1, n2=cube.n2,
    )
    mats = {
        0: MaterialSampleSource(
            material_index=0, name="Metal", roughness=0.25, specular_ior_level=0.45, metallic=1.0
        ),
        1: MaterialSampleSource(
            material_index=1, name="Paint", roughness=0.70, specular_ior_level=0.35, metallic=0.0
        ),
    }

    res_solid = generate_splat_lods(
        m_cube, mats, SplatConfig.for_preset(AssetPreset.SOLID_ASSET, lod_counts=(60, 24, 8))
    )
    assert res_solid.material_metallic == pytest.approx(8.0 / 12.0, abs=1e-4)
    assert res_solid.material_specular_ior_level == pytest.approx((8 * 0.45 + 4 * 0.35) / 12.0, abs=1e-4)
    assert res_solid.material_roughness == pytest.approx((8 * 0.25 + 4 * 0.70) / 12.0, abs=1e-4)
    assert bool(np.all((res_solid.lods[0].opacity >= 0.98) & (res_solid.lods[0].opacity <= 1.0)))

    res_foliage = generate_splat_lods(
        m_cube, mats, SplatConfig.for_preset(AssetPreset.FOLIAGE_HYBRID, lod_counts=(60, 24, 8))
    )
    assert res_foliage.material_specular_ior_level <= 0.22 + 1e-6
    assert bool(np.all((res_foliage.lods[0].opacity >= 0.90) & (res_foliage.lods[0].opacity <= 1.0)))
