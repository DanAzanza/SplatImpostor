"""Unit tests for end-to-end core pipeline, config validation, telemetry, and QA metrics."""

from __future__ import annotations

import numpy as np
import pytest

from foliage_splat_lod.core import (
    MaterialSampleSource,
    MeshTriangleData,
    SplatCloud,
    SplatConfig,
    TextureBuffer,
    build_telemetry_report,
    compose_contact_sheet,
    compute_color_fidelity,
    compute_contrast_metrics,
    compute_mask_iou,
    compute_relighting_metrics,
    evaluate_visual_qa,
    format_telemetry_table,
    generate_splat_lods,
)


def _make_synthetic_crown(n_cards: int = 80, seed: int = 42) -> tuple[MeshTriangleData, dict[int, MaterialSampleSource]]:
    rng = np.random.default_rng(seed)
    v0s, v1s, v2s = [], [], []
    uv0s, uv1s, uv2s = [], [], []
    nrms = []
    for _ in range(n_cards):
        center = rng.normal(loc=[0.0, 0.0, 3.5], scale=[0.8, 0.8, 0.7])
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        from foliage_splat_lod.core import quaternion_wxyz_to_rotation_matrix

        rot = quaternion_wxyz_to_rotation_matrix(q)
        s = 0.35
        p0 = center + rot @ np.array([-s, 0.0, -s])
        p1 = center + rot @ np.array([s, 0.0, -s])
        p2 = center + rot @ np.array([s, 0.0, s])
        p3 = center + rot @ np.array([-s, 0.0, s])
        n = rot @ np.array([0.0, -1.0, 0.0])
        v0s.extend([p0, p0])
        v1s.extend([p1, p2])
        v2s.extend([p2, p3])
        uv0s.extend([[0.0, 0.0], [0.0, 0.0]])
        uv1s.extend([[1.0, 0.0], [1.0, 1.0]])
        uv2s.extend([[1.0, 1.0], [0.0, 1.0]])
        nrms.extend([n, n])

    mesh = MeshTriangleData(
        v0=np.asarray(v0s, dtype=np.float32),
        v1=np.asarray(v1s, dtype=np.float32),
        v2=np.asarray(v2s, dtype=np.float32),
        uv0=np.asarray(uv0s, dtype=np.float32),
        uv1=np.asarray(uv1s, dtype=np.float32),
        uv2=np.asarray(uv2s, dtype=np.float32),
        face_normals=np.asarray(nrms, dtype=np.float32),
        material_indices=np.zeros(len(v0s), dtype=np.int32),
    )
    # Circular leaf mask RGBA texture
    yy, xx = np.mgrid[0:32, 0:32]
    r = np.sqrt((xx - 15.5) ** 2 + (yy - 15.5) ** 2)
    tex = np.zeros((32, 32, 4), dtype=np.float32)
    tex[..., :3] = np.array([0.16, 0.42, 0.09], dtype=np.float32)
    tex[..., 3] = (r <= 12.5).astype(np.float32)
    materials = {0: MaterialSampleSource(0, "Leaf", texture=TextureBuffer(tex, is_linear=True))}
    return mesh, materials


def test_generate_splat_lods_pipeline_and_telemetry() -> None:
    mesh, materials = _make_synthetic_crown()
    cfg = SplatConfig(lod_counts=(150, 50, 18), sample_multiplier=12, seed=42)
    result = generate_splat_lods(mesh, materials, cfg)

    assert len(result.lods) == 3
    counts = [c.count for c in result.lods]
    assert counts == [150, 50, 18]
    assert counts[0] > counts[1] > counts[2] > 0

    for t in result.telemetry:
        assert t.floater_pct == 0.0
        assert t.bbox_deviation_pct < 25.0
        assert t.compact_bytes > 0
        assert t.compact_bytes < t.float32_bytes

    report = build_telemetry_report(result)
    assert report["lod0_triangle_count"] == mesh.triangle_count
    assert len(report["lods"]) == 3
    table = format_telemetry_table(result)
    assert "LOD1" in table and "LOD3" in table


@pytest.mark.parametrize(
    "bad_cfg",
    [
        SplatConfig(lod_counts=()),
        SplatConfig(lod_counts=(100, 100, 50)),
        SplatConfig(lod_counts=(100, 0, -5)),
        SplatConfig(alpha_threshold=1.5),
        SplatConfig(min_scale=0.5, max_scale=0.2),
        SplatConfig(max_anisotropy=0.5),
        SplatConfig(lod_distances=(30.0, 20.0, 50.0)),
        SplatConfig(min_opacity=0.8, max_opacity=0.4),
    ],
)
def test_invalid_config_fails_fast(bad_cfg: SplatConfig) -> None:
    with pytest.raises(ValueError):
        bad_cfg.validate()


def test_qa_metrics_and_contact_sheet() -> None:
    img_a = np.zeros((64, 64, 4), dtype=np.float32)
    img_a[16:48, 16:48, :3] = 0.4
    img_a[16:48, 16:48, 3] = 1.0
    # Add checkerboard texture for contrast checks
    checker = ((np.arange(32)[:, None] + np.arange(32)[None, :]) % 2).astype(np.float32)
    img_a[16:48, 16:48, 1] = 0.3 + 0.3 * checker

    assert compute_mask_iou(img_a, img_a) == pytest.approx(1.0)
    contrast = compute_contrast_metrics(img_a, img_a)
    assert contrast["laplacian_ratio"] == pytest.approx(1.0)
    assert contrast["luma_std_ratio"] == pytest.approx(1.0)
    color = compute_color_fidelity(img_a, img_a)
    assert color["luma_delta_pct"] == pytest.approx(0.0, abs=1e-4)

    sun_l = img_a.copy()
    sun_l[:, :32, :3] = 0.8
    sun_l[:, 32:, :3] = 0.2
    sun_r = img_a.copy()
    sun_r[:, :32, :3] = 0.2
    sun_r[:, 32:, :3] = 0.8
    rel = compute_relighting_metrics(sun_l, sun_r)
    assert rel["sun_left_ratio"] == pytest.approx(4.0, abs=1e-3)
    assert rel["sun_right_ratio"] == pytest.approx(4.0, abs=1e-3)

    sheet = compose_contact_sheet([("LOD0", img_a), ("LOD1", img_a)], cols=2)
    assert sheet.shape[2] == 4
    assert sheet.shape[0] > 64 and sheet.shape[1] > 128


def test_types_and_qa_metrics_negative_and_boundary_cases() -> None:
    # TextureBuffer validation
    with pytest.raises(ValueError, match="shape"):
        TextureBuffer(np.zeros((8, 8, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="non-zero"):
        TextureBuffer(np.zeros((0, 4, 4), dtype=np.float32))

    # MeshTriangleData validation & empty bbox
    z3 = np.zeros((0, 3), dtype=np.float32)
    z2 = np.zeros((0, 2), dtype=np.float32)
    empty_mesh = MeshTriangleData(z3, z3, z3, z2, z2, z2, z3, np.zeros(0, dtype=np.int32))
    with pytest.raises(ValueError, match="empty"):
        empty_mesh.bbox()
    with pytest.raises(ValueError, match="expected"):
        MeshTriangleData(
            np.zeros((2, 3), np.float32),
            np.zeros((1, 3), np.float32),
            np.zeros((2, 3), np.float32),
            np.zeros((2, 2), np.float32),
            np.zeros((2, 2), np.float32),
            np.zeros((2, 2), np.float32),
            np.zeros((2, 3), np.float32),
            np.zeros(2, np.int32),
        )

    # SplatCloud validation
    with pytest.raises(ValueError, match="at least one"):
        SplatCloud(z3, z3, z3, np.zeros((0, 4), np.float32), z3, z3, np.zeros(0, np.float32), np.zeros(0, np.float32), np.zeros(0, np.float32))
    with pytest.raises(ValueError, match="expected"):
        SplatCloud(
            np.zeros((2, 3), np.float32),
            np.ones((2, 3), np.float32),
            np.ones((2, 3), np.float32),
            np.zeros((1, 4), np.float32),
            np.zeros((2, 3), np.float32),
            np.zeros((2, 3), np.float32),
            np.zeros(2, np.float32),
            np.zeros(2, np.float32),
            np.zeros(2, np.float32),
        )

    # qa_metrics negative & empty cases
    a32 = np.zeros((32, 32, 4), dtype=np.float32)
    a64 = np.zeros((64, 64, 4), dtype=np.float32)
    with pytest.raises(ValueError, match="mismatch"):
        compute_mask_iou(a32, a64)
    with pytest.raises(ValueError, match="mismatch"):
        compute_contrast_metrics(a32, a64)
    assert compute_mask_iou(a32, a32) == 0.0
    assert compute_color_fidelity(a32, a32)["luma_delta_pct"] == 100.0
    with pytest.raises(ValueError, match="at least one"):
        compose_contact_sheet([])
    with pytest.raises(ValueError, match="does not match"):
        compose_contact_sheet([("A", a32), ("B", a64)], cols=2)
    qa_fail = evaluate_visual_qa(a32, a32, a32, a32, a32, a32, a32, max_floater_pct=1.0)
    assert not qa_fail.passed()
