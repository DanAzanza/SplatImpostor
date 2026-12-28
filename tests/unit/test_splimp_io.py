"""Unit tests for `.splimp` binary container encoding, alignment, and roundtrip."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

from splat_impostor.core import (
    SPLIMP_FLAGS,
    SPLIMP_HEADER_STRUCT,
    SPLIMP_MAGIC,
    SPLIMP_NO_PARENT,
    SPLIMP_SCHEMA,
    SPLIMP_SPLAT_DTYPE,
    SPLIMP_VERSION,
    AssetPreset,
    MaterialSampleSource,
    MeshTriangleData,
    SplatCloud,
    SplatConfig,
    TextureBuffer,
    build_splimp_manifest,
    generate_splat_lods,
    pack_splat_cloud_to_splimp,
    quaternion_wxyz_to_rotation_matrix,
    read_splimp,
    unpack_splimp_to_splat_cloud,
    write_splimp,
    yup_to_zup_vectors,
    zup_to_yup_vectors,
    zup_wxyz_to_yup_xyzw,
)


def _make_sample_crown() -> tuple[MeshTriangleData, dict[int, MaterialSampleSource]]:
    rng = np.random.default_rng(123)
    v0s, v1s, v2s, uv0s, uv1s, uv2s, nrms = [], [], [], [], [], [], []
    for _ in range(60):
        c = rng.normal(loc=[0.0, 0.2, 3.5], scale=[0.7, 0.7, 0.6])
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        rot = quaternion_wxyz_to_rotation_matrix(q)
        s = 0.35
        p0 = c + rot @ np.array([-s, 0.0, -s])
        p1 = c + rot @ np.array([s, 0.0, -s])
        p2 = c + rot @ np.array([s, 0.0, s])
        p3 = c + rot @ np.array([-s, 0.0, s])
        n = rot @ np.array([0.0, -1.0, 0.0])
        v0s.extend([p0, p0])
        v1s.extend([p1, p2])
        v2s.extend([p2, p3])
        uv0s.extend([[0.0, 0.0], [0.0, 0.0]])
        uv1s.extend([[1.0, 0.0], [1.0, 1.0]])
        uv2s.extend([[1.0, 1.0], [0.0, 1.0]])
        nrms.extend([n, n])
    mesh = MeshTriangleData(
        np.asarray(v0s, np.float32),
        np.asarray(v1s, np.float32),
        np.asarray(v2s, np.float32),
        np.asarray(uv0s, np.float32),
        np.asarray(uv1s, np.float32),
        np.asarray(uv2s, np.float32),
        np.asarray(nrms, np.float32),
        np.zeros(len(v0s), np.int32),
    )
    tex = np.full((16, 16, 4), [0.16, 0.42, 0.09, 1.0], dtype=np.float32)
    return mesh, {0: MaterialSampleSource(0, "Leaf", texture=TextureBuffer(tex, is_linear=True))}


def test_splimp_dtype_exact_layout() -> None:
    assert SPLIMP_SPLAT_DTYPE.itemsize == 32
    assert SPLIMP_SPLAT_DTYPE.fields is not None
    offsets = {name: info[1] for name, info in SPLIMP_SPLAT_DTYPE.fields.items()}
    assert offsets == {
        "position": 0,
        "albedo_opacity": 12,
        "scale": 16,
        "parent_index": 22,
        "rotation": 24,
        "normal_ao": 28,
    }


def test_zup_to_yup_preserves_covariance() -> None:
    m_yup = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float64)
    p = np.array([[1.0, 2.0, 3.0]], dtype=np.float32)
    p_yup = zup_to_yup_vectors(p)
    assert np.allclose(p_yup, np.array([[1.0, 3.0, -2.0]], dtype=np.float32), atol=1e-6)
    assert np.allclose(yup_to_zup_vectors(p_yup), p, atol=1e-6)

    q_zup = np.array([[0.6, -0.3, 0.5, 0.5477226]], dtype=np.float64)
    q_zup /= np.linalg.norm(q_zup, axis=1, keepdims=True)
    r_zup = quaternion_wxyz_to_rotation_matrix(q_zup[0])
    sigmas = np.array([0.45, 0.22, 0.09], dtype=np.float64)
    cov_expected = m_yup @ ((r_zup * (sigmas**2)[None, :]) @ r_zup.T) @ m_yup.T

    q_yup_xyzw = zup_wxyz_to_yup_xyzw(q_zup)
    r_yup = quaternion_wxyz_to_rotation_matrix(q_yup_xyzw[0, [3, 0, 1, 2]])
    cov_actual = (r_yup * (sigmas**2)[None, :]) @ r_yup.T
    assert np.allclose(cov_actual, cov_expected, atol=1e-5)


@pytest.mark.parametrize("retained_asset", ["tree_01.glb", None])
def test_splimp_roundtrip_with_and_without_retained_mesh(
    tmp_path: Path, retained_asset: str | None
) -> None:
    mesh, materials = _make_sample_crown()
    cfg = SplatConfig.for_preset(
        AssetPreset.FOLIAGE_HYBRID, lod_counts=(90, 30, 10), sample_multiplier=8, seed=42
    )
    result = generate_splat_lods(mesh, materials, cfg)
    lod_arrays = [
        pack_splat_cloud_to_splimp(
            cloud,
            is_coarsest=(idx == len(result.lods) - 1),
            next_lod_count=None if idx == len(result.lods) - 1 else result.lods[idx + 1].count,
        )
        for idx, cloud in enumerate(result.lods)
    ]
    manifest = build_splimp_manifest(
        retained_mesh_asset=retained_asset,
        lod_arrays=lod_arrays,
        preview_distances_m=[15.0, 35.0, 70.0],
    )
    out_file = tmp_path / "asset.splimp"
    write_splimp(out_file, manifest, lod_arrays)

    raw = out_file.read_bytes()
    magic, version, flags, json_len, bin_len = SPLIMP_HEADER_STRUCT.unpack_from(raw, 0)
    assert magic == SPLIMP_MAGIC == b"SPIM"
    assert version == SPLIMP_VERSION == 1
    assert flags == SPLIMP_FLAGS == 0
    assert json_len > 0 and json_len % 16 == 0
    assert bin_len == (90 + 30 + 10) * 32
    assert len(raw) == 16 + json_len + bin_len

    json_block = raw[16 : 16 + json_len]
    parsed = json.loads(json_block.decode("utf-8"))
    assert parsed["schema"] == SPLIMP_SCHEMA
    assert parsed["retained_mesh_asset"] == retained_asset
    stripped = json_block.rstrip(b" ")
    assert all(b == 0x20 for b in json_block[len(stripped) :])

    read_manifest, read_arrays = read_splimp(out_file)
    assert read_manifest == manifest
    assert [len(a) for a in read_arrays] == [90, 30, 10]
    assert bool(np.all(read_arrays[0]["parent_index"] < 30))
    assert bool(np.all(read_arrays[1]["parent_index"] < 10))
    assert bool(np.all(read_arrays[2]["parent_index"] == SPLIMP_NO_PARENT))

    for orig, packed in zip(result.lods, read_arrays):
        unpacked = unpack_splimp_to_splat_cloud(packed)
        assert np.allclose(unpacked.positions, orig.positions, atol=1e-6)
        assert np.allclose(unpacked.scales, orig.scales, atol=1e-3)
        assert np.allclose(unpacked.albedo, orig.albedo, atol=0.015)
        assert float(np.min(np.abs(np.sum(unpacked.rotations * orig.rotations, axis=1)))) > 0.999
        assert float(np.min(np.sum(unpacked.canopy_normals * orig.canopy_normals, axis=1))) > 0.999


def test_splimp_negative_validation_and_corrupt_files(tmp_path: Path) -> None:
    one = np.array([[0.1, 0.2, 0.3]], dtype=np.float32)
    base = SplatCloud(
        positions=np.array([[0.0, 0.0, 1.0]], dtype=np.float32),
        scales=one, raw_scales=one,
        rotations=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        albedo=np.array([[0.2, 0.5, 0.1]], dtype=np.float32),
        canopy_normals=np.array([[0.0, 0.0, 1.0]], dtype=np.float32),
        ao=np.array([0.8], dtype=np.float32),
        opacity=np.array([0.9], dtype=np.float32),
        weights=np.array([1.0], dtype=np.float32),
        parent_indices=np.array([SPLIMP_NO_PARENT], dtype=np.int32),
    )
    nan_cloud = SplatCloud(**{**base.__dict__, "positions": np.array([[np.nan, 0.0, 1.0]], np.float32)})
    with pytest.raises(ValueError, match="Non-finite"):
        pack_splat_cloud_to_splimp(nan_cloud, is_coarsest=True)
    with pytest.raises(ValueError, match="0xFFFF"):
        pack_splat_cloud_to_splimp(
            SplatCloud(**{**base.__dict__, "parent_indices": np.array([0], np.int32)}),
            is_coarsest=True,
        )

    valid_arr = pack_splat_cloud_to_splimp(base, is_coarsest=True)
    with pytest.raises(ValueError, match="retained_mesh_asset"):
        build_splimp_manifest("", [valid_arr], [10.0])

    manifest = build_splimp_manifest(None, [valid_arr], [20.0])
    good = tmp_path / "good.splimp"
    write_splimp(good, manifest, [valid_arr])
    raw = bytearray(good.read_bytes())

    for tag, patch, match in (
        ("magic", (slice(0, 4), b"NOPE"), "magic"),
        ("version", (slice(4, 6), struct.pack("<H", 9)), "version"),
        ("align", (slice(8, 12), struct.pack("<I", 17)), "multiple of 16"),
    ):
        p = tmp_path / f"bad_{tag}.splimp"
        buf = bytearray(raw)
        buf[patch[0]] = patch[1]
        p.write_bytes(buf)
        with pytest.raises(ValueError, match=match):
            read_splimp(p)

    trunc = tmp_path / "trunc.splimp"
    trunc.write_bytes(raw[:-3])
    with pytest.raises(ValueError, match="size mismatch"):
        read_splimp(trunc)

    # Non-coarsest parent_index validation
    non_coarse = SplatCloud(**{**base.__dict__, "parent_indices": np.array([2], np.int32)})
    with pytest.raises(ValueError, match="next_lod_count"):
        pack_splat_cloud_to_splimp(non_coarse, is_coarsest=False, next_lod_count=None)
    with pytest.raises(ValueError, match="out of bounds"):
        pack_splat_cloud_to_splimp(non_coarse, is_coarsest=False, next_lod_count=2)

    # Invalid scale bounds
    for bad_s in (0.0, -0.1, 70000.0):
        bad_cloud = SplatCloud(
            **{**base.__dict__, "scales": np.array([[bad_s, 0.1, 0.1]], np.float32)}
        )
        with pytest.raises(ValueError, match="scale"):
            pack_splat_cloud_to_splimp(bad_cloud, is_coarsest=True)

    # Corrupt JSON payload
    bad_json_len = struct.unpack_from("<I", raw, 8)[0]
    bad_json_buf = bytearray(raw)
    bad_json_buf[16 : 16 + bad_json_len] = (b"{broken" + b" " * bad_json_len)[:bad_json_len]
    bad_json_path = tmp_path / "bad_json.splimp"
    bad_json_path.write_bytes(bad_json_buf)
    with pytest.raises(ValueError, match="JSON|Expecting"):
        read_splimp(bad_json_path)

    # Out-of-bounds byte_offset in manifest
    orig_json_len = struct.unpack_from("<I", raw, 8)[0]
    parsed_m = json.loads(raw[16 : 16 + orig_json_len].decode("utf-8"))
    parsed_m["lods"][0]["byte_offset"] = 9999
    padded = json.dumps(parsed_m, separators=(",", ":")).encode("utf-8")
    pad_len = (-len(padded)) % 16
    padded += b" " * pad_len
    bin_part = bytes(raw[16 + orig_json_len :])
    hdr = SPLIMP_HEADER_STRUCT.pack(SPLIMP_MAGIC, SPLIMP_VERSION, SPLIMP_FLAGS, len(padded), len(bin_part))
    bad_off_path = tmp_path / "bad_offset.splimp"
    bad_off_path.write_bytes(hdr + padded + bin_part)
    with pytest.raises(ValueError, match="offset|bounds|slice"):
        read_splimp(bad_off_path)
