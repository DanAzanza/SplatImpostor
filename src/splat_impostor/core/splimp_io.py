"""Deterministic binary `.splimp` container I/O (v1, Little-Endian, 16-byte aligned).

Pure Python stdlib + NumPy only (zero ``bpy`` imports).
"""

from __future__ import annotations

import json
import math
import struct
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .color import linear_to_srgb, srgb_to_linear
from .models import SplatCloud

SPLIMP_MAGIC = b"SPIM"
SPLIMP_VERSION = 1
SPLIMP_FLAGS = 0
SPLIMP_SCHEMA = "splat_impostor/1.0"
SPLIMP_NO_PARENT = 0xFFFF
SPLIMP_HEADER_STRUCT = struct.Struct("<4sHHII")  # 16 bytes
assert SPLIMP_HEADER_STRUCT.size == 16

SPLIMP_SPLAT_DTYPE = np.dtype(
    [
        ("position", "<f4", (3,)),       # Bytes  0..11: float32[3], local meters (RH_Y_UP)
        ("albedo_opacity", "u1", (4,)),  # Bytes 12..15: uint8[4], sRGB8 + linear opacity [0..255]
        ("scale", "<f2", (3,)),          # Bytes 16..21: float16[3], (sx, sy, sz) in meters
        ("parent_index", "<u2"),         # Bytes 22..23: uint16, next coarser LOD index (0xFFFF = none)
        ("rotation", "i1", (4,)),        # Bytes 24..27: int8[4], snorm8 [-127..127], XYZW
        ("normal_ao", "u1", (4,)),       # Bytes 28..31: uint8[4], (n*0.5+0.5)*255 + AO [0..255]
    ],
    align=False,
)
assert SPLIMP_SPLAT_DTYPE.itemsize == 32

_REQUIRED_MANIFEST_KEYS = frozenset(
    {
        "schema",
        "coordinate_system",
        "quaternion_order",
        "albedo_encoding",
        "splat_stride_bytes",
        "retained_mesh_asset",
        "bounds_min",
        "bounds_max",
        "canopy_center",
        "lods",
    }
)
_REQUIRED_LOD_KEYS = frozenset(
    {
        "level",
        "splat_count",
        "byte_offset",
        "byte_length",
        "min_screen_height",
        "preview_distance_m",
    }
)
_FLOAT16_MAX = float(np.finfo(np.float16).max)
_SQRT_HALF = math.sqrt(0.5)
_Q_ZUP_TO_YUP_WXYZ = np.array([_SQRT_HALF, -_SQRT_HALF, 0.0, 0.0], dtype=np.float64)
_Q_YUP_TO_ZUP_WXYZ = np.array([_SQRT_HALF, _SQRT_HALF, 0.0, 0.0], dtype=np.float64)


def zup_to_yup_vectors(vecs: NDArray[np.floating]) -> NDArray[np.float32]:
    """Convert Blender RH Z-Up vectors ``(x, y, z)`` to glTF RH Y-Up ``(x, z, -y)``."""
    arr = np.asarray(vecs, dtype=np.float32)
    out = np.empty_like(arr, dtype=np.float32)
    out[..., 0] = arr[..., 0]
    out[..., 1] = arr[..., 2]
    out[..., 2] = -arr[..., 1]
    return out


def yup_to_zup_vectors(vecs: NDArray[np.floating]) -> NDArray[np.float32]:
    """Convert glTF RH Y-Up vectors ``(x, y, z)`` back to Blender RH Z-Up ``(x, -z, y)``."""
    arr = np.asarray(vecs, dtype=np.float32)
    out = np.empty_like(arr, dtype=np.float32)
    out[..., 0] = arr[..., 0]
    out[..., 1] = -arr[..., 2]
    out[..., 2] = arr[..., 1]
    return out


def _quat_mul_wxyz(q_left: NDArray[np.float64], q_right: NDArray[np.float64]) -> NDArray[np.float64]:
    lw, lx, ly, lz = q_left[0], q_left[1], q_left[2], q_left[3]
    rw, rx, ry, rz = q_right[:, 0], q_right[:, 1], q_right[:, 2], q_right[:, 3]
    out = np.empty_like(q_right, dtype=np.float64)
    out[:, 0] = lw * rw - lx * rx - ly * ry - lz * rz
    out[:, 1] = lw * rx + lx * rw + ly * rz - lz * ry
    out[:, 2] = lw * ry - lx * rz + ly * rw + lz * rx
    out[:, 3] = lw * rz + lx * ry - ly * rx + lz * rw
    return out


def zup_wxyz_to_yup_xyzw(quats_wxyz: NDArray[np.floating]) -> NDArray[np.float32]:
    """Convert Blender Z-Up WXYZ quaternions to glTF Y-Up XYZW unit quaternions."""
    q = np.asarray(quats_wxyz, dtype=np.float64)
    q_yup = _quat_mul_wxyz(_Q_ZUP_TO_YUP_WXYZ, q)
    norms = np.linalg.norm(q_yup, axis=1, keepdims=True)
    q_yup = np.where(
        norms > 1e-12, q_yup / np.maximum(norms, 1e-12), np.array([1.0, 0.0, 0.0, 0.0])
    )
    signs = np.where(q_yup[:, 0:1] < 0.0, -1.0, 1.0)
    q_yup *= signs
    return q_yup[:, [1, 2, 3, 0]].astype(np.float32)


def yup_xyzw_to_zup_wxyz(quats_xyzw: NDArray[np.floating]) -> NDArray[np.float32]:
    """Convert glTF Y-Up XYZW quaternions back to Blender Z-Up WXYZ unit quaternions."""
    q_in = np.asarray(quats_xyzw, dtype=np.float64)[:, [3, 0, 1, 2]]
    q_zup = _quat_mul_wxyz(_Q_YUP_TO_ZUP_WXYZ, q_in)
    norms = np.linalg.norm(q_zup, axis=1, keepdims=True)
    q_zup = np.where(
        norms > 1e-12, q_zup / np.maximum(norms, 1e-12), np.array([1.0, 0.0, 0.0, 0.0])
    )
    signs = np.where(q_zup[:, 0:1] < 0.0, -1.0, 1.0)
    q_zup *= signs
    return q_zup.astype(np.float32)


def _validate_parent_indices(
    parent_idx: NDArray[np.integer],
    *,
    is_coarsest: bool,
    next_lod_count: int | None,
    label: str,
) -> NDArray[np.uint16]:
    arr = np.asarray(parent_idx, dtype=np.int64)
    if arr.ndim != 1:
        raise ValueError(f"{label}: parent_indices must be 1D, got shape {arr.shape}")
    if is_coarsest:
        if not bool(np.all(arr == SPLIMP_NO_PARENT)):
            raise ValueError(
                f"{label}: coarsest LOD parent_indices must all be 0xFFFF ({SPLIMP_NO_PARENT})"
            )
        return arr.astype("<u2")

    if next_lod_count is None or next_lod_count <= 0:
        raise ValueError(f"{label}: next_lod_count must be > 0 for non-coarsest LODs")
    if next_lod_count >= SPLIMP_NO_PARENT:
        raise ValueError(
            f"{label}: next_lod_count {next_lod_count} exceeds uint16 index limit (< 0xFFFF)"
        )
    if bool(np.any((arr < 0) | (arr >= next_lod_count))):
        raise ValueError(
            f"{label}: parent_indices out of bounds for next_lod_count={next_lod_count}"
        )
    return arr.astype("<u2")


def pack_splat_cloud_to_splimp(
    cloud: SplatCloud,
    *,
    is_coarsest: bool,
    next_lod_count: int | None = None,
    parent_indices: NDArray[np.integer] | None = None,
) -> NDArray[Any]:
    """Pack a Z-Up ``SplatCloud`` into a 32-byte/splat Y-Up ``SPLIMP_SPLAT_DTYPE`` array."""
    for name, arr in (
        ("positions", cloud.positions),
        ("scales", cloud.scales),
        ("rotations", cloud.rotations),
        ("albedo", cloud.albedo),
        ("canopy_normals", cloud.canopy_normals),
        ("ao", cloud.ao),
        ("opacity", cloud.opacity),
    ):
        if not bool(np.all(np.isfinite(arr))):
            raise ValueError(f"Non-finite value detected in SplatCloud.{name}")

    if bool(np.any(cloud.scales <= 0.0)) or bool(np.any(cloud.scales > _FLOAT16_MAX)):
        raise ValueError(
            f"SplatCloud.scales must lie in (0, {_FLOAT16_MAX}] for float16 packing"
        )

    raw_parents = (
        parent_indices
        if parent_indices is not None
        else (
            cloud.parent_indices
            if cloud.parent_indices is not None
            else (
                np.full(cloud.count, SPLIMP_NO_PARENT, dtype=np.int32)
                if is_coarsest
                else None
            )
        )
    )
    if raw_parents is None:
        raise ValueError("Non-coarsest LOD requires explicit parent_indices")
    if len(raw_parents) != cloud.count:
        raise ValueError(
            f"parent_indices length {len(raw_parents)} does not match splat count {cloud.count}"
        )
    parents_u16 = _validate_parent_indices(
        raw_parents,
        is_coarsest=is_coarsest,
        next_lod_count=next_lod_count,
        label="pack_splat_cloud_to_splimp",
    )

    n = cloud.count
    out = np.empty(n, dtype=SPLIMP_SPLAT_DTYPE)
    out["position"] = zup_to_yup_vectors(cloud.positions)

    rgb_srgb = np.rint(np.clip(linear_to_srgb(cloud.albedo), 0.0, 1.0) * 255.0).astype(np.uint8)
    op_u8 = np.rint(np.clip(cloud.opacity, 0.0, 1.0) * 255.0).astype(np.uint8)
    out["albedo_opacity"][:, :3] = rgb_srgb
    out["albedo_opacity"][:, 3] = op_u8

    out["scale"] = cloud.scales.astype("<f2")
    out["parent_index"] = parents_u16

    q_xyzw = zup_wxyz_to_yup_xyzw(cloud.rotations)
    out["rotation"] = np.clip(np.rint(q_xyzw * 127.0), -127, 127).astype(np.int8)

    n_yup = zup_to_yup_vectors(cloud.canopy_normals).astype(np.float64)
    n_len = np.linalg.norm(n_yup, axis=1, keepdims=True)
    n_yup = np.where(
        n_len > 1e-8, n_yup / np.maximum(n_len, 1e-8), np.array([0.0, 1.0, 0.0])
    )
    out["normal_ao"][:, :3] = np.rint(np.clip(n_yup * 0.5 + 0.5, 0.0, 1.0) * 255.0).astype(
        np.uint8
    )
    out["normal_ao"][:, 3] = np.rint(np.clip(cloud.ao, 0.0, 1.0) * 255.0).astype(np.uint8)
    return out


def unpack_splimp_to_splat_cloud(arr: NDArray[Any]) -> SplatCloud:
    """Unpack a ``SPLIMP_SPLAT_DTYPE`` array back into a Z-Up ``SplatCloud``."""
    if arr.dtype != SPLIMP_SPLAT_DTYPE:
        raise ValueError(f"Expected dtype {SPLIMP_SPLAT_DTYPE}, got {arr.dtype}")
    if arr.ndim != 1 or len(arr) == 0:
        raise ValueError("Expected non-empty 1D SPLIMP splat array")

    pos_yup = arr["position"].astype(np.float32)
    scales = arr["scale"].astype(np.float32)
    if not bool(np.all(np.isfinite(pos_yup))):
        raise ValueError("Non-finite position in packed SPLIMP array")
    if not bool(np.all(np.isfinite(scales))) or bool(np.any(scales <= 0.0)):
        raise ValueError("Invalid scale in packed SPLIMP array")

    albedo_srgb = arr["albedo_opacity"][:, :3].astype(np.float32) / np.float32(255.0)
    albedo = srgb_to_linear(albedo_srgb)
    opacity = arr["albedo_opacity"][:, 3].astype(np.float32) / np.float32(255.0)

    q_xyzw = arr["rotation"].astype(np.float64) / 127.0
    rotations = yup_xyzw_to_zup_wxyz(q_xyzw)

    n_yup = (arr["normal_ao"][:, :3].astype(np.float64) / 255.0) * 2.0 - 1.0
    n_zup = yup_to_zup_vectors(n_yup).astype(np.float64)
    n_len = np.linalg.norm(n_zup, axis=1, keepdims=True)
    normals = np.where(
        n_len > 1e-8, n_zup / np.maximum(n_len, 1e-8), np.array([0.0, 0.0, 1.0])
    ).astype(np.float32)

    ao = arr["normal_ao"][:, 3].astype(np.float32) / np.float32(255.0)
    parents = arr["parent_index"].astype(np.int32)
    n = len(arr)

    return SplatCloud(
        positions=yup_to_zup_vectors(pos_yup),
        scales=scales,
        raw_scales=scales.copy(),
        rotations=rotations,
        albedo=albedo,
        canopy_normals=normals,
        ao=ao,
        opacity=opacity,
        weights=np.ones(n, dtype=np.float32),
        parent_indices=parents,
    )


def build_splimp_manifest(
    retained_mesh_asset: str | None,
    lod_arrays: Sequence[NDArray[Any]],
    preview_distances_m: Sequence[float],
    min_screen_heights: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Build a schema-compliant ``splat_impostor/1.0`` JSON manifest dictionary."""
    if retained_mesh_asset is not None and (
        not isinstance(retained_mesh_asset, str) or not retained_mesh_asset.strip()
    ):
        raise ValueError("retained_mesh_asset must be a non-empty string or None")
    if not lod_arrays:
        raise ValueError("build_splimp_manifest requires at least one LOD array")
    if len(preview_distances_m) != len(lod_arrays):
        raise ValueError(
            f"preview_distances_m length {len(preview_distances_m)} "
            f"must match lod_arrays length {len(lod_arrays)}"
        )
    if min_screen_heights is not None and len(min_screen_heights) != len(lod_arrays):
        raise ValueError(
            f"min_screen_heights length {len(min_screen_heights)} "
            f"must match lod_arrays length {len(lod_arrays)}"
        )

    finest_pos = lod_arrays[0]["position"].astype(np.float32)
    bmin = np.min(finest_pos, axis=0)
    bmax = np.max(finest_pos, axis=0)
    center = 0.5 * (bmin + bmax)
    height = float(max(bmax[1] - bmin[1], 1e-3))
    tan_half_fov = math.tan(math.radians(25.0))

    lods_meta: list[dict[str, Any]] = []
    offset = 0
    for idx, arr in enumerate(lod_arrays):
        if arr.dtype != SPLIMP_SPLAT_DTYPE or arr.ndim != 1:
            raise ValueError(f"LOD{idx + 1} array must be 1D SPLIMP_SPLAT_DTYPE")
        count = int(len(arr))
        byte_len = count * SPLIMP_SPLAT_DTYPE.itemsize
        dist = float(preview_distances_m[idx])
        if min_screen_heights is not None:
            msh = float(min_screen_heights[idx])
        else:
            msh = max(0.01, min(1.0, height / max(2.0 * dist * tan_half_fov, 1e-4)))
        lods_meta.append(
            {
                "level": idx + 1,
                "splat_count": count,
                "byte_offset": offset,
                "byte_length": byte_len,
                "min_screen_height": round(msh, 4),
                "preview_distance_m": round(dist, 4),
            }
        )
        offset += byte_len

    return {
        "schema": SPLIMP_SCHEMA,
        "coordinate_system": "RH_Y_UP",
        "quaternion_order": "XYZW",
        "albedo_encoding": "sRGB8",
        "splat_stride_bytes": SPLIMP_SPLAT_DTYPE.itemsize,
        "retained_mesh_asset": retained_mesh_asset,
        "bounds_min": [round(float(v), 5) for v in bmin],
        "bounds_max": [round(float(v), 5) for v in bmax],
        "canopy_center": [round(float(v), 5) for v in center],
        "lods": lods_meta,
    }


def _validate_manifest_and_arrays(
    manifest: dict[str, Any],
    lod_arrays: Sequence[NDArray[Any]],
) -> None:
    missing = _REQUIRED_MANIFEST_KEYS - set(manifest.keys())
    if missing:
        raise ValueError(f"SPLIMP manifest missing required keys: {sorted(missing)}")
    if manifest["schema"] != SPLIMP_SCHEMA:
        raise ValueError(f"Unsupported SPLIMP schema '{manifest['schema']}'")
    if manifest["coordinate_system"] != "RH_Y_UP":
        raise ValueError(
            f"Expected coordinate_system 'RH_Y_UP', got '{manifest['coordinate_system']}'"
        )
    if manifest["quaternion_order"] != "XYZW":
        raise ValueError(
            f"Expected quaternion_order 'XYZW', got '{manifest['quaternion_order']}'"
        )
    if manifest["albedo_encoding"] != "sRGB8":
        raise ValueError(
            f"Expected albedo_encoding 'sRGB8', got '{manifest['albedo_encoding']}'"
        )
    if int(manifest["splat_stride_bytes"]) != SPLIMP_SPLAT_DTYPE.itemsize:
        raise ValueError(
            f"Expected splat_stride_bytes == 32, got {manifest['splat_stride_bytes']}"
        )
    retained = manifest["retained_mesh_asset"]
    if retained is not None and (not isinstance(retained, str) or not retained.strip()):
        raise ValueError("Manifest 'retained_mesh_asset' must be a non-empty string or null")

    lods_meta = manifest["lods"]
    if not isinstance(lods_meta, list) or not lods_meta:
        raise ValueError("Manifest 'lods' must be a non-empty list")
    if len(lod_arrays) != len(lods_meta):
        raise ValueError(
            f"lod_arrays count {len(lod_arrays)} does not match manifest lods count {len(lods_meta)}"
        )

    expected_offset = 0
    for idx, (meta, arr) in enumerate(zip(lods_meta, lod_arrays)):
        missing_lod = _REQUIRED_LOD_KEYS - set(meta.keys())
        if missing_lod:
            raise ValueError(f"LOD entry {idx} missing keys: {sorted(missing_lod)}")
        if arr.dtype != SPLIMP_SPLAT_DTYPE or arr.ndim != 1:
            raise ValueError(f"LOD{idx + 1} array must be 1D SPLIMP_SPLAT_DTYPE")
        count = int(len(arr))
        byte_len = count * SPLIMP_SPLAT_DTYPE.itemsize
        if int(meta["splat_count"]) != count:
            raise ValueError(
                f"LOD{idx + 1} splat_count mismatch: {meta['splat_count']} vs {count}"
            )
        if int(meta["byte_offset"]) != expected_offset:
            raise ValueError(
                f"LOD{idx + 1} byte_offset mismatch: {meta['byte_offset']} vs {expected_offset}"
            )
        if int(meta["byte_length"]) != byte_len:
            raise ValueError(
                f"LOD{idx + 1} byte_length mismatch: {meta['byte_length']} vs {byte_len}"
            )
        if not bool(np.all(np.isfinite(arr["position"]))):
            raise ValueError(f"LOD{idx + 1} contains non-finite position values")
        scales = arr["scale"].astype(np.float32)
        if not bool(np.all(np.isfinite(scales))) or bool(np.any(scales <= 0.0)):
            raise ValueError(f"LOD{idx + 1} contains invalid/non-finite scale values")

        is_coarsest = idx == len(lod_arrays) - 1
        next_count = None if is_coarsest else int(len(lod_arrays[idx + 1]))
        _validate_parent_indices(
            arr["parent_index"],
            is_coarsest=is_coarsest,
            next_lod_count=next_count,
            label=f"LOD{idx + 1}",
        )
        expected_offset += byte_len


def write_splimp(
    path: str | Path,
    manifest: dict[str, Any],
    lod_arrays: Sequence[NDArray[Any]],
) -> Path:
    """Validate and write a deterministic 16-byte-aligned `.splimp` binary container."""
    _validate_manifest_and_arrays(manifest, lod_arrays)

    json_bytes = json.dumps(manifest, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    pad_len = (-len(json_bytes)) % 16
    json_padded = json_bytes + (b" " * pad_len)
    payload_parts = [
        np.ascontiguousarray(arr, dtype=SPLIMP_SPLAT_DTYPE).tobytes() for arr in lod_arrays
    ]
    bin_byte_length = sum(len(part) for part in payload_parts)

    header = SPLIMP_HEADER_STRUCT.pack(
        SPLIMP_MAGIC,
        SPLIMP_VERSION,
        SPLIMP_FLAGS,
        len(json_padded),
        bin_byte_length,
    )

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fh:
        fh.write(header)
        fh.write(json_padded)
        for part in payload_parts:
            fh.write(part)
    return out_path


def read_splimp(path: str | Path) -> tuple[dict[str, Any], list[NDArray[Any]]]:
    """Read, validate, and unpack a `.splimp` binary container into ``(manifest, lod_arrays)``."""
    raw = Path(path).read_bytes()
    if len(raw) < SPLIMP_HEADER_STRUCT.size:
        raise ValueError(f"Truncated SPLIMP file: {len(raw)} bytes < 16 byte header")

    magic, version, _flags, json_len, bin_len = SPLIMP_HEADER_STRUCT.unpack_from(raw, 0)
    if magic != SPLIMP_MAGIC:
        raise ValueError(f"Invalid SPLIMP magic {magic!r}, expected {SPLIMP_MAGIC!r}")
    if version != SPLIMP_VERSION:
        raise ValueError(f"Unsupported SPLIMP version {version}, expected {SPLIMP_VERSION}")
    if json_len == 0 or json_len % 16 != 0:
        raise ValueError(f"SPLIMP json_byte_length ({json_len}) must be a positive multiple of 16")
    if bin_len % SPLIMP_SPLAT_DTYPE.itemsize != 0:
        raise ValueError(f"SPLIMP bin_byte_length ({bin_len}) must be a multiple of 32")

    expected_total = SPLIMP_HEADER_STRUCT.size + json_len + bin_len
    if len(raw) != expected_total:
        raise ValueError(
            f"SPLIMP file size mismatch: got {len(raw)} bytes, expected {expected_total}"
        )

    json_slice = raw[SPLIMP_HEADER_STRUCT.size : SPLIMP_HEADER_STRUCT.size + json_len]
    try:
        manifest = json.loads(json_slice.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid UTF-8 JSON manifest in SPLIMP: {exc}") from exc

    if not isinstance(manifest, dict):
        raise ValueError("SPLIMP manifest root must be a JSON object")

    payload = memoryview(raw)[SPLIMP_HEADER_STRUCT.size + json_len :]
    lod_arrays: list[NDArray[Any]] = []
    lods_meta = manifest.get("lods")
    if not isinstance(lods_meta, list) or not lods_meta:
        raise ValueError("SPLIMP manifest 'lods' must be a non-empty list")

    for idx, meta in enumerate(lods_meta):
        if not isinstance(meta, dict):
            raise ValueError(f"LOD entry {idx} must be a JSON object")
        offset = int(meta.get("byte_offset", -1))
        length = int(meta.get("byte_length", -1))
        if offset < 0 or length < 0 or offset + length > bin_len:
            raise ValueError(f"LOD{idx + 1} byte range [{offset}:{offset + length}] out of bounds")
        if length % SPLIMP_SPLAT_DTYPE.itemsize != 0:
            raise ValueError(f"LOD{idx + 1} byte_length {length} not divisible by 32")
        arr = np.frombuffer(payload[offset : offset + length], dtype=SPLIMP_SPLAT_DTYPE).copy()
        lod_arrays.append(arr)

    _validate_manifest_and_arrays(manifest, lod_arrays)
    return manifest, lod_arrays
