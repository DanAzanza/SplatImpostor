"""Telemetry calculations and report formatting for SplatImpostor."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from .models import LodTelemetry, PipelineResult, SplatCloud

# Exact `.splimp` binary record stride (bytes per splat, no SH):
#   position:       3 x float32 = 12 B
#   albedo_opacity: 4 x uint8   =  4 B
#   scale:          3 x float16 =  6 B
#   parent_index:   1 x uint16  =  2 B
#   rotation:       4 x int8    =  4 B
#   normal_ao:      4 x uint8   =  4 B
#   Total = 32 B
COMPACT_BYTES_PER_SPLAT = 32

# Uncompressed float32 interchange layout (bytes per splat):
#   pos(12) + scale(12) + rot(16) + albedo(12) + normal(12) + ao(4) + opacity(4)
FLOAT32_BYTES_PER_SPLAT = 72


def compute_lod_telemetry(
    level: int,
    cloud: SplatCloud,
    lod0_triangle_count: int,
    canopy_bbox_min: NDArray[np.float32],
    canopy_bbox_max: NDArray[np.float32],
    floater_margin_ratio: float = 0.10,
    reference_bbox_min: NDArray[np.float32] | None = None,
    reference_bbox_max: NDArray[np.float32] | None = None,
) -> LodTelemetry:
    """Compute exact 32B/splat memory, reduction ratio, oriented bbox deviation, and floater %."""
    half_extents = np.empty_like(cloud.positions, dtype=np.float32)
    q = cloud.rotations.astype(np.float32)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - z * w)
    r02 = 2.0 * (x * z + y * w)
    r10 = 2.0 * (x * y + z * w)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - x * w)
    r20 = 2.0 * (x * z - y * w)
    r21 = 2.0 * (y * z + x * w)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    s2 = (np.float32(2.0) * cloud.scales.astype(np.float32)) ** 2
    half_extents[:, 0] = np.sqrt(r00 * r00 * s2[:, 0] + r01 * r01 * s2[:, 1] + r02 * r02 * s2[:, 2])
    half_extents[:, 1] = np.sqrt(r10 * r10 * s2[:, 0] + r11 * r11 * s2[:, 1] + r12 * r12 * s2[:, 2])
    half_extents[:, 2] = np.sqrt(r20 * r20 * s2[:, 0] + r21 * r21 * s2[:, 1] + r22 * r22 * s2[:, 2])
    bmin = np.min(cloud.positions - half_extents, axis=0).astype(np.float32)
    bmax = np.max(cloud.positions + half_extents, axis=0).astype(np.float32)

    ref_min = reference_bbox_min if reference_bbox_min is not None else canopy_bbox_min
    ref_max = reference_bbox_max if reference_bbox_max is not None else canopy_bbox_max
    ref_extent = np.maximum(ref_max - ref_min, np.float32(1e-4))
    lod_extent = np.maximum(bmax - bmin, np.float32(0.0))

    min_shift = float(np.max(np.abs(bmin - ref_min) / ref_extent))
    max_shift = float(np.max(np.abs(bmax - ref_max) / ref_extent))
    ext_diff = float(np.max(np.abs(lod_extent - ref_extent) / ref_extent))
    bbox_dev_pct = max(min_shift, max_shift, ext_diff) * 100.0

    orig_extent = np.maximum(canopy_bbox_max - canopy_bbox_min, np.float32(1e-4))
    margin = orig_extent * np.float32(floater_margin_ratio)
    outside = np.any(
        (cloud.positions < (canopy_bbox_min - margin))
        | (cloud.positions > (canopy_bbox_max + margin)),
        axis=1,
    )
    floater_pct = float(np.mean(outside)) * 100.0

    n = cloud.count
    reduction = float(lod0_triangle_count) / float(max(n, 1))
    return LodTelemetry(
        level=level,
        name=f"LOD{level}",
        splat_count=n,
        compact_bytes=n * COMPACT_BYTES_PER_SPLAT,
        float32_bytes=n * FLOAT32_BYTES_PER_SPLAT,
        bytes_per_splat_compact=COMPACT_BYTES_PER_SPLAT,
        bytes_per_splat_float32=FLOAT32_BYTES_PER_SPLAT,
        reduction_vs_lod0_tris=reduction,
        bbox_min=(float(bmin[0]), float(bmin[1]), float(bmin[2])),
        bbox_max=(float(bmax[0]), float(bmax[1]), float(bmax[2])),
        bbox_deviation_pct=bbox_dev_pct,
        floater_pct=floater_pct,
    )


def build_telemetry_report(result: PipelineResult) -> dict[str, Any]:
    """Serialize a PipelineResult's metrics into a JSON-friendly dictionary."""
    return {
        "lod0_triangle_count": result.lod0_triangle_count,
        "sampled_point_count": result.sampled_point_count,
        "filtered_point_count": result.filtered_point_count,
        "bbox_diagonal": round(result.bbox_diagonal, 5),
        "resolved_min_scale": round(result.resolved_min_scale, 6),
        "resolved_max_scale": round(result.resolved_max_scale, 6),
        "resolved_lod_distances": [round(d, 4) for d in result.resolved_lod_distances],
        "canopy_bbox_min": [round(v, 5) for v in result.canopy_bbox_min],
        "canopy_bbox_max": [round(v, 5) for v in result.canopy_bbox_max],
        "config": result.config_snapshot,
        "lods": [t.to_dict() for t in result.telemetry],
    }


def format_telemetry_table(result: PipelineResult) -> str:
    """Format a concise human-readable telemetry summary table."""
    lines = [
        f"LOD0 Triangles: {result.lod0_triangle_count} | "
        f"Diag: {result.bbox_diagonal:.3f}m | "
        f"Scales: [{result.resolved_min_scale:.4f}, {result.resolved_max_scale:.4f}]m | "
        f"Sampled: {result.sampled_point_count}",
        "LOD  | Splats | Compact KB | Float32 KB | Tris/Splat | BBox Dev % | Floaters %",
        "-----+--------+------------+------------+------------+------------+-----------",
    ]
    for t in result.telemetry:
        lines.append(
            f"{t.name:<4} | {t.splat_count:>6} | {t.compact_bytes / 1024.0:>10.2f} | "
            f"{t.float32_bytes / 1024.0:>10.2f} | {t.reduction_vs_lod0_tris:>10.2f} | "
            f"{t.bbox_deviation_pct:>10.2f} | {t.floater_pct:>9.2f}"
        )
    return "\n".join(lines)
