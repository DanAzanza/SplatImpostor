"""Typed domain models for FoliageSplatLOD core pipeline (pure NumPy, no bpy)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

Float32Array = NDArray[np.float32]
Int32Array = NDArray[np.int32]


@dataclass(frozen=True)
class TextureBuffer:
    """In-memory RGBA image buffer in normalized [0, 1] float32 range."""

    rgba: Float32Array
    is_linear: bool = True
    origin_bottom_left: bool = True

    def __post_init__(self) -> None:
        if self.rgba.ndim != 3 or self.rgba.shape[2] != 4:
            raise ValueError(
                f"TextureBuffer.rgba must have shape (H, W, 4), got {self.rgba.shape}"
            )
        if self.rgba.shape[0] == 0 or self.rgba.shape[1] == 0:
            raise ValueError("TextureBuffer.rgba must have non-zero width and height")


@dataclass(frozen=True)
class MaterialSampleSource:
    """Material sampling definition for foliage triangles."""

    material_index: int
    name: str
    base_color_linear: tuple[float, float, float, float] = (0.18, 0.35, 0.08, 1.0)
    texture: TextureBuffer | None = None
    alpha_texture: TextureBuffer | None = None
    alpha_from_luma: bool = False


@dataclass(frozen=True)
class MeshTriangleData:
    """Flattened triangle representation of foliage geometry in meter-scale object space."""

    v0: Float32Array
    v1: Float32Array
    v2: Float32Array
    uv0: Float32Array
    uv1: Float32Array
    uv2: Float32Array
    face_normals: Float32Array
    material_indices: Int32Array

    def __post_init__(self) -> None:
        n_tris = int(self.v0.shape[0])
        for name, arr, trailing in (
            ("v0", self.v0, 3),
            ("v1", self.v1, 3),
            ("v2", self.v2, 3),
            ("uv0", self.uv0, 2),
            ("uv1", self.uv1, 2),
            ("uv2", self.uv2, 2),
            ("face_normals", self.face_normals, 3),
        ):
            if arr.shape != (n_tris, trailing):
                raise ValueError(
                    f"MeshTriangleData.{name} expected {(n_tris, trailing)}, got {arr.shape}"
                )
        if self.material_indices.shape != (n_tris,):
            raise ValueError(
                f"MeshTriangleData.material_indices expected {(n_tris,)}, "
                f"got {self.material_indices.shape}"
            )

    @property
    def triangle_count(self) -> int:
        return int(self.v0.shape[0])

    def bbox(self) -> tuple[Float32Array, Float32Array]:
        if self.triangle_count == 0:
            raise ValueError("Cannot compute bounding box of empty MeshTriangleData")
        pts = np.concatenate([self.v0, self.v1, self.v2], axis=0)
        return (
            np.min(pts, axis=0).astype(np.float32),
            np.max(pts, axis=0).astype(np.float32),
        )


@dataclass(frozen=True)
class SampledPoints:
    """Alpha-filtered surface samples drawn from foliage triangles."""

    positions: Float32Array
    normals: Float32Array
    albedo: Float32Array
    alpha: Float32Array
    total_area: float

    @property
    def count(self) -> int:
        return int(self.positions.shape[0])


@dataclass(frozen=True)
class SplatConfig:
    """Configuration for sampling, PCA fitting, merging, shading, and LOD distances."""

    lod_counts: tuple[int, ...] = (2000, 600, 180)
    sample_multiplier: int = 16
    alpha_threshold: float = 0.5
    pca_scale_multiplier: float = 0.85
    min_scale: float = 0.015
    max_scale: float = 0.75
    max_anisotropy: float = 4.0
    min_opacity: float = 0.80
    max_opacity: float = 0.98
    merge_opacity_gamma: float = 0.70
    normal_smoothing: float = 0.85
    ao_strength: float = 0.35
    ao_min: float = 0.35
    outlier_grid_res: int = 24
    lod_distances: tuple[float, float, float] = (15.0, 35.0, 70.0)
    seed: int = 42

    def validate(self) -> None:
        if not self.lod_counts:
            raise ValueError("lod_counts must contain at least one LOD budget")
        if any(c <= 0 for c in self.lod_counts):
            raise ValueError(f"lod_counts must be strictly positive, got {self.lod_counts}")
        for idx in range(len(self.lod_counts) - 1):
            if self.lod_counts[idx] <= self.lod_counts[idx + 1]:
                raise ValueError(
                    f"lod_counts must be strictly decreasing, got {self.lod_counts}"
                )
        if self.sample_multiplier < 1:
            raise ValueError("sample_multiplier must be >= 1")
        if not (0.0 <= self.alpha_threshold <= 1.0):
            raise ValueError("alpha_threshold must lie in [0.0, 1.0]")
        if self.pca_scale_multiplier <= 0.0:
            raise ValueError("pca_scale_multiplier must be > 0.0")
        if self.min_scale <= 0.0 or self.max_scale < self.min_scale:
            raise ValueError("Require 0.0 < min_scale <= max_scale")
        if self.max_anisotropy < 1.0:
            raise ValueError("max_anisotropy must be >= 1.0")
        if not (0.0 <= self.min_opacity <= self.max_opacity <= 1.0):
            raise ValueError("Require 0.0 <= min_opacity <= max_opacity <= 1.0")
        if self.merge_opacity_gamma <= 0.0:
            raise ValueError("merge_opacity_gamma must be > 0.0")
        if not (0.0 <= self.normal_smoothing <= 1.0):
            raise ValueError("normal_smoothing must lie in [0.0, 1.0]")
        if not (0.0 <= self.ao_strength <= 1.0):
            raise ValueError("ao_strength must lie in [0.0, 1.0]")
        if not (0.0 <= self.ao_min <= 1.0):
            raise ValueError("ao_min must lie in [0.0, 1.0]")
        if self.outlier_grid_res < 4:
            raise ValueError("outlier_grid_res must be >= 4")
        d1, d2, d3 = self.lod_distances
        if not (0.0 < d1 < d2 < d3):
            raise ValueError(
                f"lod_distances must satisfy 0 < d1 < d2 < d3, got {self.lod_distances}"
            )


@dataclass(frozen=True)
class SplatCloud:
    """Single LOD level of dynamically relightable Gaussian Splats (no SH)."""

    positions: Float32Array
    scales: Float32Array
    raw_scales: Float32Array
    rotations: Float32Array
    albedo: Float32Array
    canopy_normals: Float32Array
    ao: Float32Array
    opacity: Float32Array
    weights: Float32Array

    def __post_init__(self) -> None:
        n = int(self.positions.shape[0])
        if n == 0:
            raise ValueError("SplatCloud must contain at least one splat")
        expected_2d = (
            ("positions", self.positions, 3),
            ("scales", self.scales, 3),
            ("raw_scales", self.raw_scales, 3),
            ("rotations", self.rotations, 4),
            ("albedo", self.albedo, 3),
            ("canopy_normals", self.canopy_normals, 3),
        )
        for name, arr, cols in expected_2d:
            if arr.shape != (n, cols):
                raise ValueError(f"SplatCloud.{name} expected {(n, cols)}, got {arr.shape}")
        for name, arr in (
            ("ao", self.ao),
            ("opacity", self.opacity),
            ("weights", self.weights),
        ):
            if arr.shape != (n,):
                raise ValueError(f"SplatCloud.{name} expected {(n,)}, got {arr.shape}")

    @property
    def count(self) -> int:
        return int(self.positions.shape[0])

    def bbox(self) -> tuple[Float32Array, Float32Array]:
        return (
            np.min(self.positions, axis=0).astype(np.float32),
            np.max(self.positions, axis=0).astype(np.float32),
        )


@dataclass(frozen=True)
class LodTelemetry:
    """Per-LOD memory, reduction, bounding-box fidelity, and floater metrics."""

    level: int
    name: str
    splat_count: int
    compact_bytes: int
    float32_bytes: int
    bytes_per_splat_compact: int
    bytes_per_splat_float32: int
    reduction_vs_lod0_tris: float
    bbox_min: tuple[float, float, float]
    bbox_max: tuple[float, float, float]
    bbox_deviation_pct: float
    floater_pct: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "name": self.name,
            "splat_count": self.splat_count,
            "compact_bytes": self.compact_bytes,
            "compact_kb": round(self.compact_bytes / 1024.0, 2),
            "float32_bytes": self.float32_bytes,
            "float32_kb": round(self.float32_bytes / 1024.0, 2),
            "bytes_per_splat_compact": self.bytes_per_splat_compact,
            "bytes_per_splat_float32": self.bytes_per_splat_float32,
            "reduction_vs_lod0_tris": round(self.reduction_vs_lod0_tris, 3),
            "bbox_min": [round(v, 4) for v in self.bbox_min],
            "bbox_max": [round(v, 4) for v in self.bbox_max],
            "bbox_deviation_pct": round(self.bbox_deviation_pct, 3),
            "floater_pct": round(self.floater_pct, 3),
        }


@dataclass(frozen=True)
class PipelineResult:
    """Complete output of the FoliageSplatLOD core generation pipeline."""

    lods: list[SplatCloud]
    telemetry: list[LodTelemetry]
    lod0_triangle_count: int
    canopy_bbox_min: tuple[float, float, float]
    canopy_bbox_max: tuple[float, float, float]
    sampled_point_count: int
    filtered_point_count: int
    config_snapshot: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class VisualQaMetrics:
    """Deterministic image-based metrics matching the Dual-Verification checklist."""

    iou_side_lod0_lod1: float
    iou_side_lod0_lod2: float
    iou_topdown_lod0_lod1: float
    contrast_laplacian_ratio_lod1: float
    contrast_luma_std_ratio_lod1: float
    luma_delta_pct_lod1: float
    max_rgb_drift_lod1: float
    relight_coverage_left: float
    relight_coverage_right: float
    relight_sun_left_ratio: float
    relight_sun_right_ratio: float
    max_floater_pct: float
    checks: dict[str, bool]

    def passed(self) -> bool:
        return all(self.checks.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed(),
            "iou_side_lod0_lod1": round(self.iou_side_lod0_lod1, 4),
            "iou_side_lod0_lod2": round(self.iou_side_lod0_lod2, 4),
            "iou_topdown_lod0_lod1": round(self.iou_topdown_lod0_lod1, 4),
            "contrast_laplacian_ratio_lod1": round(self.contrast_laplacian_ratio_lod1, 4),
            "contrast_luma_std_ratio_lod1": round(self.contrast_luma_std_ratio_lod1, 4),
            "luma_delta_pct_lod1": round(self.luma_delta_pct_lod1, 2),
            "max_rgb_drift_lod1": round(self.max_rgb_drift_lod1, 4),
            "relight_coverage_left": round(self.relight_coverage_left, 4),
            "relight_coverage_right": round(self.relight_coverage_right, 4),
            "relight_sun_left_ratio": round(self.relight_sun_left_ratio, 4),
            "relight_sun_right_ratio": round(self.relight_sun_right_ratio, 4),
            "max_floater_pct": round(self.max_floater_pct, 4),
            "checks": dict(self.checks),
        }
