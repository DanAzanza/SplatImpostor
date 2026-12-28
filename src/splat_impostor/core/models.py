"""Typed domain models and preset enums for SplatImpostor core (pure NumPy, no bpy)."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np
from numpy.typing import NDArray

Float32Array = NDArray[np.float32]
Int32Array = NDArray[np.int32]

NEUTRAL_FALLBACK_ALBEDO: tuple[float, float, float, float] = (0.5, 0.5, 0.5, 1.0)


class AssetPreset(str, Enum):
    """High-level conversion preset governing sampling, normals, AO, and mesh retention."""

    SOLID_ASSET = "SOLID_ASSET"
    FOLIAGE_HYBRID = "FOLIAGE_HYBRID"


class NormalMode(str, Enum):
    """Normal assignment policy for generated and merged splats."""

    SURFACE = "SURFACE"
    CANOPY_RADIAL = "CANOPY_RADIAL"


class AoMode(str, Enum):
    """Ambient occlusion baking policy."""

    NONE = "NONE"
    RADIAL_SHELL = "RADIAL_SHELL"


class AlphaMode(str, Enum):
    """Surface alpha handling during triangle sampling."""

    IGNORE = "IGNORE"
    ALPHA_CLIP = "ALPHA_CLIP"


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
    """Material sampling definition for triangles (neutral gray fallback by default)."""

    material_index: int
    name: str
    base_color_linear: tuple[float, float, float, float] = NEUTRAL_FALLBACK_ALBEDO
    texture: TextureBuffer | None = None
    alpha_texture: TextureBuffer | None = None
    alpha_from_luma: bool = False
    alpha_channel: str = ""
    roughness: float = 0.85
    specular_ior_level: float = 0.50
    metallic: float = 0.0


@dataclass(frozen=True)
class MeshTriangleData:
    """Flattened triangle geometry in meter-scale object space with optional corner normals/colors."""

    v0: Float32Array
    v1: Float32Array
    v2: Float32Array
    uv0: Float32Array
    uv1: Float32Array
    uv2: Float32Array
    face_normals: Float32Array
    material_indices: Int32Array
    n0: Float32Array | None = None
    n1: Float32Array | None = None
    n2: Float32Array | None = None
    c0: Float32Array | None = None
    c1: Float32Array | None = None
    c2: Float32Array | None = None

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
        for name, opt_arr in (
            ("n0", self.n0),
            ("n1", self.n1),
            ("n2", self.n2),
            ("c0", self.c0),
            ("c1", self.c1),
            ("c2", self.c2),
        ):
            if opt_arr is not None and opt_arr.shape != (n_tris, 3):
                raise ValueError(
                    f"MeshTriangleData.{name} expected {(n_tris, 3)}, got {opt_arr.shape}"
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

    def bbox_diagonal(self) -> float:
        bmin, bmax = self.bbox()
        return float(np.linalg.norm((bmax - bmin).astype(np.float64)))


@dataclass(frozen=True)
class SampledPoints:
    """Surface samples drawn from evaluated triangles."""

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
    """Scale-invariant configuration for SplatImpostor sampling, fitting, merging, and LODs."""

    asset_preset: AssetPreset = AssetPreset.SOLID_ASSET
    normal_mode: NormalMode = NormalMode.SURFACE
    ao_mode: AoMode = AoMode.NONE
    alpha_mode: AlphaMode = AlphaMode.IGNORE
    lod_counts: tuple[int, ...] = (2000, 600, 180)
    sample_multiplier: int = 16
    alpha_threshold: float = 0.5
    pca_scale_multiplier: float = 1.15
    min_scale_ratio: float = 0.002
    max_scale_ratio: float = 0.12
    min_scale_override: float | None = None
    max_scale_override: float | None = None
    max_anisotropy: float = 10.0
    min_opacity: float = 0.98
    max_opacity: float = 1.0
    merge_opacity_gamma: float = 0.70
    normal_smoothing: float = 0.0
    ao_strength: float = 0.0
    ao_min: float = 0.35
    outlier_grid_res: int = 24
    lloyd_iterations: int = 6
    color_weight: float = 10.0
    normal_weight: float = 2.5
    feature_split_weight: float = 5.0
    area_calibration: bool = True
    lod_distance_ratios: tuple[float, float, float] = (2.5, 6.0, 12.0)
    lod_distances_override: tuple[float, float, float] | None = None
    seed: int = 42

    @classmethod
    def for_preset(cls, preset: AssetPreset, **overrides: Any) -> SplatConfig:
        """Build a config initialized to the canonical defaults for ``preset``."""
        if preset == AssetPreset.FOLIAGE_HYBRID:
            defaults: dict[str, Any] = {
                "asset_preset": AssetPreset.FOLIAGE_HYBRID,
                "normal_mode": NormalMode.CANOPY_RADIAL,
                "ao_mode": AoMode.RADIAL_SHELL,
                "alpha_mode": AlphaMode.ALPHA_CLIP,
                "pca_scale_multiplier": 0.95,
                "max_anisotropy": 6.0,
                "normal_smoothing": 0.50,
                "ao_strength": 0.55,
                "min_opacity": 0.90,
                "max_opacity": 1.0,
                "lloyd_iterations": 6,
                "color_weight": 4.5,
                "normal_weight": 0.0,
                "feature_split_weight": 3.0,
                "area_calibration": False,
            }
        else:
            defaults = {
                "asset_preset": AssetPreset.SOLID_ASSET,
                "normal_mode": NormalMode.SURFACE,
                "ao_mode": AoMode.NONE,
                "alpha_mode": AlphaMode.IGNORE,
                "pca_scale_multiplier": 1.15,
                "max_anisotropy": 10.0,
                "normal_smoothing": 0.0,
                "ao_strength": 0.0,
                "min_opacity": 0.98,
                "max_opacity": 1.0,
                "lloyd_iterations": 6,
                "color_weight": 10.0,
                "normal_weight": 2.5,
                "feature_split_weight": 5.0,
                "area_calibration": True,
            }
        defaults.update(overrides)
        return cls(**defaults)

    def resolve_scale_bounds(self, bbox_diagonal: float) -> tuple[float, float]:
        """Resolve effective ``(min_scale, max_scale)`` relative to ``bbox_diagonal``."""
        diag = max(float(bbox_diagonal), 1e-4)
        min_s = (
            float(self.min_scale_override)
            if self.min_scale_override is not None
            else max(1e-4, diag * self.min_scale_ratio)
        )
        max_s = (
            float(self.max_scale_override)
            if self.max_scale_override is not None
            else max(min_s * 2.0, diag * self.max_scale_ratio)
        )
        if max_s < min_s:
            raise ValueError(f"Resolved max_scale ({max_s}) < min_scale ({min_s})")
        return min_s, max_s

    def resolve_lod_distances(self, bbox_diagonal: float) -> tuple[float, float, float]:
        """Resolve camera switch distances ``(d1, d2, d3)`` in meters."""
        if self.lod_distances_override is not None:
            return self.lod_distances_override
        diag = max(float(bbox_diagonal), 1e-4)
        r1, r2, r3 = self.lod_distance_ratios
        d1 = max(0.2, diag * r1)
        d2 = max(d1 * 1.1, diag * r2)
        d3 = max(d2 * 1.1, diag * r3)
        return (d1, d2, d3)

    def validate(self) -> None:
        if not isinstance(self.asset_preset, AssetPreset):
            raise ValueError(f"Invalid asset_preset: {self.asset_preset}")
        if not isinstance(self.normal_mode, NormalMode):
            raise ValueError(f"Invalid normal_mode: {self.normal_mode}")
        if not isinstance(self.ao_mode, AoMode):
            raise ValueError(f"Invalid ao_mode: {self.ao_mode}")
        if not isinstance(self.alpha_mode, AlphaMode):
            raise ValueError(f"Invalid alpha_mode: {self.alpha_mode}")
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
        if self.min_scale_ratio <= 0.0 or self.max_scale_ratio < self.min_scale_ratio:
            raise ValueError("Require 0.0 < min_scale_ratio <= max_scale_ratio")
        if self.min_scale_override is not None and self.min_scale_override <= 0.0:
            raise ValueError("min_scale_override must be > 0.0")
        if self.max_scale_override is not None and self.max_scale_override <= 0.0:
            raise ValueError("max_scale_override must be > 0.0")
        if (
            self.min_scale_override is not None
            and self.max_scale_override is not None
            and self.max_scale_override < self.min_scale_override
        ):
            raise ValueError("Require min_scale_override <= max_scale_override")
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
        if self.lloyd_iterations < 0:
            raise ValueError("lloyd_iterations must be >= 0")
        if self.color_weight < 0.0 or self.normal_weight < 0.0 or self.feature_split_weight < 0.0:
            raise ValueError("color_weight, normal_weight, and feature_split_weight must be >= 0")
        r1, r2, r3 = self.lod_distance_ratios
        if not (0.0 < r1 < r2 < r3):
            raise ValueError(
                f"lod_distance_ratios must satisfy 0 < r1 < r2 < r3, got {self.lod_distance_ratios}"
            )
        if self.lod_distances_override is not None:
            d1, d2, d3 = self.lod_distances_override
            if not (0.0 < d1 < d2 < d3):
                raise ValueError(
                    "lod_distances_override must satisfy 0 < d1 < d2 < d3, "
                    f"got {self.lod_distances_override}"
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
    parent_indices: Int32Array | None = None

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
        if self.parent_indices is not None and self.parent_indices.shape != (n,):
            raise ValueError(
                f"SplatCloud.parent_indices expected {(n,)}, got {self.parent_indices.shape}"
            )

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
    """Complete output of the SplatImpostor core generation pipeline."""

    lods: list[SplatCloud]
    telemetry: list[LodTelemetry]
    lod0_triangle_count: int
    canopy_bbox_min: tuple[float, float, float]
    canopy_bbox_max: tuple[float, float, float]
    bbox_diagonal: float
    resolved_min_scale: float
    resolved_max_scale: float
    resolved_lod_distances: tuple[float, float, float]
    sampled_point_count: int
    filtered_point_count: int
    material_roughness: float = 0.85
    material_specular_ior_level: float = 0.50
    material_metallic: float = 0.0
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
