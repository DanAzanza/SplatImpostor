"""Pure Python/NumPy core algorithms for SplatImpostor (zero bpy imports)."""

from .clustering import (
    assert_cloud_finite,
    covariance_to_ellipsoid,
    fit_splats_lod1,
    partition_points_kd,
    quaternion_wxyz_to_rotation_matrix,
    rotation_matrix_to_quaternion_wxyz,
)
from .color import linear_to_srgb, rec709_luminance, srgb_to_linear
from .merging import merge_gaussian_group, merge_splat_cloud, merge_splat_cloud_with_mapping
from .models import (
    NEUTRAL_FALLBACK_ALBEDO,
    AlphaMode,
    AoMode,
    AssetPreset,
    LodTelemetry,
    MaterialSampleSource,
    MeshTriangleData,
    NormalMode,
    PipelineResult,
    SampledPoints,
    SplatCloud,
    SplatConfig,
    TextureBuffer,
    VisualQaMetrics,
)
from .pipeline import generate_splat_lods
from .qa_metrics import (
    compose_contact_sheet,
    compute_color_fidelity,
    compute_contrast_metrics,
    compute_mask_iou,
    compute_relighting_metrics,
    evaluate_visual_qa,
)
from .sampling import filter_spatial_outliers, sample_surface, sample_texture_bilinear
from .telemetry import (
    COMPACT_BYTES_PER_SPLAT,
    FLOAT32_BYTES_PER_SPLAT,
    build_telemetry_report,
    compute_lod_telemetry,
    format_telemetry_table,
)

__all__ = [
    "COMPACT_BYTES_PER_SPLAT",
    "FLOAT32_BYTES_PER_SPLAT",
    "NEUTRAL_FALLBACK_ALBEDO",
    "AlphaMode",
    "AoMode",
    "AssetPreset",
    "LodTelemetry",
    "MaterialSampleSource",
    "MeshTriangleData",
    "NormalMode",
    "PipelineResult",
    "SampledPoints",
    "SplatCloud",
    "SplatConfig",
    "TextureBuffer",
    "VisualQaMetrics",
    "assert_cloud_finite",
    "build_telemetry_report",
    "compose_contact_sheet",
    "compute_color_fidelity",
    "compute_contrast_metrics",
    "compute_lod_telemetry",
    "compute_mask_iou",
    "compute_relighting_metrics",
    "covariance_to_ellipsoid",
    "evaluate_visual_qa",
    "filter_spatial_outliers",
    "fit_splats_lod1",
    "format_telemetry_table",
    "generate_splat_lods",
    "linear_to_srgb",
    "merge_gaussian_group",
    "merge_splat_cloud",
    "merge_splat_cloud_with_mapping",
    "partition_points_kd",
    "quaternion_wxyz_to_rotation_matrix",
    "rec709_luminance",
    "rotation_matrix_to_quaternion_wxyz",
    "sample_surface",
    "sample_texture_bilinear",
    "srgb_to_linear",
]
