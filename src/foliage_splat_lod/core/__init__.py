"""Pure Python/NumPy core algorithms for FoliageSplatLOD (zero bpy imports)."""

from .clustering import (
    covariance_to_ellipsoid,
    fit_splats_lod1,
    partition_points_kd,
    quaternion_wxyz_to_rotation_matrix,
    rotation_matrix_to_quaternion_wxyz,
)
from .color import linear_to_srgb, rec709_luminance, srgb_to_linear
from .merging import merge_gaussian_group, merge_splat_cloud
from .pipeline import generate_splat_lods
from .qa_metrics import (
    compose_contact_sheet,
    compute_color_fidelity,
    compute_contrast_metrics,
    compute_mask_iou,
    compute_relighting_metrics,
    evaluate_visual_qa,
)
from .sampling import (
    filter_spatial_outliers,
    sample_foliage_surface,
    sample_texture_bilinear,
)
from .telemetry import (
    COMPACT_BYTES_PER_SPLAT,
    FLOAT32_BYTES_PER_SPLAT,
    build_telemetry_report,
    compute_lod_telemetry,
    format_telemetry_table,
)
from .types import (
    LodTelemetry,
    MaterialSampleSource,
    MeshTriangleData,
    PipelineResult,
    SampledPoints,
    SplatCloud,
    SplatConfig,
    TextureBuffer,
    VisualQaMetrics,
)

__all__ = [
    "COMPACT_BYTES_PER_SPLAT",
    "FLOAT32_BYTES_PER_SPLAT",
    "LodTelemetry",
    "MaterialSampleSource",
    "MeshTriangleData",
    "PipelineResult",
    "SampledPoints",
    "SplatCloud",
    "SplatConfig",
    "TextureBuffer",
    "VisualQaMetrics",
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
    "partition_points_kd",
    "quaternion_wxyz_to_rotation_matrix",
    "rec709_luminance",
    "rotation_matrix_to_quaternion_wxyz",
    "sample_foliage_surface",
    "sample_texture_bilinear",
    "srgb_to_linear",
]
