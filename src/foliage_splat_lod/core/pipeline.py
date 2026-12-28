"""Top-level pure NumPy pipeline orchestrating sampling -> LOD1 -> hierarchical merging."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np

from .clustering import fit_splats_lod1
from .merging import merge_splat_cloud
from .sampling import filter_spatial_outliers, sample_foliage_surface
from .telemetry import compute_lod_telemetry
from .types import (
    LodTelemetry,
    MaterialSampleSource,
    MeshTriangleData,
    PipelineResult,
    SplatCloud,
    SplatConfig,
)


def generate_splat_lods(
    mesh: MeshTriangleData,
    materials: dict[int, MaterialSampleSource],
    config: SplatConfig | None = None,
) -> PipelineResult:
    """Generate a hierarchical bottom-up Gaussian Splat LOD pyramid from foliage triangles."""
    cfg = config if config is not None else SplatConfig()
    cfg.validate()

    canopy_min, canopy_max = mesh.bbox()
    target_samples = max(cfg.lod_counts[0] * cfg.sample_multiplier, 16_000)

    sampled = sample_foliage_surface(
        mesh=mesh,
        materials=materials,
        target_samples=target_samples,
        alpha_threshold=cfg.alpha_threshold,
        seed=cfg.seed,
    )
    filtered = filter_spatial_outliers(
        points=sampled,
        canopy_bbox_min=canopy_min,
        canopy_bbox_max=canopy_max,
        grid_res=cfg.outlier_grid_res,
    )

    lod1 = fit_splats_lod1(
        points=filtered,
        canopy_bbox_min=canopy_min,
        canopy_bbox_max=canopy_max,
        config=cfg,
    )
    lods: list[SplatCloud] = [lod1]

    for budget in cfg.lod_counts[1:]:
        prev = lods[-1]
        if prev.count <= 1:
            raise ValueError(
                f"Cannot merge further: previous LOD has only {prev.count} splat(s)"
            )
        next_target = min(int(budget), prev.count - 1)
        merged = merge_splat_cloud(
            child=prev,
            target_count=next_target,
            canopy_bbox_min=canopy_min,
            canopy_bbox_max=canopy_max,
            config=cfg,
        )
        lods.append(merged)

    alpha_min = np.min(filtered.positions, axis=0).astype(np.float32)
    alpha_max = np.max(filtered.positions, axis=0).astype(np.float32)

    telemetry: list[LodTelemetry] = [
        compute_lod_telemetry(
            level=idx + 1,
            cloud=cloud,
            lod0_triangle_count=mesh.triangle_count,
            canopy_bbox_min=canopy_min,
            canopy_bbox_max=canopy_max,
            reference_bbox_min=alpha_min,
            reference_bbox_max=alpha_max,
        )
        for idx, cloud in enumerate(lods)
    ]

    return PipelineResult(
        lods=lods,
        telemetry=telemetry,
        lod0_triangle_count=mesh.triangle_count,
        canopy_bbox_min=(float(canopy_min[0]), float(canopy_min[1]), float(canopy_min[2])),
        canopy_bbox_max=(float(canopy_max[0]), float(canopy_max[1]), float(canopy_max[2])),
        sampled_point_count=sampled.count,
        filtered_point_count=filtered.count,
        config_snapshot=asdict(cfg),
    )
