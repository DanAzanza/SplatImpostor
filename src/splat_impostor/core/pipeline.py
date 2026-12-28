"""Top-level pure NumPy pipeline orchestrating sampling -> LOD1 -> hierarchical merging."""

from __future__ import annotations

from dataclasses import asdict, replace
from enum import Enum
from typing import Any

import numpy as np

from .clustering import fit_splats_lod1
from .merging import merge_splat_cloud_with_mapping
from .models import (
    AlphaMode,
    AssetPreset,
    LodTelemetry,
    MaterialSampleSource,
    MeshTriangleData,
    PipelineResult,
    SplatCloud,
    SplatConfig,
)
from .sampling import filter_spatial_outliers, sample_surface
from .telemetry import compute_lod_telemetry


def _serialize_config(cfg: SplatConfig) -> dict[str, Any]:
    raw = asdict(cfg)
    return {k: (v.value if isinstance(v, Enum) else v) for k, v in raw.items()}


def generate_splat_lods(
    mesh: MeshTriangleData,
    materials: dict[int, MaterialSampleSource],
    config: SplatConfig | None = None,
) -> PipelineResult:
    """Generate a hierarchical bottom-up Gaussian Splat LOD pyramid from triangles."""
    cfg = config if config is not None else SplatConfig()
    cfg.validate()

    bbox_min, bbox_max = mesh.bbox()
    diagonal = float(np.linalg.norm((bbox_max - bbox_min).astype(np.float64)))
    min_scale, max_scale = cfg.resolve_scale_bounds(diagonal)
    lod_distances = cfg.resolve_lod_distances(diagonal)
    target_samples = max(cfg.lod_counts[0] * cfg.sample_multiplier, 16_000)

    sampled = sample_surface(
        mesh=mesh,
        materials=materials,
        target_samples=target_samples,
        alpha_mode=cfg.alpha_mode,
        alpha_threshold=cfg.alpha_threshold,
        seed=cfg.seed,
    )
    if cfg.alpha_mode == AlphaMode.ALPHA_CLIP:
        filtered = filter_spatial_outliers(
            points=sampled,
            bbox_min=bbox_min,
            bbox_max=bbox_max,
            grid_res=cfg.outlier_grid_res,
        )
    else:
        filtered = sampled

    lod1 = fit_splats_lod1(
        points=filtered,
        bbox_min=bbox_min,
        bbox_max=bbox_max,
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
        merged, child_to_parent = merge_splat_cloud_with_mapping(
            child=prev,
            target_count=next_target,
            bbox_min=bbox_min,
            bbox_max=bbox_max,
            config=cfg,
        )
        lods[-1] = replace(prev, parent_indices=child_to_parent)
        lods.append(merged)

    lods[-1] = replace(
        lods[-1], parent_indices=np.full(lods[-1].count, 0xFFFF, dtype=np.int32)
    )

    ref_min = np.min(filtered.positions, axis=0).astype(np.float32)
    ref_max = np.max(filtered.positions, axis=0).astype(np.float32)

    telemetry: list[LodTelemetry] = [
        compute_lod_telemetry(
            level=idx + 1,
            cloud=cloud,
            lod0_triangle_count=mesh.triangle_count,
            canopy_bbox_min=bbox_min,
            canopy_bbox_max=bbox_max,
            reference_bbox_min=ref_min,
            reference_bbox_max=ref_max,
        )
        for idx, cloud in enumerate(lods)
    ]

    # Compute triangle-count-weighted PBR averages for lighting parity with LOD0
    spec_cap = 0.22 if cfg.asset_preset == AssetPreset.FOLIAGE_HYBRID else 0.50
    mat_rough = 0.85
    mat_spec = 0.05 if cfg.asset_preset == AssetPreset.FOLIAGE_HYBRID else 0.50
    mat_metallic = 0.0
    if materials:
        unique_mats, counts = np.unique(mesh.material_indices, return_counts=True)
        w_tot = 0.0
        r_acc = 0.0
        s_acc = 0.0
        m_acc = 0.0
        for mid, cnt in zip(unique_mats, counts):
            src = materials.get(int(mid))
            if src is None:
                continue
            w = float(cnt)
            r_acc += w * float(src.roughness)
            s_acc += w * float(src.specular_ior_level)
            m_acc += w * float(src.metallic)
            w_tot += w
        if w_tot > 0.0:
            mat_rough = float(np.clip(r_acc / w_tot, 0.15, 0.95))
            mat_spec = float(np.clip(s_acc / w_tot, 0.05, spec_cap))
            mat_metallic = float(np.clip(m_acc / w_tot, 0.0, 1.0))

    return PipelineResult(
        lods=lods,
        telemetry=telemetry,
        lod0_triangle_count=mesh.triangle_count,
        canopy_bbox_min=(float(bbox_min[0]), float(bbox_min[1]), float(bbox_min[2])),
        canopy_bbox_max=(float(bbox_max[0]), float(bbox_max[1]), float(bbox_max[2])),
        bbox_diagonal=diagonal,
        resolved_min_scale=min_scale,
        resolved_max_scale=max_scale,
        resolved_lod_distances=lod_distances,
        sampled_point_count=sampled.count,
        filtered_point_count=filtered.count,
        material_roughness=mat_rough,
        material_specular_ior_level=mat_spec,
        material_metallic=mat_metallic,
        config_snapshot=_serialize_config(cfg),
    )
