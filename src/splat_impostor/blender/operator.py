"""Blender 5.3+ PropertyGroups, explicit DI generator, and Operators for SplatImpostor."""

import json
from pathlib import Path

import bpy

from ..core.models import (
    AlphaMode,
    AoMode,
    AssetPreset,
    NormalMode,
    PipelineResult,
    SplatConfig,
)
from ..core.pipeline import generate_splat_lods
from ..core.telemetry import build_telemetry_report, format_telemetry_table
from .lod_switcher import (
    bind_camera_to_lod_root,
    remove_existing_lod_root,
    setup_distance_lod_hierarchy,
)
from .mesh_extract import (
    build_evaluated_lod0_and_retained,
    build_shadow_proxy_mesh,
    classify_retained_materials,
    compute_root_and_local_transform,
    extract_material_sources,
    extract_splat_triangles,
)
from .shader import create_relighting_material
from .splat_builder import create_splat_pointcloud_object

_BUDGET_PRESETS = {
    "ULTRA": (8000, 2400, 600),
    "HERO": (4000, 1200, 360),
    "MEDIUM": (2000, 600, 180),
    "DISTANT": (1000, 320, 100),
}


def _on_budget_preset_changed(self, _context) -> None:
    counts = _BUDGET_PRESETS.get(self.budget_preset)
    if counts is not None:
        self.lod1_count, self.lod2_count, self.lod3_count = counts


def _on_target_object_changed(self, _context) -> None:
    if self.target_object is not None and self.target_object.type == "MESH":
        sync_material_items(self, self.target_object)
    else:
        self.materials.clear()


def _on_asset_preset_changed(self, _context) -> None:
    preset = AssetPreset(self.asset_preset)
    cfg = SplatConfig.for_preset(preset)
    self.normal_mode = cfg.normal_mode.value
    self.ao_mode = cfg.ao_mode.value
    self.alpha_mode = cfg.alpha_mode.value
    self.normal_smoothing = cfg.normal_smoothing
    self.ao_strength = cfg.ao_strength
    self.min_opacity = cfg.min_opacity
    self.pca_scale_multiplier = cfg.pca_scale_multiplier
    self.max_anisotropy = cfg.max_anisotropy
    self.use_shadow_proxy = preset == AssetPreset.SOLID_ASSET
    if self.target_object is not None and self.target_object.type == "MESH":
        sync_material_items(self, self.target_object)
    else:
        self.materials.clear()


class SplatImpostorMaterialItem(bpy.types.PropertyGroup):
    name: bpy.props.StringProperty(name="Material")
    retain_as_mesh: bpy.props.BoolProperty(
        name="Retain as Mesh",
        description="Keep triangles using this material as crisp mesh geometry instead of splatting",
        default=False,
    )


class SplatImpostorSettings(bpy.types.PropertyGroup):
    target_object: bpy.props.PointerProperty(
        name="Target Asset",
        type=bpy.types.Object,
        poll=lambda _self, obj: obj.type == "MESH",
        update=_on_target_object_changed,
    )
    asset_preset: bpy.props.EnumProperty(
        name="Asset Preset",
        items=[
            ("SOLID_ASSET", "Solid Asset", "Convert 100% of mesh with SURFACE normals and no radial AO"),
            ("FOLIAGE_HYBRID", "Foliage Hybrid", "Retain trunk mesh and splat alpha-masked foliage cards"),
        ],
        default="SOLID_ASSET",
        update=_on_asset_preset_changed,
    )
    normal_mode: bpy.props.EnumProperty(
        name="Normal Mode",
        items=[
            ("SURFACE", "Surface", "Keep true oriented mesh normals (no hemisphere flip)"),
            ("CANOPY_RADIAL", "Canopy Radial", "Hemisphere-aligned radial canopy normals"),
        ],
        default="SURFACE",
    )
    ao_mode: bpy.props.EnumProperty(
        name="AO Mode",
        items=[
            ("NONE", "None (1.0)", "No radial fake AO (recommended for solid props/architecture)"),
            ("RADIAL_SHELL", "Radial Shell", "Darker core / brighter outer shell for foliage crowns"),
        ],
        default="NONE",
    )
    alpha_mode: bpy.props.EnumProperty(
        name="Alpha Mode",
        items=[
            ("IGNORE", "Ignore (Solid)", "Treat all triangles as opaque solid surfaces"),
            ("ALPHA_CLIP", "Alpha Clip", "Discard samples below alpha threshold"),
        ],
        default="IGNORE",
    )
    materials: bpy.props.CollectionProperty(type=SplatImpostorMaterialItem)
    vertex_group: bpy.props.StringProperty(
        name="Vertex Group",
        description="Optional vertex group restricting splatted triangles",
        default="",
    )
    budget_preset: bpy.props.EnumProperty(
        name="Budget Preset",
        items=[
            ("CUSTOM", "Custom", "Use manual LOD splat budgets"),
            ("ULTRA", "Ultra (8000/2400/600)", "Maximum fidelity close/mid budget"),
            ("HERO", "Hero (4000/1200/360)", "High-detail foreground asset"),
            ("MEDIUM", "Medium (2000/600/180)", "Balanced default budget"),
            ("DISTANT", "Distant (1000/320/100)", "Lightweight background asset"),
        ],
        default="MEDIUM",
        update=_on_budget_preset_changed,
    )
    lod1_count: bpy.props.IntProperty(name="LOD1 Splats", default=2000, min=10, max=50000)
    lod2_count: bpy.props.IntProperty(name="LOD2 Splats", default=600, min=5, max=25000)
    lod3_count: bpy.props.IntProperty(name="LOD3 Splats", default=180, min=2, max=10000)
    use_manual_distances: bpy.props.BoolProperty(
        name="Override Distances",
        description="Use manual switch distances instead of bounding-box-diagonal ratios",
        default=False,
    )
    lod_d1: bpy.props.FloatProperty(name="LOD1 Distance (m)", default=15.0, min=0.2, max=1000.0)
    lod_d2: bpy.props.FloatProperty(name="LOD2 Distance (m)", default=35.0, min=0.4, max=2000.0)
    lod_d3: bpy.props.FloatProperty(name="LOD3 Distance (m)", default=70.0, min=0.8, max=4000.0)
    use_manual_scales: bpy.props.BoolProperty(
        name="Override Scale Clamps",
        description="Use manual meter scale clamps instead of bounding-box-diagonal ratios",
        default=False,
    )
    min_scale_override: bpy.props.FloatProperty(
        name="Min Scale (m)", default=0.01, min=0.0001, max=10.0, precision=4
    )
    max_scale_override: bpy.props.FloatProperty(
        name="Max Scale (m)", default=0.5, min=0.001, max=100.0, precision=4
    )
    alpha_threshold: bpy.props.FloatProperty(
        name="Alpha Threshold", default=0.5, min=0.0, max=1.0
    )
    pca_scale_multiplier: bpy.props.FloatProperty(
        name="PCA Scale Mult", default=1.15, min=0.4, max=3.0
    )
    ao_strength: bpy.props.FloatProperty(name="AO Strength", default=0.0, min=0.0, max=1.0)
    normal_smoothing: bpy.props.FloatProperty(
        name="Normal Smoothing", default=0.0, min=0.0, max=1.0
    )
    min_opacity: bpy.props.FloatProperty(name="Min Opacity", default=0.98, min=0.05, max=1.0)
    max_anisotropy: bpy.props.FloatProperty(name="Max Anisotropy", default=10.0, min=1.0, max=12.0)
    cast_shadows: bpy.props.BoolProperty(
        name="Cast Shadows",
        description="Enable shadow casting on splat PointClouds (off avoids inter-splat self-shadowing)",
        default=False,
    )
    use_shadow_proxy: bpy.props.BoolProperty(
        name="Shadow Proxy Mesh",
        description="Add an invisible inward-shrunk ~300-tri mesh for clean ground shadows on LOD1-3 without splat self-shadowing",
        default=True,
    )
    retained_decimate_ratio: bpy.props.FloatProperty(
        name="Retained Decimate", default=1.0, min=0.05, max=1.0
    )
    export_directory: bpy.props.StringProperty(
        name="Export Folder",
        description="Output directory for <asset>.splimp and optional <asset>.glb",
        subtype="DIR_PATH",
        default="",
        options={"PATH_SUPPORTS_BLEND_RELATIVE"},
    )
    export_asset_name: bpy.props.StringProperty(
        name="Asset Name",
        description="Optional base filename for the exported bundle",
        default="",
    )
    telemetry_summary_json: bpy.props.StringProperty(default="")


def sync_material_items(
    settings: SplatImpostorSettings,
    obj: bpy.types.Object,
) -> None:
    """Populate material checklist with auto-detected ``retain_as_mesh`` flags for preset."""
    preset = AssetPreset(settings.asset_preset)
    retained = classify_retained_materials(obj, preset=preset, explicit_retained_names=None)
    settings.materials.clear()
    for idx, slot in enumerate(obj.material_slots):
        if slot.material is None:
            continue
        item = settings.materials.add()
        item.name = slot.material.name
        item.retain_as_mesh = idx in retained


def _refresh_depsgraph(view_layer: bpy.types.ViewLayer):
    view_layer.update()
    depsgraph = getattr(view_layer, "depsgraph", None)
    if depsgraph is None and bpy.context is not None:
        depsgraph = bpy.context.evaluated_depsgraph_get()
    if depsgraph is None:
        raise RuntimeError("No active depsgraph available for mesh evaluation")
    return depsgraph


def generate_splat_impostor_for_object(
    scene: bpy.types.Scene,
    view_layer: bpy.types.ViewLayer,
    source_obj: bpy.types.Object,
    config: SplatConfig,
    retained_material_names: set[str] | None = None,
    vertex_group: str = "",
    retained_decimate_ratio: float = 1.0,
    telemetry_json_path: str | Path | None = None,
    cast_shadows: bool = False,
    use_shadow_proxy: bool | None = None,
) -> tuple[bpy.types.Object, PipelineResult]:
    """Generate a SplatImpostor LOD hierarchy (optional retained mesh + LOD0..N splats)."""
    config.validate()
    if source_obj.type != "MESH" or source_obj.data is None:
        raise ValueError(f"Target object '{source_obj.name}' must be a Mesh")

    retained_slots = classify_retained_materials(
        source_obj,
        preset=config.asset_preset,
        explicit_retained_names=retained_material_names,
    )

    prev_hide_vp = source_obj.hide_viewport
    prev_hide_render = source_obj.hide_render
    root_name = f"{source_obj.name}_Splat"
    target_col = source_obj.users_collection[0] if source_obj.users_collection else scene.collection
    try:
        source_obj.hide_viewport = False
        depsgraph = _refresh_depsgraph(view_layer)
        mesh_data, _total_tris = extract_splat_triangles(
            source_obj,
            depsgraph=depsgraph,
            retained_slot_indices=retained_slots,
            vertex_group_name=vertex_group,
        )
        mat_sources = extract_material_sources(source_obj, retained_slots)
        result = generate_splat_lods(mesh_data, mat_sources, config=config)

        remove_existing_lod_root(root_name)
        depsgraph = _refresh_depsgraph(view_layer)
        root_loc, root_euler, _ = compute_root_and_local_transform(
            source_obj.evaluated_get(depsgraph)
        )
        retained_obj, lod0_obj = build_evaluated_lod0_and_retained(
            source_obj=source_obj,
            depsgraph=depsgraph,
            retained_slot_indices=retained_slots,
            root_name=root_name,
            collection=target_col,
            retained_decimate_ratio=retained_decimate_ratio,
        )
        source_obj.hide_viewport = True
        source_obj.hide_render = True
    except Exception:
        source_obj.hide_viewport = prev_hide_vp
        source_obj.hide_render = prev_hide_render
        raise

    splat_mat = create_relighting_material(
        name=f"{root_name}_RelightMat",
        ao_strength=config.ao_strength,
        roughness=result.material_roughness,
        specular_ior_level=result.material_specular_ior_level,
        metallic=result.material_metallic,
    )
    lod_objects: list[bpy.types.Object] = [lod0_obj]
    for idx, cloud in enumerate(result.lods, start=1):
        lod_obj = create_splat_pointcloud_object(
            name=f"{root_name}_LOD{idx}",
            cloud=cloud,
            material=splat_mat,
            collection=target_col,
            cast_shadows=cast_shadows,
        )
        lod_objects.append(lod_obj)

    resolve_proxy = (
        (config.asset_preset == AssetPreset.SOLID_ASSET and not cast_shadows)
        if use_shadow_proxy is None
        else bool(use_shadow_proxy)
    )
    shadow_proxy_obj: bpy.types.Object | None = None
    if resolve_proxy and not cast_shadows:
        shadow_proxy_obj = build_shadow_proxy_mesh(
            lod0_obj=lod0_obj,
            root_name=root_name,
            bbox_diagonal=result.bbox_diagonal,
            collection=target_col,
            view_layer=view_layer,
        )

    root = setup_distance_lod_hierarchy(
        root_name=root_name,
        location=root_loc,
        rotation_euler=root_euler,
        retained_obj=retained_obj,
        lod_objects=lod_objects,
        distances=result.resolved_lod_distances,
        camera=scene.camera,
        collection=target_col,
        shadow_proxy_obj=shadow_proxy_obj,
    )

    view_layer.update()
    report = build_telemetry_report(result)
    if telemetry_json_path is not None:
        out_path = Path(telemetry_json_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n" + format_telemetry_table(result) + "\n")
    return root, result


class SPLAT_IMPOSTOR_OT_refresh_materials(bpy.types.Operator):
    bl_idname = "splat_impostor.refresh_materials"
    bl_label = "Refresh Materials"
    bl_description = "Scan target asset material slots for the active preset"

    def execute(self, context):
        settings = context.scene.splat_impostor_settings
        target = settings.target_object or context.active_object
        if target is None or target.type != "MESH":
            self.report({"ERROR"}, "Select a Mesh object as Target Asset first")
            return {"CANCELLED"}
        if settings.target_object != target:
            settings.target_object = target
        sync_material_items(settings, target)
        return {"FINISHED"}


class SPLAT_IMPOSTOR_OT_generate(bpy.types.Operator):
    bl_idname = "splat_impostor.generate"
    bl_label = "Generate Splat Impostor LODs"
    bl_description = "Convert target mesh into dynamically relightable Gaussian Splat LODs"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        settings = context.scene.splat_impostor_settings
        target = settings.target_object or context.active_object
        if target is None or target.type != "MESH":
            self.report({"ERROR"}, "Select a valid Mesh object as Target Asset")
            return {"CANCELLED"}
        if settings.target_object != target:
            settings.target_object = target

        retained_names: set[str] | None = None
        if len(settings.materials) > 0:
            retained_names = {item.name for item in settings.materials if item.retain_as_mesh}

        cfg = SplatConfig(
            asset_preset=AssetPreset(settings.asset_preset),
            normal_mode=NormalMode(settings.normal_mode),
            ao_mode=AoMode(settings.ao_mode),
            alpha_mode=AlphaMode(settings.alpha_mode),
            lod_counts=(settings.lod1_count, settings.lod2_count, settings.lod3_count),
            alpha_threshold=settings.alpha_threshold,
            pca_scale_multiplier=settings.pca_scale_multiplier,
            ao_strength=settings.ao_strength,
            normal_smoothing=settings.normal_smoothing,
            min_opacity=settings.min_opacity,
            max_opacity=1.0,
            max_anisotropy=settings.max_anisotropy,
            min_scale_override=settings.min_scale_override if settings.use_manual_scales else None,
            max_scale_override=settings.max_scale_override if settings.use_manual_scales else None,
            lod_distances_override=(
                (settings.lod_d1, settings.lod_d2, settings.lod_d3)
                if settings.use_manual_distances
                else None
            ),
        )
        try:
            root, result = generate_splat_impostor_for_object(
                scene=context.scene,
                view_layer=context.view_layer,
                source_obj=target,
                config=cfg,
                retained_material_names=retained_names,
                vertex_group=settings.vertex_group,
                retained_decimate_ratio=settings.retained_decimate_ratio,
                cast_shadows=bool(settings.cast_shadows),
                use_shadow_proxy=bool(settings.use_shadow_proxy),
            )
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        settings.telemetry_summary_json = json.dumps(build_telemetry_report(result))
        self.report({"INFO"}, f"Generated LOD hierarchy '{root.name}'")
        return {"FINISHED"}


class SPLAT_IMPOSTOR_OT_bind_camera(bpy.types.Operator):
    bl_idname = "splat_impostor.bind_camera"
    bl_label = "Bind Active Camera"
    bl_description = "Rebind LOD distance drivers on the selected Root empty to the scene camera"

    def execute(self, context):
        cam = context.scene.camera
        if cam is None:
            self.report({"ERROR"}, "No active scene camera found")
            return {"CANCELLED"}
        active = context.active_object
        if active is None or not active.get("spim_is_root", False):
            self.report({"ERROR"}, "Select a SplatImpostor Root empty first")
            return {"CANCELLED"}
        count = bind_camera_to_lod_root(active, cam)
        context.view_layer.update()
        self.report({"INFO"}, f"Bound {count} LOD drivers to camera '{cam.name}'")
        return {"FINISHED"}
