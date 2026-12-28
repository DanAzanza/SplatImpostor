"""Blender 5.3+ PropertyGroups, explicit DI generator, and Operators."""

import json
from pathlib import Path

import bpy

from ..core.pipeline import generate_splat_lods
from ..core.telemetry import build_telemetry_report, format_telemetry_table
from ..core.types import PipelineResult, SplatConfig
from .lod_switcher import (
    bind_camera_to_lod_root,
    remove_existing_lod_root,
    setup_distance_lod_hierarchy,
)
from .mesh_extract import (
    classify_foliage_materials,
    extract_foliage_triangles,
    extract_material_sources,
    split_trunk_and_foliage_meshes,
)
from .shader import create_relighting_material
from .splat_builder import create_splat_pointcloud_object

_PRESETS = {
    "HERO": (3000, 900, 280),
    "MEDIUM": (2000, 600, 180),
    "DISTANT": (1000, 320, 100),
}


def _on_preset_changed(self, _context) -> None:
    counts = _PRESETS.get(self.preset)
    if counts is not None:
        self.lod1_count, self.lod2_count, self.lod3_count = counts


class FoliageSplatMaterialItem(bpy.types.PropertyGroup):
    name: bpy.props.StringProperty(name="Material")
    is_foliage: bpy.props.BoolProperty(
        name="Foliage",
        description="Convert triangles using this material into Gaussian Splats",
        default=False,
    )


class FoliageSplatSettings(bpy.types.PropertyGroup):
    target_object: bpy.props.PointerProperty(
        name="Target Asset",
        type=bpy.types.Object,
        poll=lambda _self, obj: obj.type == "MESH",
    )
    materials: bpy.props.CollectionProperty(type=FoliageSplatMaterialItem)
    vertex_group: bpy.props.StringProperty(
        name="Vertex Group",
        description="Optional vertex group restricting sampled foliage triangles",
        default="",
    )
    preset: bpy.props.EnumProperty(
        name="Budget Preset",
        items=[
            ("CUSTOM", "Custom", "Use manual LOD splat budgets"),
            ("HERO", "Hero (3000/900/280)", "High-detail foreground tree"),
            ("MEDIUM", "Medium (2000/600/180)", "Balanced default budget"),
            ("DISTANT", "Distant (1000/320/100)", "Lightweight background tree"),
        ],
        default="MEDIUM",
        update=_on_preset_changed,
    )
    lod1_count: bpy.props.IntProperty(name="LOD1 Splats", default=2000, min=10, max=50000)
    lod2_count: bpy.props.IntProperty(name="LOD2 Splats", default=600, min=5, max=25000)
    lod3_count: bpy.props.IntProperty(name="LOD3 Splats", default=180, min=2, max=10000)
    lod_d1: bpy.props.FloatProperty(name="LOD1 Distance (m)", default=15.0, min=0.5, max=500.0)
    lod_d2: bpy.props.FloatProperty(name="LOD2 Distance (m)", default=35.0, min=1.0, max=1000.0)
    lod_d3: bpy.props.FloatProperty(name="LOD3 Distance (m)", default=70.0, min=2.0, max=2000.0)
    alpha_threshold: bpy.props.FloatProperty(
        name="Alpha Threshold", default=0.5, min=0.0, max=1.0
    )
    pca_scale_multiplier: bpy.props.FloatProperty(
        name="PCA Scale Mult", default=0.85, min=0.4, max=3.0
    )
    ao_strength: bpy.props.FloatProperty(name="AO Strength", default=0.35, min=0.0, max=1.0)
    normal_smoothing: bpy.props.FloatProperty(
        name="Normal Smoothing", default=0.85, min=0.0, max=1.0
    )
    min_opacity: bpy.props.FloatProperty(name="Min Opacity", default=0.80, min=0.05, max=0.95)
    max_anisotropy: bpy.props.FloatProperty(name="Max Anisotropy", default=4.0, min=1.0, max=12.0)
    trunk_decimate_ratio: bpy.props.FloatProperty(
        name="Trunk Decimate", default=1.0, min=0.05, max=1.0
    )
    telemetry_summary_json: bpy.props.StringProperty(default="")


def sync_material_items(settings: FoliageSplatSettings, obj: bpy.types.Object) -> None:
    """Populate the material checklist for ``obj`` with auto-detected foliage flags."""
    detected = classify_foliage_materials(obj, explicit_names=None)
    settings.materials.clear()
    for idx, slot in enumerate(obj.material_slots):
        if slot.material is None:
            continue
        item = settings.materials.add()
        item.name = slot.material.name
        item.is_foliage = idx in detected


def generate_foliage_splat_lods_for_object(
    scene: bpy.types.Scene,
    view_layer: bpy.types.ViewLayer,
    source_obj: bpy.types.Object,
    config: SplatConfig,
    foliage_material_names: set[str] | None = None,
    vertex_group: str = "",
    trunk_decimate_ratio: float = 1.0,
    telemetry_json_path: str | Path | None = None,
) -> tuple[bpy.types.Object, PipelineResult]:
    """Generate a hybrid Trunk + LOD0..N Gaussian Splat hierarchy for ``source_obj``."""
    config.validate()
    if source_obj.type != "MESH" or source_obj.data is None:
        raise ValueError(f"Target object '{source_obj.name}' must be a Mesh")

    foliage_slots = classify_foliage_materials(source_obj, explicit_names=foliage_material_names)
    if not foliage_slots:
        raise ValueError(
            f"No foliage materials detected/selected on '{source_obj.name}'. "
            "Mark at least one foliage material slot."
        )

    view_layer.update()
    depsgraph = getattr(view_layer, "depsgraph", None)
    if depsgraph is None and bpy.context is not None:
        depsgraph = bpy.context.evaluated_depsgraph_get()
    if depsgraph is None:
        raise RuntimeError("No active depsgraph available for mesh evaluation")

    mesh_data, _lod0_total_tris = extract_foliage_triangles(
        source_obj,
        depsgraph=depsgraph,
        foliage_slot_indices=foliage_slots,
        vertex_group_name=vertex_group,
    )
    mat_sources = extract_material_sources(source_obj, foliage_slots)
    result = generate_splat_lods(mesh_data, mat_sources, config=config)

    root_name = f"{source_obj.name}_Splat"
    remove_existing_lod_root(root_name)

    target_col = source_obj.users_collection[0] if source_obj.users_collection else scene.collection
    trunk_obj, foliage_lod0 = split_trunk_and_foliage_meshes(
        source_obj=source_obj,
        foliage_slot_indices=foliage_slots,
        root_name=root_name,
        collection=target_col,
        trunk_decimate_ratio=trunk_decimate_ratio,
    )
    # Hide untouched original so it never z-fights with the generated LOD hierarchy
    source_obj.hide_viewport = True
    source_obj.hide_render = True

    splat_mat = create_relighting_material(
        name=f"{root_name}_RelightMat",
        ao_strength=config.ao_strength,
    )
    lod_objects: list[bpy.types.Object] = [foliage_lod0]
    for idx, cloud in enumerate(result.lods, start=1):
        lod_obj = create_splat_pointcloud_object(
            name=f"{root_name}_LOD{idx}",
            cloud=cloud,
            material=splat_mat,
            collection=target_col,
        )
        lod_objects.append(lod_obj)

    root = setup_distance_lod_hierarchy(
        root_name=root_name,
        location=(
            float(source_obj.location[0]),
            float(source_obj.location[1]),
            float(source_obj.location[2]),
        ),
        rotation_euler=(
            float(source_obj.rotation_euler[0]),
            float(source_obj.rotation_euler[1]),
            float(source_obj.rotation_euler[2]),
        ),
        trunk_obj=trunk_obj,
        lod_objects=lod_objects,
        distances=config.lod_distances,
        camera=scene.camera,
        collection=target_col,
    )

    view_layer.update()
    report = build_telemetry_report(result)
    if telemetry_json_path is not None:
        out_path = Path(telemetry_json_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n" + format_telemetry_table(result) + "\n")
    return root, result


class FOLIAGESPLAT_OT_refresh_materials(bpy.types.Operator):
    bl_idname = "foliagesplat.refresh_materials"
    bl_label = "Refresh Materials"
    bl_description = "Scan target asset material slots and auto-detect foliage materials"

    def execute(self, context):
        settings = context.scene.foliage_splat_settings
        target = settings.target_object or context.active_object
        if target is None or target.type != "MESH":
            self.report({"ERROR"}, "Select a Mesh object as Target Asset first")
            return {"CANCELLED"}
        settings.target_object = target
        sync_material_items(settings, target)
        return {"FINISHED"}


class FOLIAGESPLAT_OT_generate(bpy.types.Operator):
    bl_idname = "foliagesplat.generate"
    bl_label = "Generate Foliage Splat LODs"
    bl_description = "Convert foliage materials into hybrid relightable Gaussian Splat LODs"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        settings = context.scene.foliage_splat_settings
        target = settings.target_object or context.active_object
        if target is None or target.type != "MESH":
            self.report({"ERROR"}, "Select a valid Mesh object as Target Asset")
            return {"CANCELLED"}
        settings.target_object = target

        explicit_names: set[str] | None = None
        if len(settings.materials) > 0:
            explicit_names = {item.name for item in settings.materials if item.is_foliage}

        cfg = SplatConfig(
            lod_counts=(settings.lod1_count, settings.lod2_count, settings.lod3_count),
            alpha_threshold=settings.alpha_threshold,
            pca_scale_multiplier=settings.pca_scale_multiplier,
            ao_strength=settings.ao_strength,
            normal_smoothing=settings.normal_smoothing,
            min_opacity=settings.min_opacity,
            max_anisotropy=settings.max_anisotropy,
            lod_distances=(settings.lod_d1, settings.lod_d2, settings.lod_d3),
        )
        try:
            root, result = generate_foliage_splat_lods_for_object(
                scene=context.scene,
                view_layer=context.view_layer,
                source_obj=target,
                config=cfg,
                foliage_material_names=explicit_names,
                vertex_group=settings.vertex_group,
                trunk_decimate_ratio=settings.trunk_decimate_ratio,
            )
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        settings.telemetry_summary_json = json.dumps(build_telemetry_report(result))
        self.report({"INFO"}, f"Generated LOD hierarchy '{root.name}'")
        return {"FINISHED"}


class FOLIAGESPLAT_OT_bind_camera(bpy.types.Operator):
    bl_idname = "foliagesplat.bind_camera"
    bl_label = "Bind Active Camera"
    bl_description = "Rebind LOD distance drivers on the selected Root empty to the scene camera"

    def execute(self, context):
        cam = context.scene.camera
        if cam is None:
            self.report({"ERROR"}, "No active scene camera found")
            return {"CANCELLED"}
        active = context.active_object
        if active is None or not active.get("fsl_is_root", False):
            self.report({"ERROR"}, "Select a FoliageSplatLOD Root empty first")
            return {"CANCELLED"}
        count = bind_camera_to_lod_root(active, cam)
        context.view_layer.update()
        self.report({"INFO"}, f"Bound {count} LOD drivers to camera '{cam.name}'")
        return {"FINISHED"}
