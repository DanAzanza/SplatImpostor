"""Compact 3D Viewport sidebar panel for FoliageSplatLOD."""

import json

import bpy


class FOLIAGESPLAT_PT_main(bpy.types.Panel):
    bl_label = "Foliage Splat LOD"
    bl_idname = "FOLIAGESPLAT_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "FoliageSplat"

    def draw(self, context):
        layout = self.layout
        if layout is None:
            return
        settings = context.scene.foliage_splat_settings

        box = layout.box()
        box.label(text="Target & Foliage Mask", icon="OUTLINER_OB_MESH")
        box.prop(settings, "target_object")
        box.operator("foliagesplat.refresh_materials", icon="FILE_REFRESH")
        for item in settings.materials:
            row = box.row()
            row.prop(item, "is_foliage", text=item.name)
        box.prop(settings, "vertex_group")

        box = layout.box()
        box.label(text="LOD Budgets & Distances", icon="MOD_DECIM")
        box.prop(settings, "preset")
        col = box.column(align=True)
        col.prop(settings, "lod1_count")
        col.prop(settings, "lod2_count")
        col.prop(settings, "lod3_count")
        col = box.column(align=True)
        col.prop(settings, "lod_d1")
        col.prop(settings, "lod_d2")
        col.prop(settings, "lod_d3")

        box = layout.box()
        box.label(text="Splat & Relighting Settings", icon="SHADERFX")
        col = box.column(align=True)
        col.prop(settings, "alpha_threshold")
        col.prop(settings, "pca_scale_multiplier")
        col.prop(settings, "ao_strength")
        col.prop(settings, "normal_smoothing")
        col.prop(settings, "min_opacity")
        col.prop(settings, "max_anisotropy")
        col.prop(settings, "trunk_decimate_ratio")

        layout.operator("foliagesplat.generate", icon="POINTCLOUD_DATA")
        layout.operator("foliagesplat.bind_camera", icon="CAMERA_DATA")

        if settings.telemetry_summary_json:
            try:
                report = json.loads(settings.telemetry_summary_json)
            except ValueError:
                return
            metrics = layout.box()
            metrics.label(
                text=f"LOD0 Tris: {report.get('lod0_triangle_count', 0)}",
                icon="INFO",
            )
            for lod in report.get("lods", []):
                metrics.label(
                    text=(
                        f"{lod['name']}: {lod['splat_count']} splats | "
                        f"{lod['compact_kb']} KB ({lod['reduction_vs_lod0_tris']}x)"
                    )
                )
