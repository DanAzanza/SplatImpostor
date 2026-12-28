"""Compact 3D Viewport sidebar panel for SplatImpostor."""

import json

import bpy


class SPLAT_IMPOSTOR_PT_main(bpy.types.Panel):
    bl_label = "SplatImpostor"
    bl_idname = "SPLAT_IMPOSTOR_PT_main"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "SplatImpostor"

    def draw(self, context):
        layout = self.layout
        if layout is None:
            return
        settings = context.scene.splat_impostor_settings

        box = layout.box()
        box.label(text="Target & Preset", icon="OUTLINER_OB_MESH")
        box.prop(settings, "target_object")
        box.prop(settings, "asset_preset")
        box.operator("splat_impostor.refresh_materials", icon="FILE_REFRESH")
        for item in settings.materials:
            row = box.row()
            row.prop(item, "retain_as_mesh", text=f"Retain: {item.name}")
        box.prop(settings, "vertex_group")

        box = layout.box()
        box.label(text="LOD Budgets & Distances", icon="MOD_DECIM")
        box.prop(settings, "budget_preset")
        col = box.column(align=True)
        col.prop(settings, "lod1_count")
        col.prop(settings, "lod2_count")
        col.prop(settings, "lod3_count")
        box.prop(settings, "use_manual_distances")
        if settings.use_manual_distances:
            col = box.column(align=True)
            col.prop(settings, "lod_d1")
            col.prop(settings, "lod_d2")
            col.prop(settings, "lod_d3")

        box = layout.box()
        box.label(text="Sampling, Normals & AO", icon="SHADERFX")
        col = box.column(align=True)
        col.prop(settings, "normal_mode")
        col.prop(settings, "ao_mode")
        col.prop(settings, "alpha_mode")
        col.prop(settings, "alpha_threshold")
        col.prop(settings, "pca_scale_multiplier")
        col.prop(settings, "ao_strength")
        col.prop(settings, "normal_smoothing")
        col.prop(settings, "min_opacity")
        col.prop(settings, "max_anisotropy")
        col.prop(settings, "cast_shadows")
        col.prop(settings, "use_shadow_proxy")
        col.prop(settings, "retained_decimate_ratio")
        box.prop(settings, "use_manual_scales")
        if settings.use_manual_scales:
            col = box.column(align=True)
            col.prop(settings, "min_scale_override")
            col.prop(settings, "max_scale_override")

        layout.operator("splat_impostor.generate", icon="POINTCLOUD_DATA")
        layout.operator("splat_impostor.bind_camera", icon="CAMERA_DATA")

        exp_box = layout.box()
        exp_box.label(text="Engine Export (.glb + .splimp)", icon="EXPORT")
        exp_box.prop(settings, "export_directory")
        exp_box.prop(settings, "export_asset_name")
        exp_box.operator("splat_impostor.export_bundle", icon="EXPORT")

        if settings.telemetry_summary_json:
            try:
                report = json.loads(settings.telemetry_summary_json)
            except ValueError:
                return
            metrics = layout.box()
            metrics.label(
                text=f"LOD0 Tris: {report.get('lod0_triangle_count', 0)} | "
                f"Diag: {report.get('bbox_diagonal', 0.0):.2f}m",
                icon="INFO",
            )
            for lod in report.get("lods", []):
                metrics.label(
                    text=(
                        f"{lod['name']}: {lod['splat_count']} splats | "
                        f"{lod['compact_kb']} KB ({lod['reduction_vs_lod0_tris']}x)"
                    )
                )
