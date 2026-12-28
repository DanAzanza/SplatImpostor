"""Engine bundle exporter: writes <asset>.splimp + optional <asset>.glb (retained mesh)."""

import re
import tempfile
from pathlib import Path

import bpy
import numpy as np

from ..core.models import SplatCloud
from ..core.splimp_io import (
    build_splimp_manifest,
    pack_splat_cloud_to_splimp,
    write_splimp,
)
from .splat_builder import read_splat_cloud_from_pointcloud

_UNSAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _sanitize_asset_name(raw_name: str) -> str:
    cleaned = raw_name.strip()
    if cleaned.endswith("_Splat_Root"):
        cleaned = cleaned[: -len("_Splat_Root")]
    cleaned = _UNSAFE_NAME_RE.sub("_", cleaned).strip("._-")
    if not cleaned:
        raise ValueError(f"Asset name '{raw_name}' is empty after sanitization")
    return cleaned


def _scale_cloud_for_unit_length(cloud: SplatCloud, unit_scale: float) -> SplatCloud:
    if abs(unit_scale - 1.0) <= 1e-6:
        return cloud
    s = np.float32(unit_scale)
    return SplatCloud(
        positions=(cloud.positions * s).astype(np.float32),
        scales=(cloud.scales * s).astype(np.float32),
        raw_scales=(cloud.raw_scales * s).astype(np.float32),
        rotations=cloud.rotations,
        albedo=cloud.albedo,
        canopy_normals=cloud.canopy_normals,
        ao=cloud.ao,
        opacity=cloud.opacity,
        weights=cloud.weights,
        parent_indices=cloud.parent_indices,
    )


def _export_retained_glb(
    scene: bpy.types.Scene,
    view_layer: bpy.types.ViewLayer,
    retained_obj: bpy.types.Object,
    glb_path: Path,
    unit_scale: float,
) -> None:
    """Export ``retained_obj`` with all active modifiers applied via ``obj.copy()``."""
    if retained_obj.type != "MESH" or retained_obj.data is None:
        raise ValueError(f"Retained object '{retained_obj.name}' is not a valid mesh")

    prev_active = view_layer.objects.active
    prev_selected = list(view_layer.objects.selected)
    # obj.copy() preserves active modifiers (e.g. RetainedDecimate) for export_apply=True
    temp_obj = retained_obj.copy()
    temp_obj.name = f"{retained_obj.name}_ExportTmp"
    temp_obj.parent = None
    temp_obj.matrix_world.identity()
    temp_obj.hide_viewport = False
    temp_obj.hide_render = False
    if abs(unit_scale - 1.0) > 1e-6:
        temp_obj.scale = (unit_scale, unit_scale, unit_scale)

    scene.collection.objects.link(temp_obj)
    try:
        for obj in list(view_layer.objects.selected):
            obj.select_set(False)
        temp_obj.hide_set(False)
        temp_obj.select_set(True)
        view_layer.objects.active = temp_obj
        view_layer.update()

        res = bpy.ops.export_scene.gltf(
            filepath=str(glb_path),
            export_format="GLB",
            use_selection=True,
            use_active_scene=True,
            export_yup=True,
            export_apply=True,
        )
        if "FINISHED" not in res:
            raise RuntimeError(f"glTF export did not finish cleanly: {res}")
    finally:
        bpy.data.objects.remove(temp_obj, do_unlink=True)
        for obj in list(view_layer.objects.selected):
            try:
                obj.select_set(False)
            except (ReferenceError, AttributeError):
                pass
        for obj in prev_selected:
            try:
                obj.select_set(True)
            except (ReferenceError, AttributeError):
                pass
        try:
            view_layer.objects.active = prev_active
        except (ReferenceError, AttributeError):
            pass


def export_engine_bundle(
    scene: bpy.types.Scene,
    view_layer: bpy.types.ViewLayer,
    root_obj: bpy.types.Object,
    output_dir: str | Path,
    asset_name: str | None = None,
) -> tuple[Path | None, Path, dict]:
    """Export a SplatImpostor Root hierarchy as ``<name>.splimp`` (+ optional ``<name>.glb``).

    If no ``spim_role='retained_mesh'`` child exists (full-mesh ``SOLID_ASSET``),
    skips `.glb` export cleanly and records ``"retained_mesh_asset": null``.
    """
    if not root_obj.get("spim_is_root", False):
        raise ValueError(f"Object '{root_obj.name}' is not a SplatImpostor Root empty")

    retained_obj = next(
        (c for c in root_obj.children if c.get("spim_role") == "retained_mesh" and c.type == "MESH"),
        None,
    )
    splat_objs = sorted(
        [
            c
            for c in root_obj.children
            if c.get("spim_role") == "splat_lod" and c.type == "POINTCLOUD"
        ],
        key=lambda o: int(o.get("spim_lod_level", 99)),
    )
    if not splat_objs:
        raise ValueError(f"Root '{root_obj.name}' has no child Gaussian Splat PointCloud LODs")

    resolved_name = _sanitize_asset_name(asset_name if asset_name else root_obj.name)
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    splimp_path = (out_dir / f"{resolved_name}.splimp").resolve()
    if splimp_path.parent != out_dir:
        raise ValueError("Resolved export path escaped the output directory")

    unit_scale = float(scene.unit_settings.scale_length)
    glb_path: Path | None = None
    retained_asset: str | None = None
    if retained_obj is not None:
        glb_path = (out_dir / f"{resolved_name}.glb").resolve()
        if glb_path.parent != out_dir:
            raise ValueError("Resolved GLB export path escaped the output directory")
        _export_retained_glb(scene, view_layer, retained_obj, glb_path, unit_scale)
        retained_asset = f"{resolved_name}.glb"

    clouds = [
        _scale_cloud_for_unit_length(read_splat_cloud_from_pointcloud(obj), unit_scale)
        for obj in splat_objs
    ]
    lod_arrays = []
    for idx, cloud in enumerate(clouds):
        is_coarsest = idx == len(clouds) - 1
        next_count = None if is_coarsest else clouds[idx + 1].count
        lod_arrays.append(
            pack_splat_cloud_to_splimp(
                cloud,
                is_coarsest=is_coarsest,
                next_lod_count=next_count,
            )
        )

    raw_dists = [
        float(root_obj.get("lod_d1", 5.0)) * unit_scale,
        float(root_obj.get("lod_d2", 12.0)) * unit_scale,
        float(root_obj.get("lod_d3", 24.0)) * unit_scale,
    ]
    preview_distances = [
        raw_dists[i] if i < len(raw_dists) else raw_dists[-1] * (1.8 ** (i - len(raw_dists) + 1))
        for i in range(len(lod_arrays))
    ]
    manifest = build_splimp_manifest(
        retained_mesh_asset=retained_asset,
        lod_arrays=lod_arrays,
        preview_distances_m=preview_distances,
    )
    write_splimp(splimp_path, manifest, lod_arrays)
    return glb_path, splimp_path, manifest


def _resolve_export_dir(raw_dir: str) -> Path:
    stripped = raw_dir.strip()
    if not stripped:
        raise ValueError("Set an Export Folder before exporting the engine bundle")
    if stripped.startswith("//") and not bpy.data.filepath:
        return Path(tempfile.gettempdir()) / "splat_impostor_export"
    return Path(bpy.path.abspath(stripped))


class SPLAT_IMPOSTOR_OT_export_bundle(bpy.types.Operator):
    bl_idname = "splat_impostor.export_bundle"
    bl_label = "Export Engine Bundle (.glb + .splimp)"
    bl_description = "Export splat LODs as .splimp and optional retained mesh as .glb"

    def execute(self, context):
        settings = context.scene.splat_impostor_settings
        root = context.active_object
        if root is None or not root.get("spim_is_root", False):
            target = settings.target_object
            if target is not None:
                root = bpy.data.objects.get(f"{target.name}_Splat_Root")
        if root is None or not root.get("spim_is_root", False):
            self.report({"ERROR"}, "Select a SplatImpostor Root empty or generate LODs first")
            return {"CANCELLED"}

        try:
            out_dir = _resolve_export_dir(settings.export_directory)
            glb_path, splimp_path, _manifest = export_engine_bundle(
                scene=context.scene,
                view_layer=context.view_layer,
                root_obj=root,
                output_dir=out_dir,
                asset_name=settings.export_asset_name or None,
            )
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        if glb_path is not None:
            self.report({"INFO"}, f"Exported {glb_path.name} + {splimp_path.name}")
        else:
            self.report({"INFO"}, f"Exported {splimp_path.name} (full-mesh, no retained .glb)")
        return {"FINISHED"}
