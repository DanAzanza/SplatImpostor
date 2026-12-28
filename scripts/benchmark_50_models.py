"""Reproducible 50-model real-world stress test on FabLibrary / Megascans assets.

Runs inside headless Blender 5.3+:
  blender --background --factory-startup --python scripts/benchmark_50_models.py -- ^
    --fab-dir "<path-to-FabLibrary>" --limit 50 --out-dir artifacts/benchmark_50
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import platform
import re
import statistics
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import bpy
import numpy as np
from mathutils import Vector

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from splat_impostor.blender.export_op import export_engine_bundle  # noqa: E402
from splat_impostor.blender.operator import generate_splat_impostor_for_object  # noqa: E402
from splat_impostor.core import (  # noqa: E402
    AssetPreset,
    SplatConfig,
    compose_contact_sheet,
    evaluate_visual_qa,
    read_splimp,
)

SPLAT_BUDGETS = (2000, 600, 180)
FOLIAGE_TARGET_COUNT = 6
_LOD_SKIP_RE = re.compile(r"_lod[1-9]\d*$", re.IGNORECASE)
_UUID_SUFFIX_RE = re.compile(r"-[0-9a-f]{8}$", re.IGNORECASE)


@dataclass(frozen=True)
class FabAssetEntry:
    asset_key: str
    asset_id: str
    pack_name: str
    fbx_path: Path
    fbx_size_bytes: int
    preset: AssetPreset


def _resolve_path(raw: str) -> Path:
    path = Path(raw)
    return path.resolve() if path.is_absolute() else (REPO_ROOT / path).resolve()


def _parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="50-model real-world FabLibrary stress test")
    parser.add_argument("--fab-dir", type=str, required=True, help="Path to FabLibrary root")
    parser.add_argument("--limit", type=int, default=50, help="Number of models to test")
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "artifacts" / "benchmark_50"))
    parser.add_argument(
        "--mosaic-path",
        type=str,
        default=str(REPO_ROOT / "docs" / "images" / "benchmark_50_mosaic.png"),
    )
    parser.add_argument("--resolution", type=int, default=384, help="Square render resolution")
    parser.add_argument("--samples", type=int, default=24, help="EEVEE TAA render samples")
    parser.add_argument("--max-fbx-mb", type=float, default=5.0, help="Skip FBXs larger than this")
    return parser.parse_args(argv)


def _clean_pack_name(dir_name: str) -> str:
    return _UUID_SUFFIX_RE.sub("", dir_name).strip()


def _find_texture(asset_dir: Path, keywords: tuple[str, ...]) -> Path | None:
    for p in sorted(asset_dir.iterdir()):
        if not p.is_file() or p.suffix.lower() not in (".jpg", ".jpeg", ".png", ".tga"):
            continue
        low = p.name.lower()
        if "billboard" in low:
            continue
        if any(kw in low for kw in keywords):
            return p
    return None


def _pick_quantiles(items: list[FabAssetEntry], count: int) -> list[FabAssetEntry]:
    if count <= 0 or not items:
        return []
    if len(items) <= count:
        return list(items)
    ordered = sorted(items, key=lambda e: (e.fbx_size_bytes, e.asset_key))
    if count == 1:
        return [ordered[len(ordered) // 2]]
    picked: list[FabAssetEntry] = []
    used: set[int] = set()
    span = len(ordered) - 1
    for i in range(count):
        idx = int(round(i * span / (count - 1)))
        while idx in used and idx + 1 < len(ordered):
            idx += 1
        while idx in used and idx - 1 >= 0:
            idx -= 1
        used.add(idx)
        picked.append(ordered[idx])
    return picked


def discover_fab_assets(
    fab_dir: Path,
    limit: int,
    max_fbx_mb: float,
) -> list[FabAssetEntry]:
    """Deterministically select stratified unique assets across packs and presets."""
    if not fab_dir.is_dir():
        raise FileNotFoundError(f"FabLibrary directory not found: {fab_dir}")

    max_bytes = int(max_fbx_mb * 1024.0 * 1024.0)
    pack_dirs = sorted(p for p in fab_dir.iterdir() if p.is_dir())

    foliage_by_id: dict[str, list[FabAssetEntry]] = {}
    solid_by_pack: dict[str, list[FabAssetEntry]] = {}
    seen_solid_ids: set[str] = set()

    for pack_dir in pack_dirs:
        pack_name = _clean_pack_name(pack_dir.name)
        fbx_files = sorted(pack_dir.rglob("*.fbx"))
        dir_to_fbxs: dict[Path, list[Path]] = {}
        for fbx in fbx_files:
            stem = fbx.stem
            low_stem = stem.lower()
            if "billboard" in low_stem or _LOD_SKIP_RE.search(stem):
                continue
            if fbx.stat().st_size > max_bytes or fbx.stat().st_size == 0:
                continue
            dir_to_fbxs.setdefault(fbx.parent, []).append(fbx)

        for asset_dir, candidates in sorted(dir_to_fbxs.items()):
            asset_id = asset_dir.name
            has_opacity = _find_texture(asset_dir, ("opacity",)) is not None

            if has_opacity:
                var_candidates = [p for p in candidates if "_var" in p.stem.lower()]
                chosen_list = var_candidates if var_candidates else candidates
                if asset_id in foliage_by_id:
                    continue
                entries: list[FabAssetEntry] = []
                for fbx in sorted(chosen_list):
                    key = re.sub(r"_LOD0$", "", fbx.stem, flags=re.IGNORECASE)
                    entries.append(
                        FabAssetEntry(
                            asset_key=key,
                            asset_id=asset_id,
                            pack_name=pack_name,
                            fbx_path=fbx,
                            fbx_size_bytes=fbx.stat().st_size,
                            preset=AssetPreset.FOLIAGE_HYBRID,
                        )
                    )
                if entries:
                    foliage_by_id[asset_id] = entries
                continue

            if asset_id in seen_solid_ids:
                continue
            preferred = next(
                (p for p in candidates if p.stem.lower() == asset_id.lower()),
                next(
                    (p for p in candidates if p.stem.lower().endswith("_lod0")),
                    candidates[0],
                ),
            )
            seen_solid_ids.add(asset_id)
            solid_by_pack.setdefault(pack_name, []).append(
                FabAssetEntry(
                    asset_key=asset_id,
                    asset_id=asset_id,
                    pack_name=pack_name,
                    fbx_path=preferred,
                    fbx_size_bytes=preferred.stat().st_size,
                    preset=AssetPreset.SOLID_ASSET,
                )
            )

    # Interleave distinct foliage variants across foliage asset IDs
    foliage_target = min(FOLIAGE_TARGET_COUNT, max(0, limit // 8))
    foliage_selected: list[FabAssetEntry] = []
    if foliage_by_id and foliage_target > 0:
        foliage_ids = sorted(foliage_by_id.keys())
        per_id_picks: list[list[FabAssetEntry]] = []
        base_q = max(1, (foliage_target + len(foliage_ids) - 1) // len(foliage_ids))
        for fid in foliage_ids:
            per_id_picks.append(_pick_quantiles(foliage_by_id[fid], base_q))
        round_idx = 0
        while len(foliage_selected) < foliage_target:
            added = False
            for picks in per_id_picks:
                if round_idx < len(picks) and len(foliage_selected) < foliage_target:
                    foliage_selected.append(picks[round_idx])
                    added = True
            if not added:
                break
            round_idx += 1

    solid_target = max(0, limit - len(foliage_selected))
    pack_names = sorted(k for k, v in solid_by_pack.items() if v)
    solid_selected: list[FabAssetEntry] = []
    if pack_names and solid_target > 0:
        quotas: dict[str, int] = {name: 0 for name in pack_names}
        remaining = solid_target
        while remaining > 0:
            progressed = False
            # Favor the largest pack on remainder tie-breaks
            order = sorted(
                pack_names,
                key=lambda n: (quotas[n], -len(solid_by_pack[n]), n),
            )
            for name in order:
                if remaining <= 0:
                    break
                if quotas[name] < len(solid_by_pack[name]):
                    quotas[name] += 1
                    remaining -= 1
                    progressed = True
            if not progressed:
                break
        for name in pack_names:
            solid_selected.extend(_pick_quantiles(solid_by_pack[name], quotas[name]))

    return solid_selected + foliage_selected


def _clear_scene_and_orphans(scene: bpy.types.Scene) -> None:
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for pool in (
        bpy.data.meshes,
        bpy.data.pointclouds,
        bpy.data.materials,
        bpy.data.images,
        bpy.data.lights,
        bpy.data.cameras,
    ):
        for db in list(pool):
            try:
                pool.remove(db)
            except (ReferenceError, RuntimeError):
                pass
    if scene.world is None:
        scene.world = bpy.data.worlds.new("Bench50World")


def _configure_eevee(scene: bpy.types.Scene, resolution: int, samples: int) -> None:
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = resolution
    scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "Standard"
    scene.eevee.taa_render_samples = samples


def _set_world_strength(scene: bpy.types.Scene, strength: float) -> None:
    if scene.world.node_tree is None:
        scene.world.use_nodes = True
    world_bg = scene.world.node_tree.nodes.get("Background")
    if world_bg is None:
        world_bg = scene.world.node_tree.nodes.new("ShaderNodeBackground")
    world_bg.inputs["Color"].default_value = (0.62, 0.74, 0.90, 1.0)
    world_bg.inputs["Strength"].default_value = strength


def _create_sun(scene: bpy.types.Scene, name: str, energy: float) -> bpy.types.Object:
    sun = bpy.data.objects.new(name, bpy.data.lights.new(name, type="SUN"))
    sun.data.energy = energy
    sun.data.color = (1.0, 0.97, 0.92)
    scene.collection.objects.link(sun)
    return sun


def _point_at(obj: bpy.types.Object, target: Vector) -> None:
    obj.rotation_euler = (target - obj.location).to_track_quat("-Z", "Y").to_euler()


def _load_rgba_topdown(png_path: Path) -> np.ndarray:
    img = bpy.data.images.load(str(png_path))
    try:
        w, h = int(img.size[0]), int(img.size[1])
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        return buf.reshape((h, w, 4))[::-1].copy()
    finally:
        try:
            img.buffers_free()
        except (AttributeError, RuntimeError):
            pass
        bpy.data.images.remove(img)


def _save_rgba_topdown(rgba: np.ndarray, png_path: Path) -> None:
    h, w, _ = rgba.shape
    png_path.parent.mkdir(parents=True, exist_ok=True)
    img = bpy.data.images.new(png_path.stem, width=w, height=h, alpha=True)
    try:
        img.colorspace_settings.name = "sRGB"
        flipped = np.ascontiguousarray(np.clip(rgba[::-1], 0.0, 1.0), dtype=np.float32)
        img.pixels.foreach_set(flipped.ravel())
        img.filepath_raw = str(png_path)
        img.file_format = "PNG"
        img.save()
    finally:
        bpy.data.images.remove(img)


def _wire_megascans_textures(mesh_obj: bpy.types.Object, asset_dir: Path) -> int:
    """Wire sibling Megascans PBR textures onto material slots; return total KB."""
    alb_path = _find_texture(asset_dir, ("basecolor", "albedo"))
    op_path = _find_texture(asset_dir, ("opacity",))
    rough_path = _find_texture(asset_dir, ("roughness",))
    norm_path = _find_texture(asset_dir, ("normal",))
    total_bytes = sum(p.stat().st_size for p in (alb_path, op_path, rough_path, norm_path) if p)

    def _load_img(path: Path, colorspace: str) -> bpy.types.Image:
        img = bpy.data.images.load(str(path), check_existing=True)
        img.colorspace_settings.name = colorspace
        return img

    for slot in mesh_obj.material_slots:
        mat = slot.material
        if mat is None or mat.node_tree is None:
            continue
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf is None:
            continue
        if alb_path is not None:
            n_alb = nt.nodes.new("ShaderNodeTexImage")
            n_alb.image = _load_img(alb_path, "sRGB")
            nt.links.new(n_alb.outputs["Color"], bsdf.inputs["Base Color"])
        if op_path is not None:
            n_op = nt.nodes.new("ShaderNodeTexImage")
            op_img = _load_img(op_path, "Non-Color")
            n_op.image = op_img
            w_op, h_op = int(op_img.size[0]), int(op_img.size[1])
            op_buf = np.empty(w_op * h_op * 4, dtype=np.float32)
            try:
                op_img.pixels.foreach_get(op_buf)
            finally:
                try:
                    op_img.buffers_free()
                except (AttributeError, RuntimeError):
                    pass
            op_means = op_buf.reshape((h_op, w_op, 4)).mean(axis=(0, 1))
            if float(op_means[0]) > 3.0 * max(float(op_means[1]), float(op_means[2]), 1e-6):
                n_sep = nt.nodes.new("ShaderNodeSeparateColor")
                nt.links.new(n_op.outputs["Color"], n_sep.inputs["Color"])
                nt.links.new(n_sep.outputs["Red"], bsdf.inputs["Alpha"])
            else:
                nt.links.new(n_op.outputs["Color"], bsdf.inputs["Alpha"])
            mat.surface_render_method = "DITHERED"
        if rough_path is not None:
            n_r = nt.nodes.new("ShaderNodeTexImage")
            n_r.image = _load_img(rough_path, "Non-Color")
            nt.links.new(n_r.outputs["Color"], bsdf.inputs["Roughness"])
        if norm_path is not None:
            n_nrm = nt.nodes.new("ShaderNodeTexImage")
            n_nrm.image = _load_img(norm_path, "Non-Color")
            n_map = nt.nodes.new("ShaderNodeNormalMap")
            nt.links.new(n_nrm.outputs["Color"], n_map.inputs["Color"])
            nt.links.new(n_map.outputs["Normal"], bsdf.inputs["Normal"])

    return int(round(total_bytes / 1024.0))


def _export_geo_only_glb_kb(
    view_layer: bpy.types.ViewLayer,
    obj: bpy.types.Object,
    tmp_path: Path,
) -> float:
    prev_active = view_layer.objects.active
    prev_sel = list(view_layer.objects.selected)
    for o in list(view_layer.objects.selected):
        o.select_set(False)
    obj.hide_viewport = False
    obj.hide_set(False)
    obj.select_set(True)
    view_layer.objects.active = obj
    view_layer.update()
    try:
        bpy.ops.export_scene.gltf(
            filepath=str(tmp_path),
            export_format="GLB",
            use_selection=True,
            use_active_scene=True,
            export_yup=True,
            export_apply=True,
            export_materials="NONE",
        )
        return round(tmp_path.stat().st_size / 1024.0, 2)
    finally:
        for o in list(view_layer.objects.selected):
            try:
                o.select_set(False)
            except (ReferenceError, AttributeError):
                pass
        for o in prev_sel:
            try:
                o.select_set(True)
            except (ReferenceError, AttributeError):
                pass
        try:
            view_layer.objects.active = prev_active
        except (ReferenceError, AttributeError):
            pass


def _mute_drivers_and_show_only(
    all_objs: list[bpy.types.Object],
    visible_set: set[bpy.types.Object],
) -> None:
    for o in all_objs:
        if o.animation_data is not None:
            for fc in o.animation_data.drivers:
                fc.mute = True
        hide = o not in visible_set
        o.hide_viewport = hide
        o.hide_render = hide


def _combined_bbox_world(
    objs: list[bpy.types.Object],
) -> tuple[Vector, Vector, Vector, Vector, float]:
    mins: list[Vector] = []
    maxs: list[Vector] = []
    for obj in objs:
        corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
        mins.append(Vector((min(v.x for v in corners), min(v.y for v in corners), min(v.z for v in corners))))
        maxs.append(Vector((max(v.x for v in corners), max(v.y for v in corners), max(v.z for v in corners))))
    bmin = Vector((min(v.x for v in mins), min(v.y for v in mins), min(v.z for v in mins)))
    bmax = Vector((max(v.x for v in maxs), max(v.y for v in maxs), max(v.z for v in maxs)))
    extent = bmax - bmin
    center = (bmin + bmax) * 0.5
    radius = max(extent.length * 0.5, 0.05)
    return bmin, bmax, center, extent, radius


def _compute_psnr(ref_rgba: np.ndarray, cand_rgba: np.ndarray) -> float:
    m_ref = ref_rgba[..., 3] > 0.25
    m_cand = cand_rgba[..., 3] > 0.25
    union = m_ref | m_cand
    if not np.any(union):
        return 99.0
    diff = ref_rgba[..., :3] - cand_rgba[..., :3]
    mse = float(np.mean((diff[union]) ** 2))
    return 99.0 if mse < 1e-10 else round(10.0 * math.log10(1.0 / mse), 2)


def _render_to_array(scene: bpy.types.Scene, png_path: Path) -> np.ndarray:
    scene.render.filepath = str(png_path)
    bpy.ops.render.render(write_still=True)
    return _load_rgba_topdown(png_path)


def _verify_splimp_roundtrip(
    splimp_path: Path,
    expected_counts: list[int],
) -> bool:
    rt_manifest, rt_arrays = read_splimp(splimp_path)
    if rt_manifest.get("schema") != "splat_impostor/1.0":
        raise ValueError(f"Unexpected schema: {rt_manifest.get('schema')}")
    if len(rt_arrays) != len(expected_counts):
        raise ValueError(f"LOD count mismatch: {len(rt_arrays)} vs {len(expected_counts)}")
    for idx, (arr, exp_n) in enumerate(zip(rt_arrays, expected_counts)):
        if len(arr) != exp_n:
            raise ValueError(f"LOD{idx + 1} count mismatch: {len(arr)} vs {exp_n}")
        if not bool(np.all(np.isfinite(arr["position"]))):
            raise ValueError(f"LOD{idx + 1} has non-finite positions")
        scales = arr["scale"].astype(np.float32)
        if not bool(np.all(np.isfinite(scales))) or bool(np.any(scales <= 0.0)):
            raise ValueError(f"LOD{idx + 1} has invalid scales")
        parents = arr["parent_index"]
        if idx < len(rt_arrays) - 1:
            if int(np.max(parents)) >= len(rt_arrays[idx + 1]):
                raise ValueError(f"LOD{idx + 1} parent_index out of bounds")
        else:
            if not bool(np.all(parents == 0xFFFF)):
                raise ValueError("Coarsest LOD parent_index must be 0xFFFF")
    return True


def _run_single_asset(
    entry: FabAssetEntry,
    out_dir: Path,
    resolution: int,
    samples: int,
) -> dict[str, Any]:
    scene = bpy.context.scene
    view_layer = bpy.context.view_layer
    _clear_scene_and_orphans(scene)
    _configure_eevee(scene, resolution, samples)

    bpy.ops.import_scene.fbx(filepath=str(entry.fbx_path))
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    if not meshes:
        raise ValueError(f"No mesh objects found in {entry.fbx_path}")
    mesh_obj = max(meshes, key=lambda o: len(o.data.polygons))
    mesh_count_in_fbx = len(meshes)
    for extra in meshes:
        if extra is not mesh_obj:
            bpy.data.objects.remove(extra, do_unlink=True)
    tex_disk_kb = _wire_megascans_textures(mesh_obj, entry.fbx_path.parent)

    config = SplatConfig.for_preset(entry.preset, lod_counts=SPLAT_BUDGETS)
    t0 = time.perf_counter()
    root_obj, pipe_res = generate_splat_impostor_for_object(
        scene=scene,
        view_layer=view_layer,
        source_obj=mesh_obj,
        config=config,
    )
    gen_time_s = round(time.perf_counter() - t0, 3)

    lod0_obj = next(
        c for c in root_obj.children if c.get("spim_role") == "splat_lod" and c.type == "MESH"
    )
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
    expected_counts = [cloud.count for cloud in pipe_res.lods]

    with tempfile.TemporaryDirectory(prefix="spim50_") as td:
        td_path = Path(td)
        _glb_path, splimp_path, _manifest = export_engine_bundle(
            scene, view_layer, root_obj, td_path, asset_name=entry.asset_key
        )
        splimp_kb = round(splimp_path.stat().st_size / 1024.0, 2)
        roundtrip_ok = _verify_splimp_roundtrip(splimp_path, expected_counts)
        lod0_geo_kb = _export_geo_only_glb_kb(view_layer, lod0_obj, td_path / "lod0_geo.glb")
        compression_ratio = round(lod0_geo_kb / max(splimp_kb, 1e-6), 2)

        # Render setup
        _set_world_strength(scene, 0.35)
        sun = _create_sun(scene, "Bench50Sun", 3.2)
        sun.rotation_euler = (math.radians(52.0), math.radians(-22.0), math.radians(-35.0))

        cam = bpy.data.objects.new("Bench50Cam", bpy.data.cameras.new("Bench50Cam"))
        scene.collection.objects.link(cam)
        scene.camera = cam
        cam.data.lens = 35.0
        view_layer.update()

        base_objs = [lod0_obj] + ([retained_obj] if retained_obj is not None else [])
        _bmin, _bmax, center, extent, radius = _combined_bbox_world(base_objs)
        cam.data.clip_start = max(0.01, radius * 0.01)
        cam.data.clip_end = max(500.0, radius * 60.0)
        dist = radius / math.tan(math.radians(20.0)) * 1.15

        if extent.y > extent.x * 1.25:
            side_dir = Vector((1.0, 0.0, 0.0))
        else:
            side_dir = Vector((0.0, -1.0, 0.0))

        all_vis = [lod0_obj, *splat_objs] + ([retained_obj] if retained_obj is not None else [])
        ret_set = {retained_obj} if retained_obj is not None else set()

        # Side renders (LOD0, LOD1, LOD2)
        cam.location = center + side_dir * dist + Vector((0.0, 0.0, radius * 0.14))
        _point_at(cam, center)
        view_layer.update()
        cam_right = (cam.matrix_world.to_3x3() @ Vector((1.0, 0.0, 0.0))).normalized()

        _mute_drivers_and_show_only(all_vis, {lod0_obj} | ret_set)
        side_lod0 = _render_to_array(scene, td_path / "side_lod0.png")
        _mute_drivers_and_show_only(all_vis, {splat_objs[0]} | ret_set)
        side_lod1 = _render_to_array(scene, td_path / "side_lod1.png")
        _mute_drivers_and_show_only(all_vis, {splat_objs[1]} | ret_set)
        side_lod2 = _render_to_array(scene, td_path / "side_lod2.png")

        # 60-degree top-down renders (LOD0, LOD1)
        elev = math.radians(60.0)
        cam.location = center + side_dir * (dist * math.cos(elev)) + Vector((0.0, 0.0, dist * math.sin(elev)))
        _point_at(cam, center)
        view_layer.update()
        _mute_drivers_and_show_only(all_vis, {lod0_obj} | ret_set)
        top_lod0 = _render_to_array(scene, td_path / "top_lod0.png")
        _mute_drivers_and_show_only(all_vis, {splat_objs[0]} | ret_set)
        top_lod1 = _render_to_array(scene, td_path / "top_lod1.png")

        # Directional relighting (LOD1 only, world=0, camera-relative left/right Sun)
        cam.location = center + side_dir * dist + Vector((0.0, 0.0, radius * 0.14))
        _point_at(cam, center)
        view_layer.update()
        _set_world_strength(scene, 0.0)
        sun.data.energy = 5.0
        _mute_drivers_and_show_only(all_vis, {splat_objs[0]})

        sun.rotation_euler = (cam_right * 1.0 + Vector((0.0, 0.0, -0.22))).to_track_quat("-Z", "Y").to_euler()
        relight_left = _render_to_array(scene, td_path / "relight_left.png")

        sun.rotation_euler = (-cam_right * 1.0 + Vector((0.0, 0.0, -0.22))).to_track_quat("-Z", "Y").to_euler()
        relight_right = _render_to_array(scene, td_path / "relight_right.png")

    max_floater_pct = max((t.floater_pct for t in pipe_res.telemetry), default=0.0)
    qa = evaluate_visual_qa(
        side_lod0=side_lod0,
        side_lod1=side_lod1,
        side_lod2=side_lod2,
        top_lod0=top_lod0,
        top_lod1=top_lod1,
        relight_left=relight_left,
        relight_right=relight_right,
        max_floater_pct=max_floater_pct,
    )
    psnr_lod1 = _compute_psnr(side_lod0, side_lod1)
    psnr_lod2 = _compute_psnr(side_lod0, side_lod2)
    relight_min_ratio = round(min(qa.relight_sun_left_ratio, qa.relight_sun_right_ratio), 3)

    renders_dir = out_dir / "renders"
    _save_rgba_topdown(side_lod0, renders_dir / f"{entry.asset_key}_lod0.png")
    _save_rgba_topdown(side_lod1, renders_dir / f"{entry.asset_key}_lod1.png")

    bbox_dev_lod1 = round(pipe_res.telemetry[0].bbox_deviation_pct, 2) if pipe_res.telemetry else 0.0
    bbox_dev_lod2 = round(pipe_res.telemetry[1].bbox_deviation_pct, 2) if len(pipe_res.telemetry) > 1 else 0.0

    return {
        "asset_key": entry.asset_key,
        "asset_id": entry.asset_id,
        "pack_name": entry.pack_name,
        "preset": entry.preset.value,
        "fbx_kb": round(entry.fbx_size_bytes / 1024.0, 1),
        "tex_disk_kb": tex_disk_kb,
        "mesh_count_in_fbx": mesh_count_in_fbx,
        "status": "ok",
        "roundtrip_ok": roundtrip_ok,
        "source_tris": pipe_res.lod0_triangle_count,
        "bbox_diag_m": round(pipe_res.bbox_diagonal, 3),
        "splat_counts": expected_counts,
        "gen_time_s": gen_time_s,
        "lod0_geo_kb": lod0_geo_kb,
        "splimp_kb": splimp_kb,
        "compression_ratio": compression_ratio,
        "bbox_dev_lod1_pct": bbox_dev_lod1,
        "bbox_dev_lod2_pct": bbox_dev_lod2,
        "iou_lod1": round(qa.iou_side_lod0_lod1, 4),
        "iou_lod2": round(qa.iou_side_lod0_lod2, 4),
        "iou_topdown": round(qa.iou_topdown_lod0_lod1, 4),
        "psnr_lod1": psnr_lod1,
        "psnr_lod2": psnr_lod2,
        "luma_std_ratio": round(qa.contrast_luma_std_ratio_lod1, 4),
        "luma_delta_pct": round(qa.luma_delta_pct_lod1, 2),
        "relight_left_ratio": round(qa.relight_sun_left_ratio, 3),
        "relight_right_ratio": round(qa.relight_sun_right_ratio, 3),
        "relight_min_ratio": relight_min_ratio,
        "relight_coverage_left": round(qa.relight_coverage_left, 4),
        "relight_coverage_right": round(qa.relight_coverage_right, 4),
        "floater_pct": round(max_floater_pct, 3),
        "qa_passed": qa.passed(),
        "qa_checks": dict(qa.checks),
    }


def _stat_block(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "min": round(float(np.min(arr)), 3),
        "p10": round(float(np.percentile(arr, 10)), 3),
        "median": round(float(statistics.median(values)), 3),
        "mean": round(float(np.mean(arr)), 3),
        "p90": round(float(np.percentile(arr, 90)), 3),
        "max": round(float(np.max(arr)), 3),
    }


def _summarize_group(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"count": 0}
    return {
        "count": n,
        "mean_tris": round(float(np.mean([r["source_tris"] for r in rows])), 1),
        "median_gen_s": round(float(statistics.median([r["gen_time_s"] for r in rows])), 2),
        "median_compression": round(float(statistics.median([r["compression_ratio"] for r in rows])), 2),
        "median_iou_lod1": round(float(statistics.median([r["iou_lod1"] for r in rows])), 4),
        "median_iou_lod2": round(float(statistics.median([r["iou_lod2"] for r in rows])), 4),
        "median_iou_topdown": round(float(statistics.median([r["iou_topdown"] for r in rows])), 4),
        "median_psnr_lod1": round(float(statistics.median([r["psnr_lod1"] for r in rows])), 2),
        "median_psnr_lod2": round(float(statistics.median([r["psnr_lod2"] for r in rows])), 2),
        "median_luma_delta_pct": round(float(statistics.median([r["luma_delta_pct"] for r in rows])), 2),
        "median_luma_std_ratio": round(float(statistics.median([r["luma_std_ratio"] for r in rows])), 3),
        "relight_pass_rate": round(
            sum(1 for r in rows if r["relight_min_ratio"] >= 1.25) / n * 100.0, 1
        ),
        "zero_floater_rate": round(
            sum(1 for r in rows if r["floater_pct"] == 0.0) / n * 100.0, 1
        ),
        "iou1_pass_rate": round(
            sum(1 for r in rows if r["iou_lod1"] >= 0.78) / n * 100.0, 1
        ),
        "iou2_pass_rate": round(
            sum(1 for r in rows if r["iou_lod2"] >= 0.68) / n * 100.0, 1
        ),
        "qa_pass_rate": round(sum(1 for r in rows if r["qa_passed"]) / n * 100.0, 1),
    }


def _build_mosaic(ok_rows: list[dict[str, Any]], out_dir: Path, mosaic_path: Path) -> int:
    """Compose a 4x4 grid of side-by-side [LOD0 | LOD1] pairs across packs & presets."""
    if not ok_rows:
        return 0
    renders_dir = out_dir / "renders"
    solid_by_pack: dict[str, list[dict[str, Any]]] = {}
    foliage_rows: list[dict[str, Any]] = []
    for row in ok_rows:
        if row["preset"] == AssetPreset.FOLIAGE_HYBRID.value:
            foliage_rows.append(row)
        else:
            solid_by_pack.setdefault(row["pack_name"], []).append(row)

    selected: list[dict[str, Any]] = []
    used_keys: set[str] = set()
    # Select up to 3 foliage + balanced spread across solid packs, up to 16 total
    foliage_pick = sorted(foliage_rows, key=lambda r: r["psnr_lod1"], reverse=True)[:3]
    pack_names = sorted(solid_by_pack.keys())
    solid_target = 16 - len(foliage_pick)
    quotas = {name: 0 for name in pack_names}
    rem = solid_target
    while rem > 0 and pack_names:
        progressed = False
        for name in sorted(pack_names, key=lambda n: (quotas[n], -len(solid_by_pack[n]), n)):
            if rem <= 0:
                break
            if quotas[name] < len(solid_by_pack[name]):
                quotas[name] += 1
                rem -= 1
                progressed = True
        if not progressed:
            break

    for name in pack_names:
        candidates = sorted(solid_by_pack[name], key=lambda r: r["psnr_lod1"])
        q = quotas[name]
        if q <= 0:
            continue
        if len(candidates) <= q:
            picks = candidates
        elif q == 1:
            picks = [candidates[len(candidates) // 2]]
        else:
            span = len(candidates) - 1
            picks = [candidates[int(round(i * span / (q - 1)))] for i in range(q)]
        for p in picks:
            if p["asset_key"] not in used_keys:
                selected.append(p)
                used_keys.add(p["asset_key"])
    for p in foliage_pick:
        if p["asset_key"] not in used_keys and len(selected) < 16:
            selected.append(p)
            used_keys.add(p["asset_key"])

    # Fill any remaining slot up to 16
    for r in ok_rows:
        if len(selected) >= 16:
            break
        if r["asset_key"] not in used_keys:
            selected.append(r)
            used_keys.add(r["asset_key"])

    tiles: list[tuple[str, np.ndarray]] = []
    for row in selected:
        p0 = renders_dir / f"{row['asset_key']}_lod0.png"
        p1 = renders_dir / f"{row['asset_key']}_lod1.png"
        if not p0.exists() or not p1.exists():
            continue
        img0 = _load_rgba_topdown(p0)
        img1 = _load_rgba_topdown(p1)
        # 2x box downsample to crisp compact halves
        h = (img0.shape[0] // 2) * 2
        w = (img0.shape[1] // 2) * 2
        s0 = img0[:h, :w].reshape(h // 2, 2, w // 2, 2, 4).mean(axis=(1, 3))
        s1 = img1[:h, :w].reshape(h // 2, 2, w // 2, 2, 4).mean(axis=(1, 3))
        divider = np.empty((h // 2, 2, 4), dtype=np.float32)
        divider[:, :] = np.array([0.28, 0.32, 0.38, 1.0], dtype=np.float32)
        pair = np.concatenate([s0, divider, s1], axis=1)
        key = row["asset_key"]
        if "_Var" in key:
            prefix, var_part = key.split("_Var", 1)
            short_id = f"{prefix[:4]}_V{var_part[:3]}"
        else:
            short_id = key[:10]
        label = f"{short_id} {row['psnr_lod1']:.1f}DB"
        tiles.append((label, pair))

    if not tiles:
        return 0
    sheet = compose_contact_sheet(tiles, cols=4, pad=8, header_h=28)
    _save_rgba_topdown(sheet, mosaic_path)
    return len(tiles)


def main() -> int:
    args = _parse_args()
    fab_dir = Path(args.fab_dir).expanduser().resolve()
    out_dir = _resolve_path(args.out_dir)
    mosaic_path = _resolve_path(args.mosaic_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    entries = discover_fab_assets(fab_dir, limit=args.limit, max_fbx_mb=args.max_fbx_mb)
    print(f"Discovered {len(entries)} stratified unique assets from {fab_dir}")
    pack_counts: dict[str, int] = {}
    preset_counts: dict[str, int] = {}
    for e in entries:
        pack_counts[e.pack_name] = pack_counts.get(e.pack_name, 0) + 1
        preset_counts[e.preset.value] = preset_counts.get(e.preset.value, 0) + 1
    print(f"  Packs: {pack_counts} | Presets: {preset_counts}")

    t_start = time.perf_counter()
    rows: list[dict[str, Any]] = []
    for idx, entry in enumerate(entries, start=1):
        try:
            row = _run_single_asset(entry, out_dir, args.resolution, args.samples)
            rows.append(row)
            print(
                f"[{idx:02d}/{len(entries):02d}] {entry.asset_key:<18} "
                f"({entry.preset.value[:5]}) | {row['source_tris']:>6} tris | "
                f"{row['bbox_diag_m']:>5.2f}m | {row['gen_time_s']:>5.2f}s | "
                f"IoU1={row['iou_lod1']:.3f} | PSNR1={row['psnr_lod1']:>5.2f}dB | "
                f"LD={row['luma_delta_pct']:>5.1f}% | RL={row['relight_min_ratio']:>4.2f}x | "
                f"RT={'OK' if row['roundtrip_ok'] else 'FAIL'}",
                flush=True,
            )
        except Exception as exc:
            err_row = {
                "asset_key": entry.asset_key,
                "asset_id": entry.asset_id,
                "pack_name": entry.pack_name,
                "preset": entry.preset.value,
                "fbx_kb": round(entry.fbx_size_bytes / 1024.0, 1),
                "status": "error",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            }
            rows.append(err_row)
            print(
                f"[{idx:02d}/{len(entries):02d}] {entry.asset_key:<18} ERROR: {err_row['error']}",
                flush=True,
            )

    total_s = round(time.perf_counter() - t_start, 2)
    ok_rows = [r for r in rows if r["status"] == "ok"]
    fail_rows = [r for r in rows if r["status"] != "ok"]
    metric_keys = [
        "source_tris",
        "bbox_diag_m",
        "gen_time_s",
        "lod0_geo_kb",
        "splimp_kb",
        "compression_ratio",
        "bbox_dev_lod1_pct",
        "bbox_dev_lod2_pct",
        "iou_lod1",
        "iou_lod2",
        "iou_topdown",
        "psnr_lod1",
        "psnr_lod2",
        "luma_std_ratio",
        "luma_delta_pct",
        "relight_min_ratio",
        "floater_pct",
    ]
    aggregate = {k: _stat_block([float(r[k]) for r in ok_rows]) for k in metric_keys}
    n_ok = len(ok_rows)
    pass_rates = {
        "roundtrip_ok_pct": round(sum(1 for r in ok_rows if r["roundtrip_ok"]) / max(n_ok, 1) * 100.0, 1),
        "iou_lod1_ge_078_pct": round(sum(1 for r in ok_rows if r["iou_lod1"] >= 0.78) / max(n_ok, 1) * 100.0, 1),
        "iou_lod2_ge_068_pct": round(sum(1 for r in ok_rows if r["iou_lod2"] >= 0.68) / max(n_ok, 1) * 100.0, 1),
        "iou_topdown_ge_075_pct": round(sum(1 for r in ok_rows if r["iou_topdown"] >= 0.75) / max(n_ok, 1) * 100.0, 1),
        "luma_std_ge_055_pct": round(sum(1 for r in ok_rows if r["luma_std_ratio"] >= 0.55) / max(n_ok, 1) * 100.0, 1),
        "luma_delta_le_15_pct": round(sum(1 for r in ok_rows if r["luma_delta_pct"] <= 15.0) / max(n_ok, 1) * 100.0, 1),
        "relight_ge_125_pct": round(sum(1 for r in ok_rows if r["relight_min_ratio"] >= 1.25) / max(n_ok, 1) * 100.0, 1),
        "zero_floater_pct": round(sum(1 for r in ok_rows if r["floater_pct"] == 0.0) / max(n_ok, 1) * 100.0, 1),
        "all_qa_gates_pct": round(sum(1 for r in ok_rows if r["qa_passed"]) / max(n_ok, 1) * 100.0, 1),
    }

    by_pack = {
        pack: _summarize_group([r for r in ok_rows if r["pack_name"] == pack])
        for pack in sorted({r["pack_name"] for r in ok_rows})
    }
    by_preset = {
        preset: _summarize_group([r for r in ok_rows if r["preset"] == preset])
        for preset in sorted({r["preset"] for r in ok_rows})
    }

    sorted_by_psnr = sorted(ok_rows, key=lambda r: r["psnr_lod1"], reverse=True)
    brief = lambda r: {  # noqa: E731
        "asset_key": r["asset_key"],
        "pack_name": r["pack_name"],
        "preset": r["preset"],
        "source_tris": r["source_tris"],
        "bbox_diag_m": r["bbox_diag_m"],
        "iou_lod1": r["iou_lod1"],
        "iou_lod2": r["iou_lod2"],
        "psnr_lod1": r["psnr_lod1"],
        "psnr_lod2": r["psnr_lod2"],
        "luma_delta_pct": r["luma_delta_pct"],
        "relight_min_ratio": r["relight_min_ratio"],
        "floater_pct": r["floater_pct"],
    }

    mosaic_tiles = _build_mosaic(ok_rows, out_dir, mosaic_path)
    summary = {
        "meta": {
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "blender_version": bpy.app.version_string,
            "platform": platform.platform(),
            "resolution": args.resolution,
            "samples": args.samples,
            "max_fbx_mb": args.max_fbx_mb,
            "lod_budgets": list(SPLAT_BUDGETS),
            "total_selected": len(entries),
            "succeeded": len(ok_rows),
            "failed": len(fail_rows),
            "roundtrip_passed": sum(1 for r in ok_rows if r["roundtrip_ok"]),
            "total_runtime_s": total_s,
            "mosaic_path": str(mosaic_path),
            "mosaic_tiles": mosaic_tiles,
        },
        "pass_rates": pass_rates,
        "aggregate": aggregate,
        "by_pack": by_pack,
        "by_preset": by_preset,
        "top_5_by_psnr_lod1": [brief(r) for r in sorted_by_psnr[:5]],
        "bottom_5_by_psnr_lod1": [brief(r) for r in sorted_by_psnr[-5:]],
        "models": rows,
    }

    summary_path = out_dir / "summary_50.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"\nDONE in {total_s:.1f}s | OK={len(ok_rows)}/{len(entries)} | "
        f"Roundtrip={summary['meta']['roundtrip_passed']}/{len(ok_rows)} | "
        f"Mosaic={mosaic_tiles} tiles -> {mosaic_path}"
    )
    print(f"Summary written to {summary_path}")
    return 0 if len(fail_rows) == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
