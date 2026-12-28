"""Screen-size LOD switch test (50% / 25% / 12.5%) in both EEVEE and Cycles.

Evaluates 3 real Megascans/FabLibrary assets across Medium (2k/600/180),
Hero (4k/1.2k/360), and Ultra (8k/2.4k/600) budgets at exact vertical
screen heights (1280x720) in both BLENDER_EEVEE (64 TAA samples) and
CYCLES (CPU, 32 samples, denoised, transparent_max_bounces=24).

Run headless via:
  blender --background --factory-startup --python scripts/test_screensize_lods.py -- ^
    --fab-dir "<path-to-FabLibrary>" --out-dir artifacts/screensize_qa
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import bpy
import numpy as np
from mathutils import Vector

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from splat_impostor.blender.operator import generate_splat_impostor_for_object  # noqa: E402
from splat_impostor.core import (  # noqa: E402
    AssetPreset,
    SplatConfig,
    compose_contact_sheet,
    compute_color_fidelity,
    compute_contrast_metrics,
    compute_mask_iou,
)

ASSET_SPECS: list[tuple[str, str, AssetPreset]] = [
    (
        "uiujbcxva",
        r"Junkyard-a984aac1\junkyard_high\uiujbcxva\uiujbcxva.fbx",
        AssetPreset.SOLID_ASSET,
    ),
    (
        "xiwcfassc",
        r"Junkyard-a984aac1\junkyard_high\xiwcfassc\xiwcfassc.fbx",
        AssetPreset.SOLID_ASSET,
    ),
    (
        "wk1ncbxja_VarA",
        r"African Slate Quarry-578d0ceb\south_african_slate_quarry_high\wk1ncbxja\wk1ncbxja_VarA_LOD0.fbx",
        AssetPreset.FOLIAGE_HYBRID,
    ),
]

SCREEN_FRACTIONS = (0.50, 0.25, 0.125)
BUDGET_SPECS: list[tuple[str, tuple[int, int, int], int]] = [
    ("medium", (2000, 600, 180), 16),
    ("hero", (4000, 1200, 360), 12),
    ("ultra", (8000, 2400, 600), 8),
]
EEVEE_SAMPLES = 64
CYCLES_SAMPLES = 32
CYCLES_TRANS_BOUNCES = 24


def _resolve_path(raw: str) -> Path:
    path = Path(raw)
    return path.resolve() if path.is_absolute() else (REPO_ROOT / path).resolve()


def _parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="EEVEE + Cycles screen-size LOD verification")
    parser.add_argument("--fab-dir", type=str, required=True, help="Path to FabLibrary root")
    parser.add_argument(
        "--out-dir", type=str, default=str(REPO_ROOT / "artifacts" / "screensize_qa")
    )
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    return parser.parse_args(argv)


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
        scene.world = bpy.data.worlds.new("ScreenSizeWorld")


def _configure_common(scene: bpy.types.Scene, width: int, height: int) -> None:
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "Standard"


def _set_engine(scene: bpy.types.Scene, engine: str, trans_bounces: int = CYCLES_TRANS_BOUNCES) -> None:
    scene.render.engine = engine
    if engine == "BLENDER_EEVEE":
        scene.eevee.taa_render_samples = EEVEE_SAMPLES
    else:
        scene.cycles.device = "CPU"
        scene.cycles.samples = CYCLES_SAMPLES
        scene.cycles.use_denoising = True
        scene.cycles.transparent_max_bounces = int(trans_bounces)


def _setup_lighting(scene: bpy.types.Scene) -> None:
    if scene.world.node_tree is None:
        scene.world.use_nodes = True
    world_bg = scene.world.node_tree.nodes.get("Background")
    if world_bg is None:
        world_bg = scene.world.node_tree.nodes.new("ShaderNodeBackground")
    world_bg.inputs["Color"].default_value = (0.62, 0.74, 0.90, 1.0)
    world_bg.inputs["Strength"].default_value = 0.35
    sun = bpy.data.objects.new("ScreenSizeSun", bpy.data.lights.new("ScreenSizeSun", type="SUN"))
    sun.data.energy = 3.2
    sun.data.color = (1.0, 0.97, 0.92)
    sun.rotation_euler = (math.radians(52.0), math.radians(-22.0), math.radians(-35.0))
    scene.collection.objects.link(sun)


def _wire_megascans_textures(mesh_obj: bpy.types.Object, asset_dir: Path) -> None:
    alb_path = _find_texture(asset_dir, ("basecolor", "albedo"))
    op_path = _find_texture(asset_dir, ("opacity",))
    rough_path = _find_texture(asset_dir, ("roughness",))
    norm_path = _find_texture(asset_dir, ("normal",))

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


def _bbox_world(objs: list[bpy.types.Object]) -> tuple[Vector, Vector, Vector, Vector]:
    mins: list[Vector] = []
    maxs: list[Vector] = []
    for obj in objs:
        corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
        mins.append(Vector((min(v.x for v in corners), min(v.y for v in corners), min(v.z for v in corners))))
        maxs.append(Vector((max(v.x for v in corners), max(v.y for v in corners), max(v.z for v in corners))))
    bmin = Vector((min(v.x for v in mins), min(v.y for v in mins), min(v.z for v in mins)))
    bmax = Vector((max(v.x for v in maxs), max(v.y for v in maxs), max(v.z for v in maxs)))
    return bmin, bmax, (bmin + bmax) * 0.5, bmax - bmin


def _point_at(obj: bpy.types.Object, target: Vector) -> None:
    obj.rotation_euler = (target - obj.location).to_track_quat("-Z", "Y").to_euler()


def _render(scene: bpy.types.Scene, png_path: Path) -> np.ndarray:
    scene.render.filepath = str(png_path)
    bpy.ops.render.render(write_still=True)
    return _load_rgba_topdown(png_path)


def _measure_mask_stats(ref_rgba: np.ndarray) -> tuple[int, float, int, tuple[float, float]]:
    mask = ref_rgba[..., 3] > 0.25
    ys, xs = np.where(mask)
    if len(ys) == 0:
        h, w = ref_rgba.shape[:2]
        return 0, 0.0, 0, (w * 0.5, h * 0.5)
    span_y = int(ys.max() - ys.min() + 1)
    pct_y = round(span_y / float(ref_rgba.shape[0]) * 100.0, 1)
    return span_y, pct_y, int(len(ys)), (float(np.mean(xs)), float(np.mean(ys)))


def _crop_center_1to1(
    rgba: np.ndarray,
    center_xy: tuple[float, float],
    crop_size: int,
) -> np.ndarray:
    h, w, _ = rgba.shape
    cx, cy = int(round(center_xy[0])), int(round(center_xy[1]))
    half = crop_size // 2
    x0, y0 = cx - half, cy - half
    x1, y1 = x0 + crop_size, y0 + crop_size
    out = np.zeros((crop_size, crop_size, 4), dtype=np.float32)
    sx0, sx1 = max(0, x0), min(w, x1)
    sy0, sy1 = max(0, y0), min(h, y1)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0 : sy0 - y0 + (sy1 - sy0), sx0 - x0 : sx0 - x0 + (sx1 - sx0)] = rgba[
            sy0:sy1, sx0:sx1
        ]
    return out


def _compute_metrics(
    ref_rgba: np.ndarray,
    cand_rgba: np.ndarray,
    splat_count: int,
    screen_frac: float,
    cam_dist_m: float,
) -> dict[str, Any]:
    span_px, pct_y, fg_px, _center = _measure_mask_stats(ref_rgba)
    iou = compute_mask_iou(ref_rgba, cand_rgba)
    m_ref = ref_rgba[..., 3] > 0.25
    m_cand = cand_rgba[..., 3] > 0.25
    union = m_ref | m_cand
    if np.any(union):
        mse = float(np.mean((ref_rgba[..., :3][union] - cand_rgba[..., :3][union]) ** 2))
        psnr_db = 99.0 if mse < 1e-10 else round(10.0 * math.log10(1.0 / mse), 2)
    else:
        psnr_db = 99.0
    m_interior = ref_rgba[..., 3] > 0.90
    mean_alpha_interior = (
        round(float(np.mean(cand_rgba[..., 3][m_interior])), 4) if np.any(m_interior) else 0.0
    )
    contrast = compute_contrast_metrics(ref_rgba, cand_rgba)
    color = compute_color_fidelity(ref_rgba, cand_rgba)
    px_per_splat = round(math.sqrt(fg_px / max(splat_count * 0.5, 1.0)), 2)
    return {
        "target_screen_pct": round(screen_frac * 100.0, 1),
        "actual_screen_h_px": span_px,
        "actual_screen_h_pct": pct_y,
        "camera_distance_m": round(cam_dist_m, 3),
        "splat_count": splat_count,
        "px_per_splat_est": px_per_splat,
        "iou": round(iou, 4),
        "psnr_db": psnr_db,
        "luma_delta_pct": round(color["luma_delta_pct"], 2),
        "mean_alpha_interior": mean_alpha_interior,
        "luma_std_ratio": round(contrast["luma_std_ratio"], 3),
    }


def _collect_lods(
    root: bpy.types.Object,
) -> tuple[bpy.types.Object, bpy.types.Object | None, bpy.types.Object | None, list[bpy.types.Object]]:
    lod0 = next(c for c in root.children if c.get("spim_role") == "splat_lod" and c.type == "MESH")
    retained = next(
        (c for c in root.children if c.get("spim_role") == "retained_mesh" and c.type == "MESH"),
        None,
    )
    proxy = next(
        (c for c in root.children if c.get("spim_role") == "shadow_proxy" and c.type == "MESH"),
        None,
    )
    splats = sorted(
        [c for c in root.children if c.get("spim_role") == "splat_lod" and c.type == "POINTCLOUD"],
        key=lambda o: int(o.get("spim_lod_level", 99)),
    )
    return lod0, retained, proxy, splats


def _position_cam_for_fraction(
    cam: bpy.types.Object,
    center: Vector,
    side_dir: Vector,
    height_z: float,
    fov_y: float,
    frac: float,
) -> float:
    dist = height_z / (2.0 * frac * math.tan(fov_y * 0.5))
    cam.location = center + side_dir * dist + Vector((0.0, 0.0, height_z * 0.08))
    _point_at(cam, center)
    bpy.context.view_layer.update()
    return dist


def _run_asset(
    fab_dir: Path,
    asset_id: str,
    rel_path: str,
    preset: AssetPreset,
    width: int,
    height: int,
    td_path: Path,
) -> tuple[
    dict[str, Any],
    list[tuple[str, np.ndarray]],
    list[tuple[str, np.ndarray]],
    list[tuple[str, np.ndarray]],
    list[tuple[str, np.ndarray]],
]:
    scene = bpy.context.scene
    view_layer = bpy.context.view_layer
    _clear_scene_and_orphans(scene)
    _configure_common(scene, width, height)
    _setup_lighting(scene)

    fbx_path = fab_dir / rel_path
    if not fbx_path.exists():
        raise FileNotFoundError(f"Asset FBX not found: {fbx_path}")
    bpy.ops.import_scene.fbx(filepath=str(fbx_path))
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    mesh_obj = max(meshes, key=lambda o: len(o.data.polygons))
    for extra in meshes:
        if extra is not mesh_obj:
            bpy.data.objects.remove(extra, do_unlink=True)
    _wire_megascans_textures(mesh_obj, fbx_path.parent)

    cam = bpy.data.objects.new("ScreenSizeCam", bpy.data.cameras.new("ScreenSizeCam"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.data.sensor_fit = "VERTICAL"
    cam.data.lens = 35.0
    cam.data.sensor_height = 24.0
    view_layer.update()
    fov_y = float(cam.data.angle_y)

    # First generate medium to grab stable world bbox and render LOD0 references once per engine
    _b_name, b_counts, b_mult = BUDGET_SPECS[0]
    cfg0 = SplatConfig.for_preset(preset, lod_counts=b_counts, sample_multiplier=b_mult)
    root0, res0 = generate_splat_impostor_for_object(
        scene=scene, view_layer=view_layer, source_obj=mesh_obj, config=cfg0
    )
    lod0, retained, proxy0, _splats0 = _collect_lods(root0)
    base_objs = [lod0] + ([retained] if retained is not None else [])
    _bmin, _bmax, center, extent = _bbox_world(base_objs)
    height_z = max(float(extent.z), 0.05)
    diag = max(float(extent.length), 0.05)
    cam.data.clip_start = max(0.01, diag * 0.005)
    cam.data.clip_end = max(500.0, diag * 80.0)
    side_dir = Vector((1.0, 0.0, 0.0)) if extent.y > extent.x * 1.25 else Vector((0.0, -1.0, 0.0))

    refs: dict[tuple[str, float], np.ndarray] = {}
    centers_xy: dict[float, tuple[float, float]] = {}
    dists: dict[float, float] = {}
    ret_set = {retained} if retained is not None else set()
    all0 = [lod0, *_splats0] + list(ret_set) + ([proxy0] if proxy0 is not None else [])

    for eng in ("BLENDER_EEVEE", "CYCLES"):
        _set_engine(scene, eng, CYCLES_TRANS_BOUNCES)
        for frac in SCREEN_FRACTIONS:
            dists[frac] = _position_cam_for_fraction(cam, center, side_dir, height_z, fov_y, frac)
            _mute_drivers_and_show_only(all0, {lod0} | ret_set)
            ref = _render(scene, td_path / f"{asset_id}_{eng}_ref_{int(frac * 1000)}.png")
            refs[(eng, frac)] = ref
            if eng == "BLENDER_EEVEE":
                _s, _p, _fg, cxy = _measure_mask_stats(ref)
                centers_xy[frac] = cxy

    metrics_by_engine: dict[str, dict[str, dict[str, Any]]] = {
        "BLENDER_EEVEE": {},
        "CYCLES": {},
    }
    sheet_imgs: dict[str, np.ndarray] = {}
    gen_times_s: dict[str, float] = {}
    cycles_bounce_probe: dict[str, Any] = {}
    ground_shadow_row: list[tuple[str, np.ndarray]] = []
    ground_shadow_psnr: dict[str, float] = {}
    mat_info = {
        "roughness": round(res0.material_roughness, 3),
        "specular_ior_level": round(res0.material_specular_ior_level, 3),
        "metallic": round(res0.material_metallic, 3),
    }

    for b_idx, (b_label, b_counts, b_mult) in enumerate(BUDGET_SPECS):
        if b_idx == 0:
            root = root0
            gen_times_s[b_label] = 0.0
        else:
            t0 = time.perf_counter()
            cfg = SplatConfig.for_preset(preset, lod_counts=b_counts, sample_multiplier=b_mult)
            root, _res = generate_splat_impostor_for_object(
                scene=scene, view_layer=view_layer, source_obj=mesh_obj, config=cfg
            )
            gen_times_s[b_label] = round(time.perf_counter() - t0, 2)
        lod0_b, retained_b, proxy_b, splats_b = _collect_lods(root)
        ret_b = {retained_b} if retained_b is not None else set()
        all_b = [lod0_b, *splats_b] + list(ret_b) + ([proxy_b] if proxy_b is not None else [])

        for eng in ("BLENDER_EEVEE", "CYCLES"):
            _set_engine(scene, eng, CYCLES_TRANS_BOUNCES)
            eng_bucket = metrics_by_engine[eng].setdefault(b_label, {})
            for f_idx, frac in enumerate(SCREEN_FRACTIONS):
                _position_cam_for_fraction(cam, center, side_dir, height_z, fov_y, frac)
                _mute_drivers_and_show_only(all_b, {splats_b[f_idx]} | ret_b)
                tag = f"{int(round(frac * 1000))}"
                cand = _render(scene, td_path / f"{asset_id}_{eng}_{b_label}_l{f_idx + 1}_{tag}.png")
                eng_bucket[f"lod{f_idx + 1}_{tag}"] = _compute_metrics(
                    refs[(eng, frac)], cand, b_counts[f_idx], frac, dists[frac]
                )
                if b_label == "hero":
                    sheet_imgs[f"{eng}_hero_{f_idx + 1}"] = cand
                elif b_label == "ultra" and f_idx == 0 and eng == "BLENDER_EEVEE":
                    sheet_imgs["EEVEE_ultra_1"] = cand

                # Cycles transparent_max_bounces 8 vs 24 check on foliage Hero @ 50%
                if (
                    preset == AssetPreset.FOLIAGE_HYBRID
                    and eng == "CYCLES"
                    and b_label == "hero"
                    and f_idx == 0
                ):
                    _set_engine(scene, "CYCLES", trans_bounces=8)
                    cand_b8 = _render(scene, td_path / f"{asset_id}_CYCLES_hero_b8.png")
                    cycles_bounce_probe = {
                        "bounces_8": _compute_metrics(
                            refs[("CYCLES", frac)], cand_b8, b_counts[f_idx], frac, dists[frac]
                        ),
                        "bounces_24": eng_bucket[f"lod{f_idx + 1}_{tag}"],
                    }

        # Ground-shadow proof on SOLID_ASSET Hero budget (4K splats + shrunk proxy)
        if b_label == "hero" and preset == AssetPreset.SOLID_ASSET and proxy_b is not None:
            bpy.ops.mesh.primitive_plane_add(
                size=max(diag * 5.0, 4.0), location=(center.x, center.y, _bmin.z)
            )
            floor = bpy.context.active_object
            fmat = bpy.data.materials.new(f"{asset_id}_FloorMat")
            fbsdf = next(n for n in fmat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
            fbsdf.inputs["Base Color"].default_value = (0.72, 0.72, 0.72, 1.0)
            fbsdf.inputs["Roughness"].default_value = 0.90
            floor.data.materials.append(fmat)

            prev_res = (scene.render.resolution_x, scene.render.resolution_y)
            scene.render.resolution_x = 360
            scene.render.resolution_y = 360
            cam.location = center + side_dir * (diag * 2.25) + Vector((0.0, 0.0, diag * 0.85))
            _point_at(cam, center)
            view_layer.update()

            short_g = asset_id[:6].upper()
            for eng in ("BLENDER_EEVEE", "CYCLES"):
                _set_engine(scene, eng, CYCLES_TRANS_BOUNCES)
                et = "EE" if eng == "BLENDER_EEVEE" else "CY"
                _mute_drivers_and_show_only(all_b + [floor], {lod0_b, floor})
                g0 = _render(scene, td_path / f"{asset_id}_{et}_g0.png")
                _mute_drivers_and_show_only(all_b + [floor], {splats_b[0], proxy_b, floor})
                gp = _render(scene, td_path / f"{asset_id}_{et}_gp.png")
                _mute_drivers_and_show_only(all_b + [floor], {splats_b[0], floor})
                gn = _render(scene, td_path / f"{asset_id}_{et}_gn.png")
                mse_p = float(np.mean((g0[..., :3] - gp[..., :3]) ** 2))
                mse_n = float(np.mean((g0[..., :3] - gn[..., :3]) ** 2))
                psnr_p = round(10.0 * math.log10(1.0 / max(mse_p, 1e-10)), 2)
                psnr_n = round(10.0 * math.log10(1.0 / max(mse_n, 1e-10)), 2)
                ground_shadow_psnr[f"{et}_with_proxy_db"] = psnr_p
                ground_shadow_psnr[f"{et}_no_shadow_db"] = psnr_n
                ground_shadow_row.extend(
                    [
                        (f"{short_g} {et} L0", g0),
                        (f"{et} PRX {psnr_p:.1f}DB", gp),
                        (f"{et} NO {psnr_n:.1f}DB", gn),
                    ]
                )

            scene.render.resolution_x, scene.render.resolution_y = prev_res
            bpy.data.objects.remove(floor, do_unlink=True)
            bpy.data.materials.remove(fmat)

    short = asset_id[:8].upper()
    ee_h = metrics_by_engine["BLENDER_EEVEE"]["hero"]
    cy_h = metrics_by_engine["CYCLES"]["hero"]
    ee_u = metrics_by_engine["BLENDER_EEVEE"]["ultra"]

    row_eevee = [
        (f"{short} L0 50%", _crop_center_1to1(refs[("BLENDER_EEVEE", 0.50)], centers_xy[0.50], 380)),
        (f"L1 4K {ee_h['lod1_500']['psnr_db']:.1f}DB", _crop_center_1to1(sheet_imgs["BLENDER_EEVEE_hero_1"], centers_xy[0.50], 380)),
        (f"{short} L0 25%", _crop_center_1to1(refs[("BLENDER_EEVEE", 0.25)], centers_xy[0.25], 380)),
        (f"L2 1.2K {ee_h['lod2_250']['psnr_db']:.1f}DB", _crop_center_1to1(sheet_imgs["BLENDER_EEVEE_hero_2"], centers_xy[0.25], 380)),
        (f"{short} L0 12.5%", _crop_center_1to1(refs[("BLENDER_EEVEE", 0.125)], centers_xy[0.125], 380)),
        (f"L3 360 {ee_h['lod3_125']['psnr_db']:.1f}DB", _crop_center_1to1(sheet_imgs["BLENDER_EEVEE_hero_3"], centers_xy[0.125], 380)),
    ]
    row_cycles = [
        (f"{short} CY L0 50%", _crop_center_1to1(refs[("CYCLES", 0.50)], centers_xy[0.50], 380)),
        (f"L1 4K {cy_h['lod1_500']['psnr_db']:.1f}DB", _crop_center_1to1(sheet_imgs["CYCLES_hero_1"], centers_xy[0.50], 380)),
        (f"{short} CY L0 25%", _crop_center_1to1(refs[("CYCLES", 0.25)], centers_xy[0.25], 380)),
        (f"L2 1.2K {cy_h['lod2_250']['psnr_db']:.1f}DB", _crop_center_1to1(sheet_imgs["CYCLES_hero_2"], centers_xy[0.25], 380)),
        (f"{short} CY L0 12.5%", _crop_center_1to1(refs[("CYCLES", 0.125)], centers_xy[0.125], 380)),
        (f"L3 360 {cy_h['lod3_125']['psnr_db']:.1f}DB", _crop_center_1to1(sheet_imgs["CYCLES_hero_3"], centers_xy[0.125], 380)),
    ]
    row_compare = [
        (f"{short} EE L0", _crop_center_1to1(refs[("BLENDER_EEVEE", 0.50)], centers_xy[0.50], 380)),
        (f"EE 4K {ee_h['lod1_500']['psnr_db']:.1f}DB", _crop_center_1to1(sheet_imgs["BLENDER_EEVEE_hero_1"], centers_xy[0.50], 380)),
        (f"EE 8K {ee_u['lod1_500']['psnr_db']:.1f}DB", _crop_center_1to1(sheet_imgs["EEVEE_ultra_1"], centers_xy[0.50], 380)),
        (f"{short} CY L0", _crop_center_1to1(refs[("CYCLES", 0.50)], centers_xy[0.50], 380)),
        (f"CY 4K {cy_h['lod1_500']['psnr_db']:.1f}DB", _crop_center_1to1(sheet_imgs["CYCLES_hero_1"], centers_xy[0.50], 380)),
    ]

    summary = {
        "asset_id": asset_id,
        "preset": preset.value,
        "source_tris": res0.lod0_triangle_count,
        "height_z_m": round(height_z, 3),
        "bbox_diag_m": round(diag, 3),
        "extracted_pbr": mat_info,
        "gen_times_s": gen_times_s,
        "metrics": metrics_by_engine,
        "ground_shadow_psnr": ground_shadow_psnr or None,
        "cycles_transparent_bounce_probe": cycles_bounce_probe or None,
    }
    return summary, row_eevee, row_cycles, row_compare, ground_shadow_row


def main() -> int:
    args = _parse_args()
    fab_dir = Path(args.fab_dir).expanduser().resolve()
    out_dir = _resolve_path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    eevee_tiles: list[tuple[str, np.ndarray]] = []
    cycles_tiles: list[tuple[str, np.ndarray]] = []
    compare_tiles: list[tuple[str, np.ndarray]] = []
    shadow_tiles: list[tuple[str, np.ndarray]] = []
    results: list[dict[str, Any]] = []

    t_all = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="spim_scr_") as td:
        td_path = Path(td)
        for asset_id, rel_path, preset in ASSET_SPECS:
            print(f"\n=== EEVEE+CYCLES SCREENSIZE TEST: {asset_id} ({preset.value}) ===", flush=True)
            s, r_ee, r_cy, r_cmp, r_sh = _run_asset(
                fab_dir, asset_id, rel_path, preset, args.width, args.height, td_path
            )
            results.append(s)
            eevee_tiles.extend(r_ee)
            cycles_tiles.extend(r_cy)
            compare_tiles.extend(r_cmp)
            shadow_tiles.extend(r_sh)
            for eng in ("BLENDER_EEVEE", "CYCLES"):
                for b_label, _counts, _m in BUDGET_SPECS:
                    b = s["metrics"][eng][b_label]
                    print(
                        f"  {eng[:6]:<6} {b_label:<6}: "
                        f"50%={b['lod1_500']['psnr_db']:>5.2f}dB(LD={b['lod1_500']['luma_delta_pct']:>4.1f}%,A={b['lod1_500']['mean_alpha_interior']:.3f}) | "
                        f"25%={b['lod2_250']['psnr_db']:>5.2f}dB(IoU={b['lod2_250']['iou']:.3f}) | "
                        f"12.5%={b['lod3_125']['psnr_db']:>5.2f}dB(IoU={b['lod3_125']['iou']:.3f})",
                        flush=True,
                    )
            if s["cycles_transparent_bounce_probe"]:
                p = s["cycles_transparent_bounce_probe"]
                print(
                    f"  CYCLES bounces 8 vs 24: "
                    f"b8={p['bounces_8']['psnr_db']}dB(LD={p['bounces_8']['luma_delta_pct']}%,A={p['bounces_8']['mean_alpha_interior']}) vs "
                    f"b24={p['bounces_24']['psnr_db']}dB(LD={p['bounces_24']['luma_delta_pct']}%,A={p['bounces_24']['mean_alpha_interior']})",
                    flush=True,
                )

    p1 = out_dir / "screensize_eevee_fixed_1to1.png"
    p2 = out_dir / "screensize_cycles_fixed_1to1.png"
    p3 = out_dir / "screensize_eevee_vs_cycles_50pct.png"
    p4 = out_dir / "screensize_ground_shadow_eevee_cycles.png"
    _save_rgba_topdown(compose_contact_sheet(eevee_tiles, cols=6, pad=6, header_h=28), p1)
    _save_rgba_topdown(compose_contact_sheet(cycles_tiles, cols=6, pad=6, header_h=28), p2)
    _save_rgba_topdown(compose_contact_sheet(compare_tiles, cols=5, pad=6, header_h=28), p3)
    if shadow_tiles:
        _save_rgba_topdown(compose_contact_sheet(shadow_tiles, cols=6, pad=6, header_h=28), p4)

    summary_path = out_dir / "screensize_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "resolution": [args.width, args.height],
                "eevee_samples": EEVEE_SAMPLES,
                "cycles_samples": CYCLES_SAMPLES,
                "cycles_transparent_max_bounces": CYCLES_TRANS_BOUNCES,
                "total_runtime_s": round(time.perf_counter() - t_all, 1),
                "budgets": {name: list(counts) for name, counts, _m in BUDGET_SPECS},
                "assets": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nDONE in {time.perf_counter() - t_all:.1f}s\n  {p1}\n  {p2}\n  {p3}\n  {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
