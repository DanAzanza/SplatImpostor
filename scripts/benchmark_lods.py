"""Reproducible benchmark: No LOD vs. Mesh LOD (Decimate) vs. SplatImpostor.

Runs inside headless Blender 5.3+:
  blender --background --factory-startup --python scripts/benchmark_lods.py -- ^
    --fab-dir "<path-to-FabLibrary>" --out-dir artifacts/benchmarks

If --fab-dir is omitted (or missing), falls back to built-in synthetic fixtures.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import platform
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
TESTS_BLENDER_DIR = REPO_ROOT / "tests" / "blender"
for p in (str(SRC_DIR), str(TESTS_BLENDER_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import splat_impostor  # noqa: E402
from splat_impostor.blender.export_op import export_engine_bundle  # noqa: E402
from splat_impostor.blender.operator import generate_splat_impostor_for_object  # noqa: E402
from splat_impostor.core import AssetPreset, SplatConfig, compose_contact_sheet  # noqa: E402

FAB_SPECS = [
    (
        "uiujbcxva",
        r"Junkyard-a984aac1\junkyard_high\uiujbcxva\uiujbcxva.fbx",
        AssetPreset.SOLID_ASSET,
        1.0,
    ),
    (
        "wdpnchtdw",
        r"Old Mine-dc4dc139\mine_high\wdpnchtdw\wdpnchtdw.fbx",
        AssetPreset.SOLID_ASSET,
        0.38,
    ),
    (
        "wk1ncbxja",
        r"African Slate Quarry-578d0ceb\south_african_slate_quarry_high\wk1ncbxja\wk1ncbxja_VarA_LOD0.fbx",
        AssetPreset.FOLIAGE_HYBRID,
        1.0,
    ),
]

SINGLE_RES = (1280, 720)
FIELD_RES = (1280, 720)
EEVEE_SAMPLES = 32
TIMED_RUNS = 3
DECIMATE_RATIOS = (0.15, 0.05, 0.015)
SPLAT_BUDGETS = (2000, 600, 180)
FIELD_COUNTS = (100, 500, 2000)
FIELD_SIZE_M = 120.0
DIST_BANDS = (18.0, 40.0, 75.0)  # <18 LOD0, <40 LOD1, <75 LOD2, >=75 LOD3


def _parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="Benchmark No LOD vs Mesh LOD vs SplatImpostor")
    parser.add_argument("--fab-dir", type=str, default="", help="Optional FabLibrary root directory")
    parser.add_argument(
        "--out-dir", type=str, default=str(REPO_ROOT / "artifacts" / "benchmarks")
    )
    parser.add_argument("--samples", type=int, default=EEVEE_SAMPLES)
    return parser.parse_args(argv)


def _process_memory_mb() -> tuple[float, float]:
    """Return (current_rss_mb, peak_rss_mb) using Win32 psapi or POSIX getrusage."""
    if os.name == "nt":
        try:
            class _PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = _PMC()
            pmc.cb = ctypes.sizeof(_PMC)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb):
                return (
                    round(pmc.WorkingSetSize / (1024.0 * 1024.0), 1),
                    round(pmc.PeakWorkingSetSize / (1024.0 * 1024.0), 1),
                )
        except Exception:
            pass
    try:
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        mb = rss / (1024.0 * 1024.0) if sys.platform == "darwin" else rss / 1024.0
        return round(mb, 1), round(mb, 1)
    except Exception:
        return 0.0, 0.0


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
        scene.world = bpy.data.worlds.new("BenchWorld")


def _configure_eevee(scene: bpy.types.Scene, res: tuple[int, int], samples: int) -> None:
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = res[0]
    scene.render.resolution_y = res[1]
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "Standard"
    scene.eevee.taa_render_samples = samples


def _setup_lighting(scene: bpy.types.Scene, sun_energy: float = 3.2) -> bpy.types.Object:
    world_bg = scene.world.node_tree.nodes.get("Background")
    if world_bg is None:
        world_bg = scene.world.node_tree.nodes.new("ShaderNodeBackground")
    world_bg.inputs["Color"].default_value = (0.62, 0.74, 0.90, 1.0)
    world_bg.inputs["Strength"].default_value = 0.35
    sun = bpy.data.objects.new("BenchSun", bpy.data.lights.new("BenchSun", type="SUN"))
    sun.data.energy = sun_energy
    sun.data.color = (1.0, 0.97, 0.92)
    sun.rotation_euler = (math.radians(52.0), math.radians(-22.0), math.radians(-35.0))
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


def _timed_render(
    scene: bpy.types.Scene,
    out_path: Path,
    runs: int = TIMED_RUNS,
) -> tuple[float, np.ndarray]:
    """Run 1 warm-up render then return (median_ms, last_rgba_topdown)."""
    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    times_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return round(float(statistics.median(times_ms)), 1), _load_rgba_topdown(out_path)


def _compute_iou_psnr(ref_rgba: np.ndarray, cand_rgba: np.ndarray) -> tuple[float, float]:
    m_ref = ref_rgba[..., 3] > 0.25
    m_cand = cand_rgba[..., 3] > 0.25
    inter = int(np.count_nonzero(m_ref & m_cand))
    union = int(np.count_nonzero(m_ref | m_cand))
    iou = float(inter) / float(union) if union > 0 else 1.0
    if union == 0:
        return round(iou, 4), 99.0
    diff = ref_rgba[..., :3] - cand_rgba[..., :3]
    mse = float(np.mean((diff[m_ref | m_cand]) ** 2))
    psnr = 99.0 if mse < 1e-10 else 10.0 * math.log10(1.0 / mse)
    return round(iou, 4), round(psnr, 2)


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


def _wire_megascans_textures(mesh_obj: bpy.types.Object, asset_dir: Path) -> int:
    """Wire sibling Megascans textures onto imported material slots; return total texture KB."""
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


def _load_asset(
    scene: bpy.types.Scene,
    asset_id: str,
    rel_path: str,
    preset: AssetPreset,
    fab_dir: Path | None,
) -> tuple[bpy.types.Object, int]:
    if fab_dir is not None and (fab_dir / rel_path).exists():
        fbx_path = fab_dir / rel_path
        bpy.ops.import_scene.fbx(filepath=str(fbx_path))
        meshes = [o for o in bpy.data.objects if o.type == "MESH"]
        mesh_obj = max(meshes, key=lambda o: len(o.data.polygons))
        tex_kb = _wire_megascans_textures(mesh_obj, fbx_path.parent)
        return mesh_obj, tex_kb

    # Fallback procedural fixture when FabLibrary is unavailable
    from test_fixtures import create_foliage_hybrid_tree, create_solid_prop_fixture

    if preset == AssetPreset.FOLIAGE_HYBRID:
        return create_foliage_hybrid_tree(scene, name=asset_id, leaf_card_count=200, seed=42), 0
    return create_solid_prop_fixture(scene, name=asset_id), 0


def _bake_decimate_lod(
    src_lod0: bpy.types.Object,
    name: str,
    ratio: float,
    collection: bpy.types.Collection,
    view_layer: bpy.types.ViewLayer,
) -> tuple[bpy.types.Object, int]:
    dup = src_lod0.copy()
    dup.data = src_lod0.data.copy()
    dup.name = name
    dup.parent = None
    dup.matrix_world.identity()
    collection.objects.link(dup)
    mod = dup.modifiers.new("BenchDecimate", type="DECIMATE")
    mod.ratio = ratio
    view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    eval_obj = dup.evaluated_get(deps)
    emesh = eval_obj.to_mesh()
    try:
        baked = emesh.copy()
        baked.name = name
    finally:
        eval_obj.to_mesh_clear()
    dup.modifiers.clear()
    old_data = dup.data
    dup.data = baked
    if old_data.users == 0:
        bpy.data.meshes.remove(old_data)
    dup.data.calc_loop_triangles()
    return dup, len(dup.data.loop_triangles)


def _export_glb_bytes(
    view_layer: bpy.types.ViewLayer,
    obj: bpy.types.Object,
    tmp_path: Path,
    include_images: bool,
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
    bpy.ops.export_scene.gltf(
        filepath=str(tmp_path),
        export_format="GLB",
        use_selection=True,
        use_active_scene=True,
        export_yup=True,
        export_apply=True,
        export_materials="EXPORT" if include_images else "NONE",
    )
    for o in list(view_layer.objects.selected):
        o.select_set(False)
    for o in prev_sel:
        try:
            o.select_set(True)
        except (ReferenceError, AttributeError):
            pass
    try:
        view_layer.objects.active = prev_active
    except (ReferenceError, AttributeError):
        pass
    return round(tmp_path.stat().st_size / 1024.0, 2)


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


def _bbox_world(obj: bpy.types.Object) -> tuple[Vector, Vector, Vector, float]:
    corners = [obj.matrix_world @ Vector(c) for c in obj.bound_box]
    bmin = Vector((min(v.x for v in corners), min(v.y for v in corners), min(v.z for v in corners)))
    bmax = Vector((max(v.x for v in corners), max(v.y for v in corners), max(v.z for v in corners)))
    center = (bmin + bmax) * 0.5
    diag = max((bmax - bmin).length, 0.05)
    return bmin, bmax, center, diag


def _run_single_model_benchmark(
    fab_dir: Path | None,
    out_dir: Path,
    samples: int,
) -> list[dict[str, Any]]:
    scene = bpy.context.scene
    view_layer = bpy.context.view_layer
    results: list[dict[str, Any]] = []
    out_dir.mkdir(parents=True, exist_ok=True)

    for asset_id, rel_path, preset, _field_scale in FAB_SPECS:
        print(f"\n=== SINGLE BENCHMARK: {asset_id} ({preset.value}) ===")
        _clear_scene_and_orphans(scene)
        _configure_eevee(scene, SINGLE_RES, samples)
        _setup_lighting(scene)

        mesh_obj, tex_disk_kb = _load_asset(scene, asset_id, rel_path, preset, fab_dir)
        cfg = SplatConfig.for_preset(preset, lod_counts=SPLAT_BUDGETS)
        t_g0 = time.perf_counter()
        root, pipe_res = generate_splat_impostor_for_object(
            scene=scene, view_layer=view_layer, source_obj=mesh_obj, config=cfg
        )
        gen_s = round(time.perf_counter() - t_g0, 2)

        lod0 = bpy.data.objects[f"{mesh_obj.name}_Splat_LOD0"]
        splat_objs = sorted(
            [
                c
                for c in root.children
                if c.get("spim_role") == "splat_lod" and c.type == "POINTCLOUD"
            ],
            key=lambda o: int(o.get("spim_lod_level", 99)),
        )
        lod0.data.calc_loop_triangles()
        lod0_tris = len(lod0.data.loop_triangles)

        mesh_lods: list[bpy.types.Object] = []
        mesh_lod_tris: list[int] = []
        mesh_lod_geo_kb: list[float] = []
        mesh_lod_full_kb: list[float] = []

        with tempfile.TemporaryDirectory(prefix="spim_bench_") as td:
            td_path = Path(td)
            lod0_geo_kb = _export_glb_bytes(view_layer, lod0, td_path / "lod0_geo.glb", False)
            lod0_full_kb = _export_glb_bytes(view_layer, lod0, td_path / "lod0_full.glb", True)
            for idx, r in enumerate(DECIMATE_RATIOS, start=1):
                mlod, mtris = _bake_decimate_lod(
                    lod0, f"{asset_id}_MeshLOD{idx}", r, scene.collection, view_layer
                )
                mlod.parent = root
                mlod.matrix_parent_inverse.identity()
                mesh_lods.append(mlod)
                mesh_lod_tris.append(mtris)
                mesh_lod_geo_kb.append(
                    _export_glb_bytes(view_layer, mlod, td_path / f"mlod{idx}_geo.glb", False)
                )
                mesh_lod_full_kb.append(
                    _export_glb_bytes(view_layer, mlod, td_path / f"mlod{idx}_full.glb", True)
                )
            _, splimp_path, _ = export_engine_bundle(
                scene, view_layer, root, td_path, asset_name=asset_id
            )
            splimp_kb = round(splimp_path.stat().st_size / 1024.0, 2)

        all_vis_objs = [lod0, *mesh_lods, *splat_objs]
        cam = bpy.data.objects.new("BenchCam", bpy.data.cameras.new("BenchCam"))
        scene.collection.objects.link(cam)
        scene.camera = cam
        view_layer.update()
        _bmin, _bmax, center, diag = _bbox_world(lod0)
        cam.data.lens = 35.0
        cam.data.clip_start = max(0.01, diag * 0.005)
        cam.data.clip_end = max(1000.0, diag * 50.0)

        dist_metrics: dict[str, Any] = {}
        comparison_tiles: list[tuple[str, np.ndarray]] = []
        for label, dist_mult, lod_idx in (("mid_lod1", 2.8, 0), ("far_lod2", 5.8, 1)):
            cam.location = center + Vector((0.0, -diag * dist_mult, diag * 0.22))
            _point_at(cam, center)
            view_layer.update()

            _mute_drivers_and_show_only(all_vis_objs, {lod0})
            ms_ref, img_ref = _timed_render(scene, out_dir / f"{asset_id}_{label}_nolod.png")

            _mute_drivers_and_show_only(all_vis_objs, {mesh_lods[lod_idx]})
            ms_mesh, img_mesh = _timed_render(scene, out_dir / f"{asset_id}_{label}_meshlod.png")

            _mute_drivers_and_show_only(all_vis_objs, {splat_objs[lod_idx]})
            ms_splat, img_splat = _timed_render(scene, out_dir / f"{asset_id}_{label}_splat.png")

            iou_mesh, psnr_mesh = _compute_iou_psnr(img_ref, img_mesh)
            iou_splat, psnr_splat = _compute_iou_psnr(img_ref, img_splat)

            dist_metrics[label] = {
                "distance_m": round(diag * dist_mult, 2),
                "no_lod_ms": ms_ref,
                "mesh_lod_tris": mesh_lod_tris[lod_idx],
                "mesh_lod_ms": ms_mesh,
                "mesh_lod_iou": iou_mesh,
                "mesh_lod_psnr_db": psnr_mesh,
                "splat_count": SPLAT_BUDGETS[lod_idx],
                "splat_ms": ms_splat,
                "splat_iou": iou_splat,
                "splat_psnr_db": psnr_splat,
            }
            if label == "mid_lod1":
                # Crop centered box so asset fills the comparison panel crisply
                h, w, _ = img_ref.shape
                crop = min(h, w) // 2
                y0 = max(0, h // 2 - crop // 2)
                x0 = max(0, w // 2 - crop // 2)
                comparison_tiles.extend(
                    [
                        (f"{asset_id} NO LOD ({lod0_tris:,} tris)", img_ref[y0 : y0 + crop, x0 : x0 + crop]),
                        (f"MESH LOD1 ({mesh_lod_tris[lod_idx]:,} tris)", img_mesh[y0 : y0 + crop, x0 : x0 + crop]),
                        (f"SPLAT LOD1 ({SPLAT_BUDGETS[lod_idx]:,} splats)", img_splat[y0 : y0 + crop, x0 : x0 + crop]),
                    ]
                )
            else:
                h, w, _ = img_ref.shape
                crop = min(h, w) // 2
                y0 = max(0, h // 2 - crop // 2)
                x0 = max(0, w // 2 - crop // 2)
                comparison_tiles.extend(
                    [
                        (f"{asset_id} FAR NO LOD", img_ref[y0 : y0 + crop, x0 : x0 + crop]),
                        (f"MESH LOD2 ({mesh_lod_tris[lod_idx]:,} tris)", img_mesh[y0 : y0 + crop, x0 : x0 + crop]),
                        (f"SPLAT LOD2 ({SPLAT_BUDGETS[lod_idx]:,} splats)", img_splat[y0 : y0 + crop, x0 : x0 + crop]),
                    ]
                )

        if comparison_tiles:
            _save_rgba_topdown(
                compose_contact_sheet(comparison_tiles, cols=3, pad=10, header_h=28),
                out_dir / f"{asset_id}_comparison.png",
            )

        rec = {
            "asset_id": asset_id,
            "preset": preset.value,
            "diag_m": round(pipe_res.bbox_diagonal, 3),
            "gen_time_s": gen_s,
            "texture_disk_kb": tex_disk_kb,
            "lod0_tris": lod0_tris,
            "lod0_glb_geo_kb": lod0_geo_kb,
            "lod0_glb_full_kb": lod0_full_kb,
            "mesh_lod_tris": mesh_lod_tris,
            "mesh_lod_geo_kb": mesh_lod_geo_kb,
            "mesh_lod_geo_sum_kb": round(sum(mesh_lod_geo_kb), 2),
            "mesh_lod_full_kb": mesh_lod_full_kb,
            "splimp_all_lods_kb": splimp_kb,
            "distances": dist_metrics,
        }
        results.append(rec)
        print(
            f"  LOD0={lod0_tris:,} tris ({lod0_geo_kb:.1f}KB geo / {lod0_full_kb:.1f}KB full) | "
            f"MeshLOD1-3 geo sum={sum(mesh_lod_geo_kb):.1f}KB | .splimp={splimp_kb:.2f}KB"
        )
        m1 = dist_metrics["mid_lod1"]
        m2 = dist_metrics["far_lod2"]
        print(
            f"  Mid LOD1: NoLOD={m1['no_lod_ms']}ms | MeshLOD={m1['mesh_lod_ms']}ms (IoU={m1['mesh_lod_iou']}, PSNR={m1['mesh_lod_psnr_db']}dB) | "
            f"Splat={m1['splat_ms']}ms (IoU={m1['splat_iou']}, PSNR={m1['splat_psnr_db']}dB)"
        )
        print(
            f"  Far LOD2: NoLOD={m2['no_lod_ms']}ms | MeshLOD={m2['mesh_lod_ms']}ms (IoU={m2['mesh_lod_iou']}, PSNR={m2['mesh_lod_psnr_db']}dB) | "
            f"Splat={m2['splat_ms']}ms (IoU={m2['splat_iou']}, PSNR={m2['splat_psnr_db']}dB)"
        )
    return results


def _build_field_asset_templates(
    scene: bpy.types.Scene,
    view_layer: bpy.types.ViewLayer,
    fab_dir: Path | None,
) -> list[dict[str, Any]]:
    """Load the 3 assets once and build shared LOD0, MeshLOD1..3, and SplatLOD1..3 datablocks."""
    templates: list[dict[str, Any]] = []
    for asset_id, rel_path, preset, field_scale in FAB_SPECS:
        mesh_obj, _tex_kb = _load_asset(scene, asset_id, rel_path, preset, fab_dir)
        cfg = SplatConfig.for_preset(preset, lod_counts=SPLAT_BUDGETS)
        root, _pipe = generate_splat_impostor_for_object(
            scene=scene, view_layer=view_layer, source_obj=mesh_obj, config=cfg
        )
        lod0 = bpy.data.objects[f"{mesh_obj.name}_Splat_LOD0"]
        splat_objs = sorted(
            [
                c
                for c in root.children
                if c.get("spim_role") == "splat_lod" and c.type == "POINTCLOUD"
            ],
            key=lambda o: int(o.get("spim_lod_level", 99)),
        )
        mesh_lod_data: list[bpy.types.Mesh] = []
        mesh_lod_tris: list[int] = []
        for idx, r in enumerate(DECIMATE_RATIOS, start=1):
            mlod, mtris = _bake_decimate_lod(
                lod0, f"{asset_id}_FieldMeshLOD{idx}", r, scene.collection, view_layer
            )
            mesh_lod_data.append(mlod.data)
            mesh_lod_tris.append(mtris)
            bpy.data.objects.remove(mlod, do_unlink=True)

        lod0.data.calc_loop_triangles()
        lod0_tris = len(lod0.data.loop_triangles)
        # Measure ground offset in rotated root space
        rot_mat = root.rotation_euler.to_matrix().to_4x4()
        corners = [(rot_mat @ (Vector(c) * field_scale)) for c in lod0.bound_box]
        min_z = min(v.z for v in corners)

        tpl = {
            "asset_id": asset_id,
            "rot_euler": tuple(float(x) for x in root.rotation_euler),
            "scale": field_scale,
            "min_z": float(min_z),
            "lod0_data": lod0.data,
            "lod0_tris": lod0_tris,
            "mesh_lod_data": mesh_lod_data,
            "mesh_lod_tris": mesh_lod_tris,
            "splat_data": [o.data for o in splat_objs],
            "splat_counts": [len(o.data.points) for o in splat_objs],
        }
        # Keep datablocks alive with fake users, remove template objects from scene
        tpl["lod0_data"].use_fake_user = True
        for d in tpl["mesh_lod_data"]:
            d.use_fake_user = True
        for d in tpl["splat_data"]:
            d.use_fake_user = True

        for o in [mesh_obj, root, lod0, *splat_objs]:
            bpy.data.objects.remove(o, do_unlink=True)
        templates.append(tpl)
    return templates


def _run_scattered_field_benchmark(
    fab_dir: Path | None,
    out_dir: Path,
    samples: int,
) -> list[dict[str, Any]]:
    scene = bpy.context.scene
    view_layer = bpy.context.view_layer
    _clear_scene_and_orphans(scene)
    _configure_eevee(scene, FIELD_RES, samples)
    _setup_lighting(scene, sun_energy=3.0)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Neutral matte ground plane
    bpy.ops.mesh.primitive_plane_add(size=FIELD_SIZE_M * 1.4, location=(0.0, FIELD_SIZE_M * 0.45, 0.0))
    ground = bpy.context.active_object
    ground.name = "BenchGround"
    gmat = bpy.data.materials.new("BenchGroundMat")
    bsdf = gmat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (0.14, 0.15, 0.13, 1.0)
        bsdf.inputs["Roughness"].default_value = 0.95
    ground.data.materials.append(gmat)

    templates = _build_field_asset_templates(scene, view_layer, fab_dir)

    cam = bpy.data.objects.new("FieldCam", bpy.data.cameras.new("FieldCam"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    cam.location = Vector((0.0, -8.0, 9.5))
    _point_at(cam, Vector((0.0, 48.0, 1.2)))
    cam.data.lens = 28.0
    cam.data.clip_start = 0.1
    cam.data.clip_end = 500.0
    view_layer.update()
    cam_pos = cam.location.copy()

    field_results: list[dict[str, Any]] = []
    field_500_imgs: dict[str, np.ndarray] = {}

    for n_inst in FIELD_COUNTS:
        rng = np.random.default_rng(1000 + n_inst)
        placements = []
        for i in range(n_inst):
            t_idx = int(rng.integers(0, len(templates)))
            # Concentrate smoothly inside camera frustum across 8..115m depth
            y = float(rng.uniform(4.0, 112.0))
            half_w = min(FIELD_SIZE_M * 0.5, max(12.0, y * 0.72))
            x = float(rng.uniform(-half_w, half_w))
            yaw = float(rng.uniform(0.0, math.tau))
            sc_jit = float(rng.uniform(0.85, 1.18))
            dist = float((Vector((x, y, 0.0)) - cam_pos).length)
            placements.append((t_idx, x, y, yaw, sc_jit, dist))

        mode_stats: dict[str, Any] = {"instance_count": n_inst, "modes": {}}
        print(f"\n=== SCATTERED FIELD BENCHMARK: N = {n_inst} instances ===")
        for mode in ("no_lod", "mesh_lod", "splat_impostor"):
            col = bpy.data.collections.new(f"Field_{n_inst}_{mode}")
            scene.collection.children.link(col)
            t_b0 = time.perf_counter()
            total_tris = 0
            total_splats = 0
            band_counts = [0, 0, 0, 0]

            for i, (t_idx, x, y, yaw, sc_jit, dist) in enumerate(placements):
                tpl = templates[t_idx]
                if dist < DIST_BANDS[0]:
                    band = 0
                elif dist < DIST_BANDS[1]:
                    band = 1
                elif dist < DIST_BANDS[2]:
                    band = 2
                else:
                    band = 3
                band_counts[band] += 1

                if mode == "no_lod" or band == 0:
                    data = tpl["lod0_data"]
                    total_tris += tpl["lod0_tris"]
                elif mode == "mesh_lod":
                    data = tpl["mesh_lod_data"][band - 1]
                    total_tris += tpl["mesh_lod_tris"][band - 1]
                else:
                    data = tpl["splat_data"][band - 1]
                    total_splats += tpl["splat_counts"][band - 1]

                inst = bpy.data.objects.new(f"Inst_{i}", data)
                s = tpl["scale"] * sc_jit
                inst.scale = (s, s, s)
                base_rot = Euler(tpl["rot_euler"], "XYZ").to_matrix().to_4x4()
                yaw_rot = Matrix.Rotation(yaw, 4, "Z")
                inst.rotation_euler = (yaw_rot @ base_rot).to_euler("XYZ")
                inst.location = (x, y, -tpl["min_z"] * sc_jit)
                col.objects.link(inst)

            view_layer.update()
            bpy.context.evaluated_depsgraph_get().update()
            build_ms = round((time.perf_counter() - t_b0) * 1000.0, 1)

            png_path = out_dir / f"field_{n_inst}_{mode}.png"
            render_ms, rgba = _timed_render(scene, png_path)
            rss_mb, peak_mb = _process_memory_mb()
            if n_inst == 500:
                field_500_imgs[mode] = rgba
            else:
                png_path.unlink(missing_ok=True)

            # Remove instanced objects cleanly before next mode
            for o in list(col.objects):
                bpy.data.objects.remove(o, do_unlink=True)
            bpy.data.collections.remove(col)

            mode_stats["modes"][mode] = {
                "total_tris": total_tris,
                "total_splats": total_splats,
                "total_primitives": total_tris + total_splats,
                "band_counts_lod0_to_3": band_counts,
                "build_depsgraph_ms": build_ms,
                "eevee_render_ms": render_ms,
                "rss_mb": rss_mb,
                "peak_rss_mb": peak_mb,
            }
            print(
                f"  {mode:14s}: tris={total_tris:10,d} splats={total_splats:9,d} | "
                f"build={build_ms:7.1f}ms | render={render_ms:7.1f}ms | RSS={rss_mb:.0f}MB (peak {peak_mb:.0f}MB)"
            )
        field_results.append(mode_stats)

    if len(field_500_imgs) == 3:
        m_no = field_results[1]["modes"]["no_lod"]
        m_me = field_results[1]["modes"]["mesh_lod"]
        m_sp = field_results[1]["modes"]["splat_impostor"]
        tiles = [
            (f"500x NO LOD ({m_no['total_tris']/1e6:.1f}M tris | {m_no['eevee_render_ms']:.0f}ms)", field_500_imgs["no_lod"]),
            (f"500x MESH LOD ({m_me['total_tris']/1e6:.2f}M tris | {m_me['eevee_render_ms']:.0f}ms)", field_500_imgs["mesh_lod"]),
            (f"500x SPLAT ({m_sp['total_tris']/1e6:.2f}M tris + {m_sp['total_splats']/1e3:.0f}k splats | {m_sp['eevee_render_ms']:.0f}ms)", field_500_imgs["splat_impostor"]),
        ]
        _save_rgba_topdown(
            compose_contact_sheet(tiles, cols=3, pad=10, header_h=30),
            out_dir / "field_500_comparison.png",
        )
    return field_results


def main() -> None:
    args = _parse_args()
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = REPO_ROOT / out_dir
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    fab_dir = Path(args.fab_dir) if args.fab_dir else None
    if fab_dir is not None and not fab_dir.exists():
        print(f"WARNING: --fab-dir '{fab_dir}' not found; falling back to synthetic fixtures.")
        fab_dir = None

    splat_impostor.register()
    try:
        single = _run_single_model_benchmark(fab_dir, out_dir, args.samples)
        field = _run_scattered_field_benchmark(fab_dir, out_dir, args.samples)
    finally:
        splat_impostor.unregister()

    payload = {
        "environment": {
            "blender_version": bpy.app.version_string,
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "processor": platform.processor(),
            "eevee_samples": args.samples,
            "resolution": list(SINGLE_RES),
            "decimate_ratios": list(DECIMATE_RATIOS),
            "splat_budgets": list(SPLAT_BUDGETS),
            "dist_bands_m": list(DIST_BANDS),
            "used_fab_library": fab_dir is not None,
        },
        "single_model": single,
        "scattered_field": field,
    }
    summary_path = out_dir / "benchmark_summary.json"
    summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nBenchmark summary written to: {summary_path}")


if __name__ == "__main__":
    main()
