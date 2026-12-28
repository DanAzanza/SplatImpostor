"""Headless Blender 5.3+ E2E test suite & Dual Visual-QA runner for SplatImpostor.

Tests all 3 fixtures:
  1. `foliage_hybrid` (regression: retained trunk + Decimate GLB + `.splimp`, LOD switch, Visual-QA)
  2. `solid_prop`     (0.3m Mirror+Array+VertexColor, full-mesh `.splimp` with null retained, Visual-QA)
  3. `bare_mesh`      (0 material slots neutral gray fallback + negative-scale outward normals)
"""

import argparse
import json
import math
import struct
import sys
import tempfile
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
TESTS_BLENDER_DIR = Path(__file__).resolve().parent
for p in (str(SRC_DIR), str(TESTS_BLENDER_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import splat_impostor  # noqa: E402
from splat_impostor.blender.export_op import export_engine_bundle  # noqa: E402
from splat_impostor.blender.lod_switcher import remove_existing_lod_root  # noqa: E402
from splat_impostor.blender.operator import generate_splat_impostor_for_object  # noqa: E402
from splat_impostor.core import (  # noqa: E402
    NEUTRAL_FALLBACK_ALBEDO,
    SPLIMP_HEADER_STRUCT,
    SPLIMP_MAGIC,
    SPLIMP_NO_PARENT,
    AssetPreset,
    SplatConfig,
    compose_contact_sheet,
    evaluate_visual_qa,
    read_splimp,
    unpack_splimp_to_splat_cloud,
    zup_to_yup_vectors,
)
from test_fixtures import (  # noqa: E402
    create_bare_mesh_fixture,
    create_foliage_hybrid_tree,
    create_solid_prop_fixture,
)


def _parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="SplatImpostor headless tests & Visual-QA")
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "artifacts" / "visual_qa"))
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--samples", type=int, default=64)
    return parser.parse_args(argv)


def _clear_scene(scene: bpy.types.Scene) -> None:
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for mesh in list(bpy.data.meshes):
        if mesh.users == 0:
            bpy.data.meshes.remove(mesh)
    for pc in list(bpy.data.pointclouds):
        if pc.users == 0:
            bpy.data.pointclouds.remove(pc)
    if scene.world is None:
        scene.world = bpy.data.worlds.new("TestWorld")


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


def _set_visible_lod(
    lod_objs: list[bpy.types.Object],
    active_idx: int,
    retained_obj: bpy.types.Object | None,
    show_retained: bool,
) -> None:
    for idx, obj in enumerate(lod_objs):
        if obj.animation_data is not None:
            for fc in obj.animation_data.drivers:
                fc.mute = True
        hide = idx != active_idx
        obj.hide_viewport = hide
        obj.hide_render = hide
    if retained_obj is not None:
        retained_obj.hide_viewport = not show_retained
        retained_obj.hide_render = not show_retained


def _restore_drivers(lod_objs: list[bpy.types.Object], retained_obj: bpy.types.Object | None) -> None:
    for obj in lod_objs:
        if obj.animation_data is not None:
            for fc in obj.animation_data.drivers:
                fc.mute = False
    if retained_obj is not None:
        retained_obj.hide_viewport = False
        retained_obj.hide_render = False


def _render_to_array(scene: bpy.types.Scene, out_path: Path) -> np.ndarray:
    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    assert out_path.exists() and out_path.stat().st_size > 500, f"Empty render: {out_path}"
    return _load_rgba_topdown(out_path)


def _glb_triangle_and_bounds(glb_path: Path) -> tuple[int, np.ndarray, np.ndarray]:
    raw = glb_path.read_bytes()
    g_magic, g_ver, _g_len = struct.unpack_from("<4sII", raw, 0)
    assert g_magic == b"glTF" and g_ver == 2
    g_json_len, _ = struct.unpack_from("<II", raw, 12)
    gltf = json.loads(raw[20 : 20 + g_json_len].decode("utf-8"))
    prim = gltf["meshes"][0]["primitives"][0]
    pos_acc = gltf["accessors"][prim["attributes"]["POSITION"]]
    tri_count = gltf["accessors"][prim["indices"]]["count"] // 3
    return (
        int(tri_count),
        np.array(pos_acc["min"], dtype=np.float32),
        np.array(pos_acc["max"], dtype=np.float32),
    )


def _render_visual_qa_set(
    scene: bpy.types.Scene,
    cam: bpy.types.Object,
    sun: bpy.types.Object,
    retained_obj: bpy.types.Object | None,
    lod_objs: list[bpy.types.Object],
    target: Vector,
    canopy_target: Vector,
    side_cam_pos: Vector,
    top_cam_pos: Vector,
    sun_dist: float,
    report: dict,
    out_dir: Path,
    resolution: int,
    samples: int,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = resolution
    scene.render.resolution_y = resolution
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "Standard"
    scene.eevee.taa_render_samples = samples

    world_bg = scene.world.node_tree.nodes.get("Background")
    if world_bg is None:
        world_bg = scene.world.node_tree.nodes.new("ShaderNodeBackground")
    cam.data.lens = 35.0
    cam.data.clip_start = 0.01

    world_bg.inputs["Color"].default_value = (0.65, 0.76, 0.90, 1.0)
    world_bg.inputs["Strength"].default_value = 0.25
    sun.data.energy = 3.2
    sun.data.color = (1.0, 0.98, 0.92)
    sun.rotation_euler = (math.radians(48.0), math.radians(-28.0), math.radians(-30.0))

    cam.location = side_cam_pos
    _point_at(cam, target)
    side_imgs, side_mask_imgs = [], []
    for idx in range(4):
        _set_visible_lod(lod_objs, idx, retained_obj, show_retained=(retained_obj is not None))
        side_imgs.append(_render_to_array(scene, out_dir / f"compare_side_lod{idx}.png"))
        if idx in (0, 1, 2):
            _set_visible_lod(lod_objs, idx, retained_obj, show_retained=False)
            side_mask_imgs.append(_render_to_array(scene, out_dir / f"_tmp_mask_side_lod{idx}.png"))

    cam.location = top_cam_pos
    _point_at(cam, canopy_target)
    top_imgs, top_mask_imgs = [], []
    for idx in (0, 1):
        _set_visible_lod(lod_objs, idx, retained_obj, show_retained=(retained_obj is not None))
        top_imgs.append(_render_to_array(scene, out_dir / f"compare_topdown_lod{idx}.png"))
        _set_visible_lod(lod_objs, idx, retained_obj, show_retained=False)
        top_mask_imgs.append(_render_to_array(scene, out_dir / f"_tmp_mask_top_lod{idx}.png"))

    # Relighting proof on LOD1 (World=0, Sun purely from -X then +X)
    world_bg.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    world_bg.inputs["Strength"].default_value = 0.0
    sun.data.energy = 4.5
    sun.data.color = (1.0, 1.0, 1.0)
    cam.location = side_cam_pos
    _point_at(cam, target)

    sun.location = canopy_target + Vector((-sun_dist, 0.0, 0.12 * sun_dist))
    _point_at(sun, canopy_target)
    _set_visible_lod(lod_objs, 1, retained_obj, show_retained=(retained_obj is not None))
    relight_l = _render_to_array(scene, out_dir / "relight_sun_left.png")
    _set_visible_lod(lod_objs, 1, retained_obj, show_retained=False)
    relight_l_mask = _render_to_array(scene, out_dir / "_tmp_mask_rel_l.png")

    sun.location = canopy_target + Vector((sun_dist, 0.0, 0.12 * sun_dist))
    _point_at(sun, canopy_target)
    _set_visible_lod(lod_objs, 1, retained_obj, show_retained=(retained_obj is not None))
    relight_r = _render_to_array(scene, out_dir / "relight_sun_right.png")
    _set_visible_lod(lod_objs, 1, retained_obj, show_retained=False)
    relight_r_mask = _render_to_array(scene, out_dir / "_tmp_mask_rel_r.png")

    _restore_drivers(lod_objs, retained_obj)
    for tmp in out_dir.glob("_tmp_mask_*.png"):
        tmp.unlink(missing_ok=True)

    max_floater = max(float(l["floater_pct"]) for l in report["lods"])
    metrics = evaluate_visual_qa(
        side_lod0=side_mask_imgs[0],
        side_lod1=side_mask_imgs[1],
        side_lod2=side_mask_imgs[2],
        top_lod0=top_mask_imgs[0],
        top_lod1=top_mask_imgs[1],
        relight_left=relight_l_mask,
        relight_right=relight_r_mask,
        max_floater_pct=max_floater,
    )
    metrics_dict = metrics.to_dict()
    (out_dir / "metrics.json").write_text(json.dumps(metrics_dict, indent=2), encoding="utf-8")
    (out_dir / "telemetry.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    counts = [int(l["splat_count"]) for l in report["lods"]]
    tiles = [
        ("SIDE LOD0 (MESH)", side_imgs[0]),
        (f"SIDE LOD1 ({counts[0]})", side_imgs[1]),
        (f"SIDE LOD2 ({counts[1]})", side_imgs[2]),
        (f"SIDE LOD3 ({counts[2]})", side_imgs[3]),
        ("TOPDOWN 60 LOD0", top_imgs[0]),
        ("TOPDOWN 60 LOD1", top_imgs[1]),
        ("RELIGHT SUN LEFT", relight_l),
        ("RELIGHT SUN RIGHT", relight_r),
    ]
    _save_rgba_topdown(compose_contact_sheet(tiles, cols=4, pad=10, header_h=28), out_dir / "contact_sheet.png")
    print(json.dumps(metrics_dict, indent=2))
    assert metrics.passed(), f"Visual-QA gates failed in {out_dir}: {metrics_dict['checks']}"
    return metrics_dict


def _make_cam_and_sun(scene: bpy.types.Scene) -> tuple[bpy.types.Object, bpy.types.Object]:
    cam = bpy.data.objects.new("TestCam", bpy.data.cameras.new("TestCam"))
    scene.collection.objects.link(cam)
    scene.camera = cam
    sun = bpy.data.objects.new("TestSun", bpy.data.lights.new("TestSun", type="SUN"))
    scene.collection.objects.link(sun)
    return cam, sun


def _test_foliage_hybrid(
    scene: bpy.types.Scene,
    out_root: Path,
    args: argparse.Namespace,
) -> dict:
    print("\n================ FIXTURE 1: foliage_hybrid (Regression) ================")
    _clear_scene(scene)
    cam, sun = _make_cam_and_sun(scene)
    tree = create_foliage_hybrid_tree(scene, name="TestTree", leaf_card_count=200, seed=42)
    cfg = SplatConfig.for_preset(
        AssetPreset.FOLIAGE_HYBRID,
        lod_counts=(2000, 600, 180),
        pca_scale_multiplier=0.85,
        lod_distances_override=(15.0, 35.0, 70.0),
    )
    root, result = generate_splat_impostor_for_object(
        scene=scene,
        view_layer=bpy.context.view_layer,
        source_obj=tree,
        config=cfg,
        retained_decimate_ratio=0.5,
    )
    retained = bpy.data.objects.get("TestTree_Splat_Retained")
    assert retained is not None and retained.type == "MESH"
    lod_objs = [
        bpy.data.objects["TestTree_Splat_LOD0"],
        bpy.data.objects["TestTree_Splat_LOD1"],
        bpy.data.objects["TestTree_Splat_LOD2"],
        bpy.data.objects["TestTree_Splat_LOD3"],
    ]

    # Verify distance LOD switching
    for dist, exp_idx in ((5.0, 0), (25.0, 1), (50.0, 2), (90.0, 3)):
        cam.location = (0.0, -dist, 0.0)
        bpy.context.view_layer.update()
        bpy.context.evaluated_depsgraph_get().update()
        vis = [i for i, o in enumerate(lod_objs) if not o.hide_viewport and not o.hide_render]
        assert vis == [exp_idx], f"Expected LOD{exp_idx} at {dist}m, got {vis}"
        assert not retained.hide_viewport and not retained.hide_render
    print("  [PASS] Distance LOD switch (5/25/50/90m) & retained trunk visible")

    # Verify preset/target material checklist sync (no stale retained flags)
    settings = scene.splat_impostor_settings
    settings.asset_preset = "FOLIAGE_HYBRID"
    settings.target_object = tree
    trunk_items = [m for m in settings.materials if m.name == "TestTree_Trunk"]
    assert len(trunk_items) == 1 and trunk_items[0].retain_as_mesh is True
    settings.asset_preset = "SOLID_ASSET"
    assert all(not m.retain_as_mesh for m in settings.materials)
    settings.target_object = None
    assert len(settings.materials) == 0
    settings.asset_preset = "FOLIAGE_HYBRID"
    print("  [PASS] Preset & target material sync clears stale retained flags")

    # Export bundle and assert Decimate modifier was APPLIED in exported GLB
    # (even when retained_obj is hidden in viewport by user)
    retained.data.calc_loop_triangles()
    raw_trunk_tris = len(retained.data.loop_triangles)
    prev_retained_vp = retained.hide_viewport
    retained.hide_viewport = True
    try:
        with tempfile.TemporaryDirectory(prefix="spim_tree_") as tmpdir:
            glb_path, splimp_path, manifest = export_engine_bundle(
                scene, bpy.context.view_layer, root, tmpdir, asset_name="TestTreeBundle"
            )
            assert glb_path is not None and glb_path.exists()
            assert splimp_path.exists()
            assert manifest["retained_mesh_asset"] == "TestTreeBundle.glb"
            glb_tris, _glb_min, _glb_max = _glb_triangle_and_bounds(glb_path)
            assert glb_tris < raw_trunk_tris, (
                f"RetainedDecimate was NOT applied in GLB: {glb_tris} >= {raw_trunk_tris}"
            )
            raw_fs = splimp_path.read_bytes()
            magic, ver, flags, jlen, blen = SPLIMP_HEADER_STRUCT.unpack_from(raw_fs, 0)
            assert magic == SPLIMP_MAGIC and ver == 1 and flags == 0
            assert jlen % 16 == 0 and blen == (2000 + 600 + 180) * 32
            _, arrays = read_splimp(splimp_path)
            assert bool(np.all(arrays[-1]["parent_index"] == SPLIMP_NO_PARENT))
            print(
                f"  [PASS] Export: GLB={glb_path.stat().st_size / 1024:.2f} KB "
                f"(decimated {raw_trunk_tris}->{glb_tris} tris), "
                f"SPLIMP={splimp_path.stat().st_size / 1024:.2f} KB"
            )
    finally:
        retained.hide_viewport = prev_retained_vp

    report = json.loads(json.dumps({
        "lod0_triangle_count": result.lod0_triangle_count,
        "bbox_diagonal": result.bbox_diagonal,
        "lods": [t.to_dict() for t in result.telemetry],
    }))
    top_elev = math.radians(60.0)
    top_dist = 8.4
    canopy_t = Vector((0.0, 0.0, 3.85))
    metrics = _render_visual_qa_set(
        scene, cam, sun, retained, lod_objs,
        target=Vector((0.0, 0.0, 2.75)),
        canopy_target=canopy_t,
        side_cam_pos=Vector((0.0, -9.2, 2.95)),
        top_cam_pos=Vector((0.0, -top_dist * math.cos(top_elev), canopy_t.z + top_dist * math.sin(top_elev))),
        sun_dist=10.0,
        report=report,
        out_dir=out_root / "foliage_hybrid",
        resolution=args.resolution,
        samples=args.samples,
    )
    print("  [PASS] foliage_hybrid Visual-QA all gates GREEN")
    return metrics


def _test_solid_prop(
    scene: bpy.types.Scene,
    out_root: Path,
    args: argparse.Namespace,
) -> dict:
    print("\n================ FIXTURE 2: solid_prop (0.3m Mirror+Array+VCol) ================")
    _clear_scene(scene)
    cam, sun = _make_cam_and_sun(scene)
    prop = create_solid_prop_fixture(scene, name="SolidProp")
    cfg = SplatConfig.for_preset(
        AssetPreset.SOLID_ASSET,
        lod_counts=(2000, 600, 180),
    )
    root, result = generate_splat_impostor_for_object(
        scene=scene,
        view_layer=bpy.context.view_layer,
        source_obj=prop,
        config=cfg,
    )
    # Re-generate on already-converted (hidden) source_obj to prove modifiers stay intact
    assert prop.hide_viewport is True
    root, result2 = generate_splat_impostor_for_object(
        scene=scene,
        view_layer=bpy.context.view_layer,
        source_obj=prop,
        config=cfg,
    )
    assert result2.lod0_triangle_count == result.lod0_triangle_count, (
        f"Re-gen dropped modifiers: {result2.lod0_triangle_count} != {result.lod0_triangle_count}"
    )
    assert abs(result2.bbox_diagonal - result.bbox_diagonal) < 1e-4, (
        f"Re-gen bbox mismatch: {result2.bbox_diagonal:.4f} != {result.bbox_diagonal:.4f}"
    )
    result = result2
    print("  [PASS] Re-generation on hidden source_obj preserves Mirror+Array modifiers")
    assert bpy.data.objects.get("SolidProp_Splat_Retained") is None, (
        "SOLID_ASSET must NOT generate a retained mesh"
    )
    proxy_obj = bpy.data.objects.get("SolidProp_Splat_ShadowProxy")
    assert proxy_obj is not None and proxy_obj.get("spim_role") == "shadow_proxy", (
        "SOLID_ASSET must attach an inward-shrunk shadow_proxy child"
    )
    assert proxy_obj.visible_shadow is True and proxy_obj.visible_camera is False
    proxy_obj.data.calc_loop_triangles()
    assert len(proxy_obj.data.loop_triangles) <= 400, (
        f"Shadow proxy too dense: {len(proxy_obj.data.loop_triangles)} tris"
    )
    # Keep shadow proxy hidden during camera-only LOD0/LOD1 mask renders
    if proxy_obj.animation_data is not None:
        for fc in proxy_obj.animation_data.drivers:
            fc.mute = True
    proxy_obj.hide_viewport = True
    proxy_obj.hide_render = True
    print(
        f"  [PASS] Shadow proxy attached ({len(proxy_obj.data.loop_triangles)} tris, "
        "visible_shadow=True, visible_camera=False)"
    )
    lod_objs = [
        bpy.data.objects["SolidProp_Splat_LOD0"],
        bpy.data.objects["SolidProp_Splat_LOD1"],
        bpy.data.objects["SolidProp_Splat_LOD2"],
        bpy.data.objects["SolidProp_Splat_LOD3"],
    ]

    # Verify evaluated Mirror+Array bounds match LOD0 and LOD1..3
    lod0_mesh = lod_objs[0].data
    v_co = np.empty(len(lod0_mesh.vertices) * 3, dtype=np.float32)
    lod0_mesh.vertices.foreach_get("co", v_co)
    v_co = v_co.reshape((-1, 3))
    l0_min, l0_max = v_co.min(axis=0), v_co.max(axis=0)
    assert float(l0_min[0]) < -0.05 and float(l0_max[0]) > 0.05, "MirrorX modifier missing on LOD0!"
    assert float(l0_max[1] - l0_min[1]) > 0.15, "ArrayY modifier missing on LOD0!"
    for t in result.telemetry:
        assert t.floater_pct == 0.0
        print(f"    {t.name}: dev={t.bbox_deviation_pct:.2f}% floaters={t.floater_pct:.2f}%")
    print(f"  [PASS] Evaluated Mirror+Array bounds matched (LOD0 diag={result.bbox_diagonal:.3f}m)")

    # Verify vertex colors were captured (non-gray, vivid multi-color)
    albedo_attr = lod_objs[1].data.attributes["albedo"]
    al_buf = np.empty(len(albedo_attr.data) * 4, dtype=np.float32)
    albedo_attr.data.foreach_get("color", al_buf)
    rgb = al_buf.reshape((-1, 4))[:, :3]
    assert float(np.std(rgb)) > 0.10, f"Vertex colors not varied enough (std={np.std(rgb):.4f})"

    # Export full-mesh bundle: MUST write .splimp ONLY (no .glb, retained_mesh_asset=None)
    with tempfile.TemporaryDirectory(prefix="spim_prop_") as tmpdir:
        glb_path, splimp_path, manifest = export_engine_bundle(
            scene, bpy.context.view_layer, root, tmpdir, asset_name="SolidPropBundle"
        )
        assert glb_path is None, "Full-mesh SOLID_ASSET must not write a .glb"
        assert not (Path(tmpdir) / "SolidPropBundle.glb").exists()
        assert splimp_path.exists()
        assert manifest["retained_mesh_asset"] is None
        read_manifest, read_arrays = read_splimp(splimp_path)
        assert read_manifest["retained_mesh_asset"] is None
        assert [len(a) for a in read_arrays] == [2000, 600, 180]
        unpacked = unpack_splimp_to_splat_cloud(read_arrays[0])
        assert np.allclose(unpacked.ao, 1.0, atol=1e-3)
        orig_yup = zup_to_yup_vectors(v_co)
        assert np.allclose(read_manifest["bounds_min"], orig_yup.min(axis=0), atol=0.02)
        assert np.allclose(read_manifest["bounds_max"], orig_yup.max(axis=0), atol=0.02)
        print(
            f"  [PASS] Full-mesh export: SPLIMP={splimp_path.stat().st_size / 1024:.2f} KB "
            "(no .glb, retained_mesh_asset=null)"
        )

    center = Vector(((l0_min + l0_max) * 0.5).tolist())
    diag = float(result.bbox_diagonal)
    cam_d = diag * 2.05
    top_elev = math.radians(60.0)
    report = json.loads(json.dumps({
        "lod0_triangle_count": result.lod0_triangle_count,
        "bbox_diagonal": result.bbox_diagonal,
        "lods": [t.to_dict() for t in result.telemetry],
    }))
    metrics = _render_visual_qa_set(
        scene, cam, sun, None, lod_objs,
        target=center,
        canopy_target=center,
        side_cam_pos=center + Vector((0.0, -cam_d, diag * 0.25)),
        top_cam_pos=center + Vector((0.0, -cam_d * math.cos(top_elev), cam_d * math.sin(top_elev))),
        sun_dist=diag * 4.0,
        report=report,
        out_dir=out_root / "solid_prop",
        resolution=args.resolution,
        samples=args.samples,
    )
    print("  [PASS] solid_prop Visual-QA all gates GREEN")
    return metrics


def _test_bare_mesh_and_negative_scale(scene: bpy.types.Scene) -> None:
    print("\n================ FIXTURE 3: bare_mesh (0 Materials + Negative Scale) ================")
    _clear_scene(scene)
    _make_cam_and_sun(scene)
    bare = create_bare_mesh_fixture(scene, name="BareMesh", scale=(1.0, 1.0, 1.0))
    assert len(bare.material_slots) == 0
    cfg = SplatConfig.for_preset(AssetPreset.SOLID_ASSET, lod_counts=(120, 40, 16))
    root, _res = generate_splat_impostor_for_object(
        scene=scene, view_layer=bpy.context.view_layer, source_obj=bare, config=cfg
    )
    lod1 = bpy.data.objects["BareMesh_Splat_LOD1"].data
    al_buf = np.empty(len(lod1.attributes["albedo"].data) * 4, dtype=np.float32)
    lod1.attributes["albedo"].data.foreach_get("color", al_buf)
    rgb = al_buf.reshape((-1, 4))[:, :3]
    assert np.allclose(rgb, NEUTRAL_FALLBACK_ALBEDO[:3], atol=1e-4), (
        f"Expected neutral gray fallback, got mean={rgb.mean(axis=0)}"
    )
    remove_existing_lod_root("BareMesh_Splat")
    print("  [PASS] 0-material bare_mesh succeeded with neutral gray (0.5, 0.5, 0.5)")

    # Negative-scale outward normal check
    neg = create_bare_mesh_fixture(scene, name="NegScaleSphere", scale=(-1.0, 1.0, 1.0))
    _nroot, nres = generate_splat_impostor_for_object(
        scene=scene, view_layer=bpy.context.view_layer, source_obj=neg, config=cfg
    )
    l1 = nres.lods[0]
    radial = l1.positions / np.maximum(np.linalg.norm(l1.positions, axis=1, keepdims=True), 1e-6)
    dots = np.sum(l1.canopy_normals * radial, axis=1)
    assert float(np.mean(dots)) > 0.90, f"Negative-scale normals inverted! mean dot={dots.mean():.3f}"
    print(f"  [PASS] Negative-scale mesh normals remain outward (mean dot={dots.mean():.3f})")
    remove_existing_lod_root("NegScaleSphere_Splat")

    # Parented FBX-style transform check (world_root scale=0.01, rot=90deg X; child local scale=1)
    world_root = bpy.data.objects.new("world_root", None)
    world_root.scale = (0.01, 0.01, 0.01)
    world_root.rotation_euler = (math.pi / 2.0, 0.0, 0.0)
    scene.collection.objects.link(world_root)
    parented = create_bare_mesh_fixture(scene, name="ParentedSphere", scale=(1.0, 1.0, 1.0))
    for v in parented.data.vertices:
        v.co *= 100.0
    parented.parent = world_root
    bpy.context.view_layer.update()
    p_root, p_res = generate_splat_impostor_for_object(
        scene=scene, view_layer=bpy.context.view_layer, source_obj=parented, config=cfg
    )
    assert 1.0 < p_res.bbox_diagonal < 5.0, (
        f"Parent world scale ignored! diag={p_res.bbox_diagonal:.3f}m"
    )
    assert abs(float(p_root.rotation_euler[0]) - math.pi / 2.0) < 1e-3, (
        f"Parent world rotation dropped! rot_x={p_root.rotation_euler[0]:.4f}"
    )
    print(
        f"  [PASS] Parented FBX-style transform preserved "
        f"(diag={p_res.bbox_diagonal:.3f}m, rot_x={p_root.rotation_euler[0]:.4f})"
    )


def main() -> None:
    args = _parse_args()
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    splat_impostor.register()
    # Double-register must succeed cleanly (hot-reload safety)
    splat_impostor.register()
    try:
        scene = bpy.context.scene
        _test_foliage_hybrid(scene, out_root, args)
        _test_solid_prop(scene, out_root, args)
        _test_bare_mesh_and_negative_scale(scene)
        print("\nALL SPLATIMPOSTOR HEADLESS BLENDER TESTS PASSED.")
    finally:
        splat_impostor.unregister()


if __name__ == "__main__":
    main()
