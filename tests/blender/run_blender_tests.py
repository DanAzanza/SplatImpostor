"""Headless Blender 5.3+ integration test suite & Visual-QA runner (Goals 2-6).

Run via:
    blender --background --factory-startup --python-exit-code 1 \
        --python tests/blender/run_blender_tests.py -- [options]
"""

import argparse
import json
import math
import sys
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

import foliage_splat_lod  # noqa: E402
from foliage_splat_lod.core.qa_metrics import (  # noqa: E402
    compose_contact_sheet,
    evaluate_visual_qa,
)
from foliage_splat_lod.core.types import SplatConfig  # noqa: E402
from test_tree_fixture import create_synthetic_test_tree  # noqa: E402


def _parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
    parser = argparse.ArgumentParser(description="FoliageSplatLOD headless tests & Visual-QA")
    parser.add_argument("--out-dir", type=str, default=str(REPO_ROOT / "artifacts" / "visual_qa"))
    parser.add_argument("--lod1", type=int, default=2000)
    parser.add_argument("--lod2", type=int, default=600)
    parser.add_argument("--lod3", type=int, default=180)
    parser.add_argument("--pca-scale", type=float, default=0.85)
    parser.add_argument("--alpha-threshold", type=float, default=0.50)
    parser.add_argument("--ao-strength", type=float, default=0.35)
    parser.add_argument("--normal-smoothing", type=float, default=0.85)
    parser.add_argument("--min-opacity", type=float, default=0.80)
    parser.add_argument("--max-anisotropy", type=float, default=4.0)
    parser.add_argument("--resolution", type=int, default=512)
    parser.add_argument("--samples", type=int, default=64)
    return parser.parse_args(argv)


def _clear_scene(scene: bpy.types.Scene) -> None:
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    if scene.world is None:
        world = bpy.data.worlds.new("TestWorld")
        scene.world = world


def _point_object_at(obj: bpy.types.Object, target: Vector) -> None:
    direction = target - obj.location
    obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def _load_rgba_topdown(png_path: Path) -> np.ndarray:
    img = bpy.data.images.load(str(png_path))
    try:
        w, h = int(img.size[0]), int(img.size[1])
        buf = np.empty(w * h * 4, dtype=np.float32)
        img.pixels.foreach_get(buf)
        # Flip vertically so row 0 == top of rendered PNG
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
    trunk_obj: bpy.types.Object | None,
    show_trunk: bool,
) -> None:
    """Temporarily mute drivers to render an exact isolated LOD level."""
    for idx, obj in enumerate(lod_objs):
        if obj.animation_data is not None:
            for fc in obj.animation_data.drivers:
                fc.mute = True
        hide = idx != active_idx
        obj.hide_viewport = hide
        obj.hide_render = hide
    if trunk_obj is not None:
        trunk_obj.hide_viewport = not show_trunk
        trunk_obj.hide_render = not show_trunk


def _restore_lod_drivers(lod_objs: list[bpy.types.Object], trunk_obj: bpy.types.Object | None) -> None:
    for obj in lod_objs:
        if obj.animation_data is not None:
            for fc in obj.animation_data.drivers:
                fc.mute = False
    if trunk_obj is not None:
        trunk_obj.hide_viewport = False
        trunk_obj.hide_render = False


def _render_to_array(scene: bpy.types.Scene, out_path: Path) -> np.ndarray:
    scene.render.filepath = str(out_path)
    bpy.ops.render.render(write_still=True)
    assert out_path.exists() and out_path.stat().st_size > 1000, f"Empty render: {out_path}"
    return _load_rgba_topdown(out_path)


def _verify_schema_and_pipeline(
    scene: bpy.types.Scene,
    tree_obj: bpy.types.Object,
    args: argparse.Namespace,
    out_dir: Path,
) -> tuple[bpy.types.Object, bpy.types.Object | None, list[bpy.types.Object], dict]:
    print("\n=== Goal 3: End-to-End Pipeline & Schema Verification ===")
    settings = scene.foliage_splat_settings
    settings.target_object = tree_obj
    settings.preset = "CUSTOM"
    settings.lod1_count = args.lod1
    settings.lod2_count = args.lod2
    settings.lod3_count = args.lod3
    settings.pca_scale_multiplier = args.pca_scale
    settings.alpha_threshold = args.alpha_threshold
    settings.ao_strength = args.ao_strength
    settings.normal_smoothing = args.normal_smoothing
    settings.min_opacity = args.min_opacity
    settings.max_anisotropy = args.max_anisotropy
    settings.lod_d1 = 15.0
    settings.lod_d2 = 35.0
    settings.lod_d3 = 70.0

    # Refresh materials and verify negative test (0 foliage materials selected -> CANCELLED)
    res_ref = bpy.ops.foliagesplat.refresh_materials()
    assert res_ref == {"FINISHED"}
    orig_flags = [item.is_foliage for item in settings.materials]
    assert any(orig_flags), "Auto-detection failed to detect Foliage material"
    for item in settings.materials:
        item.is_foliage = False
    try:
        bpy.ops.foliagesplat.generate()
        raise AssertionError("Expected RuntimeError when 0 foliage materials are selected")
    except RuntimeError:
        print("  [PASS] Negative test: 0 foliage materials properly rejected")
    for item, flag in zip(settings.materials, orig_flags):
        item.is_foliage = flag

    # Run operator twice to confirm idempotent clean regeneration
    assert bpy.ops.foliagesplat.generate() == {"FINISHED"}
    assert bpy.ops.foliagesplat.generate() == {"FINISHED"}

    root = bpy.data.objects.get("TestTree_Splat_Root")
    assert root is not None, "Root empty missing"
    trunk = bpy.data.objects.get("TestTree_Splat_Trunk")
    assert trunk is not None and trunk.type == "MESH", "Trunk mesh missing"
    orig_trunk_faces = sum(1 for p in tree_obj.data.polygons if p.material_index == 0)
    assert len(trunk.data.polygons) == orig_trunk_faces, "Trunk geometry altered!"

    lod_objs = [
        bpy.data.objects.get("TestTree_Splat_Foliage_LOD0"),
        bpy.data.objects.get("TestTree_Splat_LOD1"),
        bpy.data.objects.get("TestTree_Splat_LOD2"),
        bpy.data.objects.get("TestTree_Splat_LOD3"),
    ]
    assert all(o is not None for o in lod_objs), "Missing one or more LOD0..LOD3 objects"
    typed_lods = [o for o in lod_objs if o is not None]

    # Verify PointCloud GAUSSIAN_SPLAT schema & strictly decreasing counts
    required_attrs = {
        "position",
        "scale",
        "rotation",
        "radiance:base",
        "albedo",
        "canopy_normal",
        "ao",
        "opacity",
    }
    counts = []
    for lvl, obj in enumerate(typed_lods[1:], start=1):
        assert obj.type == "POINTCLOUD", f"LOD{lvl} is not POINTCLOUD"
        assert obj.data.type == "GAUSSIAN_SPLAT", f"LOD{lvl} type is not GAUSSIAN_SPLAT"
        present = {a.name for a in obj.data.attributes}
        missing = required_attrs - present
        assert not missing, f"LOD{lvl} missing attributes: {missing}"
        counts.append(len(obj.data.points))
    assert counts[0] > counts[1] > counts[2] > 0, f"Counts not strictly decreasing: {counts}"

    report = json.loads(settings.telemetry_summary_json)
    telemetry_path = out_dir / "telemetry.json"
    telemetry_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Report bbox deviation and 0% floaters (assert after renders so Visual-QA artifacts always save)
    print(
        f"  Original canopy bbox: min={report['canopy_bbox_min']} max={report['canopy_bbox_max']}"
    )
    for lod_info in report["lods"]:
        dev = float(lod_info["bbox_deviation_pct"])
        fl = float(lod_info["floater_pct"])
        print(
            f"  {lod_info['name']}: min={lod_info['bbox_min']} max={lod_info['bbox_max']} "
            f"dev={dev:.2f}% floaters={fl:.2f}%"
        )
        assert fl == 0.0, f"{lod_info['name']} has {fl:.2f}% floaters"
    print(f"  [PASS] Trunk untouched ({orig_trunk_faces} faces), LOD counts={counts}")
    print(f"  [PASS] Telemetry written to {telemetry_path}")
    return root, trunk, typed_lods, report


def _verify_distance_lod_switch(
    scene: bpy.types.Scene,
    cam: bpy.types.Object,
    trunk: bpy.types.Object | None,
    lod_objs: list[bpy.types.Object],
) -> None:
    print("\n=== Goal 4: Camera-Distance LOD Switch Verification ===")
    cases = [(5.0, 0), (25.0, 1), (50.0, 2), (90.0, 3)]
    for dist, expected_idx in cases:
        cam.location = (0.0, -dist, 0.0)
        bpy.context.view_layer.update()
        deps = bpy.context.evaluated_depsgraph_get()
        deps.update()
        visible = [
            i for i, o in enumerate(lod_objs) if not o.hide_viewport and not o.hide_render
        ]
        assert visible == [expected_idx], (
            f"At dist={dist}m expected LOD{expected_idx}, got {visible}"
        )
        if trunk is not None:
            assert not trunk.hide_viewport and not trunk.hide_render, (
                f"Trunk unexpectedly hidden at dist={dist}m"
            )
        print(f"  [PASS] dist={dist:4.1f}m -> visible=LOD{expected_idx}, trunk=VISIBLE")


def _verify_trunk_not_driven_when_name_contains_lod(
    scene: bpy.types.Scene,
    cam: bpy.types.Object,
) -> None:
    """Regression test: source asset named '*_LOD0' must never attach drivers to its Trunk."""
    from foliage_splat_lod.blender.lod_switcher import remove_existing_lod_root
    from foliage_splat_lod.blender.operator import generate_foliage_splat_lods_for_object

    oak = create_synthetic_test_tree(scene, name="Oak_LOD0", leaf_card_count=40, seed=99)
    try:
        cfg = SplatConfig(lod_counts=(60, 25, 10), sample_multiplier=4, seed=99)
        generate_foliage_splat_lods_for_object(
            scene=scene,
            view_layer=bpy.context.view_layer,
            source_obj=oak,
            config=cfg,
        )
        oak_trunk = bpy.data.objects.get("Oak_LOD0_Splat_Trunk")
        assert oak_trunk is not None, "Oak_LOD0_Splat_Trunk missing"
        has_drivers = oak_trunk.animation_data is not None and len(oak_trunk.animation_data.drivers) > 0
        assert not has_drivers, "Trunk mesh must NOT receive LOD visibility drivers!"
        cam.location = (0.0, -5.0, 0.0)
        bpy.context.view_layer.update()
        assert not oak_trunk.hide_viewport and not oak_trunk.hide_render, (
            "Oak_LOD0 trunk unexpectedly hidden at dist=5.0m"
        )
        print("  [PASS] Regression test: 'Oak_LOD0' trunk has 0 drivers and stays visible")
    finally:
        remove_existing_lod_root("Oak_LOD0_Splat")
        oak_data = oak.data
        bpy.data.objects.remove(oak, do_unlink=True)
        if oak_data is not None and oak_data.users == 0:
            bpy.data.meshes.remove(oak_data)


def _run_visual_qa_renders(
    scene: bpy.types.Scene,
    cam: bpy.types.Object,
    sun: bpy.types.Object,
    trunk: bpy.types.Object | None,
    lod_objs: list[bpy.types.Object],
    report: dict,
    args: argparse.Namespace,
    out_dir: Path,
) -> dict:
    print("\n=== Goals 5 & 6: Headless EEVEE Relighting Proof & Visual-QA Renders ===")
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = args.resolution
    scene.render.resolution_y = args.resolution
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.view_settings.view_transform = "Standard"
    scene.eevee.taa_render_samples = args.samples

    world_bg = scene.world.node_tree.nodes.get("Background")
    if world_bg is None:
        world_bg = scene.world.node_tree.nodes.new("ShaderNodeBackground")
    cam.data.lens = 35.0

    tree_target = Vector((0.0, 0.0, 2.75))
    canopy_target = Vector((0.0, 0.0, 3.85))
    side_cam_pos = Vector((0.0, -9.2, 2.95))
    top_elev = math.radians(60.0)
    top_dist = 8.4
    top_cam_pos = Vector(
        (0.0, -top_dist * math.cos(top_elev), canopy_target.z + top_dist * math.sin(top_elev))
    )

    # Side & top-down comparison lighting (balanced Sun + mild ambient sky fill)
    world_bg.inputs["Color"].default_value = (0.65, 0.76, 0.90, 1.0)
    world_bg.inputs["Strength"].default_value = 0.25
    sun.data.energy = 3.2
    sun.data.color = (1.0, 0.98, 0.92)
    sun.rotation_euler = (math.radians(48.0), math.radians(-28.0), math.radians(-30.0))

    # Render side LOD0..3 (hybrid trunk + crown for human inspection)
    cam.location = side_cam_pos
    _point_object_at(cam, tree_target)
    side_imgs = []
    side_canopy_imgs = []
    for idx in range(4):
        _set_visible_lod(lod_objs, idx, trunk, show_trunk=True)
        side_imgs.append(_render_to_array(scene, out_dir / f"compare_side_lod{idx}.png"))
        # Canopy-only mask pass for unpolluted crown metrics
        if idx in (0, 1, 2):
            _set_visible_lod(lod_objs, idx, trunk, show_trunk=False)
            side_canopy_imgs.append(_render_to_array(scene, out_dir / f"_tmp_canopy_side_lod{idx}.png"))

    # Render 60-deg top-down LOD0 & LOD1
    cam.location = top_cam_pos
    _point_object_at(cam, canopy_target)
    top_imgs = []
    top_canopy_imgs = []
    for idx in (0, 1):
        _set_visible_lod(lod_objs, idx, trunk, show_trunk=True)
        top_imgs.append(_render_to_array(scene, out_dir / f"compare_topdown_lod{idx}.png"))
        _set_visible_lod(lod_objs, idx, trunk, show_trunk=False)
        top_canopy_imgs.append(_render_to_array(scene, out_dir / f"_tmp_canopy_top_lod{idx}.png"))

    # Goal 5: Pure directional relighting proof on LOD1 (World = 0.0, single Sun left/right)
    world_bg.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    world_bg.inputs["Strength"].default_value = 0.0
    sun.data.energy = 4.5
    sun.data.color = (1.0, 1.0, 1.0)
    cam.location = side_cam_pos
    _point_object_at(cam, tree_target)

    # Sun shining from -X (left side) toward +X
    sun.location = Vector((-10.0, -1.5, 4.5))
    _point_object_at(sun, canopy_target)
    _set_visible_lod(lod_objs, 1, trunk, show_trunk=True)
    relight_left = _render_to_array(scene, out_dir / "relight_sun_left.png")
    _set_visible_lod(lod_objs, 1, trunk, show_trunk=False)
    relight_left_canopy = _render_to_array(scene, out_dir / "_tmp_canopy_relight_left.png")

    # Sun shining from +X (right side) toward -X
    sun.location = Vector((10.0, -1.5, 4.5))
    _point_object_at(sun, canopy_target)
    _set_visible_lod(lod_objs, 1, trunk, show_trunk=True)
    relight_right = _render_to_array(scene, out_dir / "relight_sun_right.png")
    _set_visible_lod(lod_objs, 1, trunk, show_trunk=False)
    relight_right_canopy = _render_to_array(scene, out_dir / "_tmp_canopy_relight_right.png")

    # Restore drivers & clean temp canopy masks
    _restore_lod_drivers(lod_objs, trunk)
    for tmp in out_dir.glob("_tmp_canopy_*.png"):
        tmp.unlink(missing_ok=True)

    # Evaluate deterministic metrics on canopy-isolated passes (prevents trunk pollution)
    max_floater = max(float(l["floater_pct"]) for l in report["lods"])
    metrics = evaluate_visual_qa(
        side_lod0=side_canopy_imgs[0],
        side_lod1=side_canopy_imgs[1],
        side_lod2=side_canopy_imgs[2],
        top_lod0=top_canopy_imgs[0],
        top_lod1=top_canopy_imgs[1],
        relight_left=relight_left_canopy,
        relight_right=relight_right_canopy,
        max_floater_pct=max_floater,
    )
    metrics_dict = metrics.to_dict()
    (out_dir / "metrics.json").write_text(json.dumps(metrics_dict, indent=2), encoding="utf-8")

    # Compose 4x2 contact sheet
    tiles = [
        ("SIDE LOD0 (MESH)", side_imgs[0]),
        (f"SIDE LOD1 ({args.lod1})", side_imgs[1]),
        (f"SIDE LOD2 ({args.lod2})", side_imgs[2]),
        (f"SIDE LOD3 ({args.lod3})", side_imgs[3]),
        ("TOPDOWN 60 LOD0", top_imgs[0]),
        ("TOPDOWN 60 LOD1", top_imgs[1]),
        ("RELIGHT SUN LEFT", relight_left),
        ("RELIGHT SUN RIGHT", relight_right),
    ]
    sheet = compose_contact_sheet(tiles, cols=4, pad=10, header_h=28)
    _save_rgba_topdown(sheet, out_dir / "contact_sheet.png")

    print(json.dumps(metrics_dict, indent=2))
    # Hard assertions for Goal 5 (relighting proof)
    assert metrics.relight_coverage_left >= 0.05 and metrics.relight_coverage_right >= 0.05, (
        "Relight render canopy coverage < 5%"
    )
    assert metrics.relight_sun_left_ratio > 1.25, (
        f"Sun_Left ratio {metrics.relight_sun_left_ratio:.3f} <= 1.25"
    )
    assert metrics.relight_sun_right_ratio > 1.25, (
        f"Sun_Right ratio {metrics.relight_sun_right_ratio:.3f} <= 1.25"
    )
    print("  [PASS] Dynamic relighting verified on Sun_Left and Sun_Right")
    return metrics_dict


def main() -> None:
    args = _parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    foliage_splat_lod.register()
    try:
        scene = bpy.context.scene
        _clear_scene(scene)

        cam_data = bpy.data.cameras.new("TestCam")
        cam = bpy.data.objects.new("TestCam", cam_data)
        scene.collection.objects.link(cam)
        cam.location = (0.0, -5.0, 0.0)
        scene.camera = cam

        sun_data = bpy.data.lights.new("TestSun", type="SUN")
        sun = bpy.data.objects.new("TestSun", sun_data)
        scene.collection.objects.link(sun)

        tree = create_synthetic_test_tree(scene, name="TestTree", leaf_card_count=200, seed=42)
        bpy.context.view_layer.update()

        _root, trunk, lod_objs, report = _verify_schema_and_pipeline(scene, tree, args, out_dir)
        _verify_distance_lod_switch(scene, cam, trunk, lod_objs)
        _verify_trunk_not_driven_when_name_contains_lod(scene, cam)
        _run_visual_qa_renders(scene, cam, sun, trunk, lod_objs, report, args, out_dir)
        for lod_info in report["lods"]:
            dev = float(lod_info["bbox_deviation_pct"])
            assert dev <= 15.0, f"{lod_info['name']} bbox deviation {dev:.2f}% exceeds 15%"
    finally:
        foliage_splat_lod.unregister()


if __name__ == "__main__":
    main()
