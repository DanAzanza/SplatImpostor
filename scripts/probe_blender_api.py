"""Reproducible Blender 5.3+ API & rendering probe for FoliageSplatLOD.

Run headless via:
    blender --background --factory-startup --python-exit-code 1 \
        --python scripts/probe_blender_api.py
"""

from __future__ import annotations

import math
import os
import sys
import tempfile

import bpy
import numpy as np


def _probe_environment() -> None:
    print("=== Environment ===")
    print(f"BLENDER_VERSION: {bpy.app.version} ({bpy.app.version_string})")
    print(f"PYTHON_VERSION: {sys.version.splitlines()[0]}")
    for pkg in ("numpy", "scipy", "PIL", "pydantic"):
        try:
            mod = __import__(pkg)
            print(f"PKG {pkg}: {getattr(mod, '__version__', 'installed')}")
        except ImportError:
            print(f"PKG {pkg}: MISSING")


def _probe_pointcloud_schema() -> None:
    print("\n=== PointCloud GAUSSIAN_SPLAT Schema ===")
    type_enum = bpy.types.PointCloud.bl_rna.properties["type"].enum_items
    print("PointCloud.type:", [item.identifier for item in type_enum])

    pc = bpy.data.pointclouds.new("ProbePC")
    pc.type = "GAUSSIAN_SPLAT"
    pc.resize(2)
    print(
        "Default attrs:",
        [(a.name, a.data_type, a.domain) for a in pc.attributes],
    )
    for name, dtype in (
        ("scale", "FLOAT_VECTOR"),
        ("rotation", "QUATERNION"),
        ("radiance:base", "FLOAT4"),
        ("albedo", "FLOAT_COLOR"),
        ("canopy_normal", "FLOAT_VECTOR"),
        ("ao", "FLOAT"),
        ("opacity", "FLOAT"),
    ):
        attr = pc.attributes.new(name, dtype, "POINT")
        fields = [
            k
            for k in dir(attr.data[0])
            if not k.startswith("__") and k not in ("bl_rna", "rna_type")
        ]
        print(f"  attr '{name}' ({attr.data_type}, {attr.domain}): fields={fields}")
    bpy.data.pointclouds.remove(pc)


def _probe_shader_nodes() -> None:
    print("\n=== Shader Node Sockets ===")
    mat = bpy.data.materials.new("ProbeMat")
    mat.surface_render_method = "DITHERED"
    nt = mat.node_tree
    assert nt is not None
    mix_f = nt.nodes.new("ShaderNodeMix")
    mix_f.data_type = "FLOAT"
    print(
        "ShaderNodeMix FLOAT inputs:",
        [(i, s.identifier, s.type) for i, s in enumerate(mix_f.inputs) if s.enabled],
    )
    print(
        "ShaderNodeMix FLOAT outputs:",
        [(i, s.identifier, s.type) for i, s in enumerate(mix_f.outputs) if s.enabled],
    )
    mix_c = nt.nodes.new("ShaderNodeMix")
    mix_c.data_type = "RGBA"
    mix_c.blend_type = "MULTIPLY"
    print(
        "ShaderNodeMix RGBA inputs:",
        [(i, s.identifier, s.type) for i, s in enumerate(mix_c.inputs) if s.enabled],
    )
    print(
        "ShaderNodeMix RGBA outputs:",
        [(i, s.identifier, s.type) for i, s in enumerate(mix_c.outputs) if s.enabled],
    )
    bpy.data.materials.remove(mat)


def _probe_eevee_relight_and_driver() -> None:
    print("\n=== EEVEE Relighting & Simple-Expression Driver Probe ===")
    scene = bpy.context.scene
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()

    world = bpy.data.worlds.new("ProbeWorld")
    scene.world = world
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
        bg.inputs["Strength"].default_value = 0.0

    cam_data = bpy.data.cameras.new("ProbeCam")
    cam = bpy.data.objects.new("ProbeCam", cam_data)
    scene.collection.objects.link(cam)
    cam.location = (0.0, -5.0, 0.0)
    cam.rotation_euler = (math.pi / 2.0, 0.0, 0.0)
    scene.camera = cam

    root = bpy.data.objects.new("ProbeRoot", None)
    scene.collection.objects.link(root)
    root["lod_d1"] = 15.0
    child = bpy.data.objects.new("ProbeLOD0", None)
    scene.collection.objects.link(child)
    child.parent = root
    fcurve = child.driver_add("hide_viewport")
    drv = fcurve.driver
    drv.type = "SCRIPTED"
    v_dist = drv.variables.new()
    v_dist.name = "dist"
    v_dist.type = "LOC_DIFF"
    v_dist.targets[0].id = root
    v_dist.targets[1].id = cam
    v_d1 = drv.variables.new()
    v_d1.name = "d1"
    v_d1.type = "SINGLE_PROP"
    v_d1.targets[0].id_type = "OBJECT"
    v_d1.targets[0].id = root
    v_d1.targets[0].data_path = '["lod_d1"]'
    drv.expression = "dist >= d1"
    bpy.context.view_layer.update()
    print(f"driver.is_simple_expression={drv.is_simple_expression}, hide_vp@5m={child.hide_viewport}")
    cam.location = (0.0, -25.0, 0.0)
    bpy.context.view_layer.update()
    print(f"hide_vp@25m={child.hide_viewport}")

    # Quick EEVEE relight check on two splats with opposite normals
    cam.location = (0.0, -5.0, 0.0)
    sun_data = bpy.data.lights.new("ProbeSun", type="SUN")
    sun_data.energy = 5.0
    sun = bpy.data.objects.new("ProbeSun", sun_data)
    scene.collection.objects.link(sun)
    sun.rotation_euler = (0.0, -1.2, 0.0)

    pc = bpy.data.pointclouds.new("ProbeSplat")
    pc.type = "GAUSSIAN_SPLAT"
    pc.resize(2)
    pc.attributes["position"].data.foreach_set(
        "vector", np.array([-0.8, 0.0, 0.0, 0.8, 0.0, 0.0], dtype=np.float32)
    )
    pc.attributes.new("scale", "FLOAT_VECTOR", "POINT").data.foreach_set(
        "vector", np.full(6, 0.35, dtype=np.float32)
    )
    pc.attributes.new("rotation", "QUATERNION", "POINT").data.foreach_set(
        "value", np.array([1, 0, 0, 0, 1, 0, 0, 0], dtype=np.float32)
    )
    pc.attributes.new("radiance:base", "FLOAT4", "POINT").data.foreach_set(
        "vector", np.array([0.2, 0.7, 0.2, 1.0, 0.2, 0.7, 0.2, 1.0], dtype=np.float32)
    )
    pc.attributes.new("albedo", "FLOAT_COLOR", "POINT").data.foreach_set(
        "color", np.array([0.2, 0.7, 0.2, 1.0, 0.2, 0.7, 0.2, 1.0], dtype=np.float32)
    )
    pc.attributes.new("canopy_normal", "FLOAT_VECTOR", "POINT").data.foreach_set(
        "vector", np.array([-1.0, 0.0, 0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    )

    mat = bpy.data.materials.new("ProbeRelightMat")
    mat.surface_render_method = "DITHERED"
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.85
    bsdf.inputs["Specular IOR Level"].default_value = 0.05
    a_col = nt.nodes.new("ShaderNodeAttribute")
    a_col.attribute_name = "albedo"
    a_nrm = nt.nodes.new("ShaderNodeAttribute")
    a_nrm.attribute_name = "canopy_normal"
    vxf = nt.nodes.new("ShaderNodeVectorTransform")
    vxf.vector_type = "NORMAL"
    vxf.convert_from = "OBJECT"
    vxf.convert_to = "WORLD"
    nt.links.new(a_col.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(a_nrm.outputs["Vector"], vxf.inputs["Vector"])
    nt.links.new(vxf.outputs["Vector"], bsdf.inputs["Normal"])
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    pc.materials.append(mat)
    splat_obj = bpy.data.objects.new("ProbeSplatObj", pc)
    scene.collection.objects.link(splat_obj)

    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 128
    scene.render.resolution_y = 128
    scene.render.film_transparent = True
    scene.view_settings.view_transform = "Standard"
    with tempfile.TemporaryDirectory(prefix="fsl_probe_") as tmpdir:
        out_path = os.path.join(tmpdir, "relight.png")
        scene.render.filepath = out_path
        bpy.ops.render.render(write_still=True)
        img = bpy.data.images.load(out_path)
        try:
            buf = np.empty(128 * 128 * 4, dtype=np.float32)
            img.pixels.foreach_get(buf)
            arr = buf.reshape((128, 128, 4))
            mask = arr[:, :, 3] > 0.05
            left = arr[:, :64, :3][mask[:, :64]]
            right = arr[:, 64:, :3][mask[:, 64:]]
            print(
                f"EEVEE splats: px={int(mask.sum())}, left_mean={float(left.mean()):.4f}, "
                f"right_mean={float(right.mean()):.4f}"
            )
        finally:
            img.buffers_free()
            bpy.data.images.remove(img)


def main() -> None:
    _probe_environment()
    _probe_pointcloud_schema()
    _probe_shader_nodes()
    _probe_eevee_relight_and_driver()


if __name__ == "__main__":
    main()
