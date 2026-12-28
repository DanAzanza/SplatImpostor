"""Deterministic synthetic fixtures for SplatImpostor headless Blender tests."""

import math

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector


def _generate_leaf_sprig_rgba(size: int = 256, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    u = xx / float(size - 1)
    v = yy / float(size - 1)

    rgba = np.zeros((size, size, 4), dtype=np.float32)
    leaves = [
        (0.50, 0.72, 0.14, 0.24, 0.05, (0.20, 0.48, 0.11)),
        (0.30, 0.58, 0.13, 0.22, 0.65, (0.16, 0.41, 0.09)),
        (0.70, 0.56, 0.13, 0.22, -0.60, (0.23, 0.52, 0.12)),
        (0.28, 0.34, 0.12, 0.20, 1.05, (0.14, 0.36, 0.08)),
        (0.72, 0.34, 0.12, 0.20, -1.00, (0.18, 0.45, 0.10)),
        (0.46, 0.42, 0.15, 0.23, 0.22, (0.25, 0.55, 0.13)),
        (0.56, 0.26, 0.12, 0.19, -0.30, (0.17, 0.43, 0.10)),
    ]
    for cx, cy, rx, ry, angle, base_col in leaves:
        du = u - cx
        dv = v - cy
        ca, sa = math.cos(angle), math.sin(angle)
        lu = du * ca - dv * sa
        lv = du * sa + dv * ca
        taper = np.clip(1.0 - 0.38 * (lv / ry), 0.35, 1.35)
        inside = ((lu / (rx * taper)) ** 2 + (lv / ry) ** 2) <= 1.0
        midrib = np.exp(-((lu / (rx * 0.12)) ** 2)) * 0.12
        grad = np.clip(0.85 + 0.30 * (lv / ry), 0.70, 1.15)
        noise = rng.uniform(-0.025, 0.025, size=(size, size)).astype(np.float32)
        for c_idx in range(3):
            ch = base_col[c_idx] * grad + (0.04 if c_idx == 1 else 0.015) * midrib + noise
            rgba[..., c_idx] = np.where(inside, np.clip(ch, 0.02, 0.95), rgba[..., c_idx])
        rgba[..., 3] = np.where(inside, 1.0, rgba[..., 3])

    stem = (np.abs(u - 0.50) < 0.018) & (v >= 0.06) & (v <= 0.58)
    rgba[stem, 0] = 0.26
    rgba[stem, 1] = 0.18
    rgba[stem, 2] = 0.10
    rgba[stem, 3] = 1.0
    return rgba


def _add_tapered_limb(
    bm: bmesh.types.BMesh,
    start: Vector,
    end: Vector,
    r_start: float,
    r_end: float,
    segments: int,
    mat_index: int,
) -> None:
    direction = end - start
    if direction.length < 1e-5:
        return
    rot_mat = Vector((0.0, 0.0, 1.0)).rotation_difference(direction.normalized()).to_matrix().to_4x4()
    ring_bot, ring_top = [], []
    for i in range(segments):
        ang = (2.0 * math.pi * i) / float(segments)
        ca, sa = math.cos(ang), math.sin(ang)
        ring_bot.append(bm.verts.new(start + (rot_mat @ Vector((r_start * ca, r_start * sa, 0.0)))))
        ring_top.append(bm.verts.new(end + (rot_mat @ Vector((r_end * ca, r_end * sa, 0.0)))))
    for i in range(segments):
        ni = (i + 1) % segments
        f = bm.faces.new((ring_bot[i], ring_bot[ni], ring_top[ni], ring_top[i]))
        f.material_index = mat_index
        f.smooth = True
    f_top = bm.faces.new(ring_top)
    f_top.material_index = mat_index
    f_bot = bm.faces.new(list(reversed(ring_bot)))
    f_bot.material_index = mat_index


def create_foliage_hybrid_tree(
    scene: bpy.types.Scene,
    name: str = "TestTree",
    leaf_card_count: int = 200,
    seed: int = 42,
) -> bpy.types.Object:
    """Create the deterministic hybrid test tree (Trunk + 200 alpha-masked leaf cards)."""
    rng = np.random.default_rng(seed)

    mat_trunk = bpy.data.materials.new(f"{name}_Trunk")
    bsdf_t = next(n for n in mat_trunk.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf_t.inputs["Base Color"].default_value = (0.14, 0.08, 0.04, 1.0)
    bsdf_t.inputs["Roughness"].default_value = 0.90
    bsdf_t.inputs["Specular IOR Level"].default_value = 0.05

    tex_size = 256
    leaf_rgba = _generate_leaf_sprig_rgba(size=tex_size, seed=seed)
    img = bpy.data.images.new(f"{name}_LeafTex", width=tex_size, height=tex_size, alpha=True)
    img.colorspace_settings.name = "sRGB"
    img.pixels.foreach_set(np.ascontiguousarray(leaf_rgba, dtype=np.float32).ravel())
    img.pack()

    mat_foliage = bpy.data.materials.new(f"{name}_Foliage")
    mat_foliage.surface_render_method = "DITHERED"
    nt_f = mat_foliage.node_tree
    bsdf_f = next(n for n in nt_f.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf_f.inputs["Roughness"].default_value = 0.85
    bsdf_f.inputs["Specular IOR Level"].default_value = 0.05
    tex_node = nt_f.nodes.new("ShaderNodeTexImage")
    tex_node.location = (-320, 120)
    tex_node.image = img
    nt_f.links.new(tex_node.outputs["Color"], bsdf_f.inputs["Base Color"])
    nt_f.links.new(tex_node.outputs["Alpha"], bsdf_f.inputs["Alpha"])

    bm = bmesh.new()
    try:
        uv_layer = bm.loops.layers.uv.new("UVMap")
        _add_tapered_limb(bm, Vector((0.0, 0.0, 0.0)), Vector((0.0, 0.0, 3.2)), 0.24, 0.10, 10, 0)
        branches = [
            (Vector((0.0, 0.0, 2.0)), Vector((1.05, 0.55, 3.55)), 0.11, 0.04),
            (Vector((0.0, 0.0, 2.2)), Vector((-1.00, 0.45, 3.70)), 0.10, 0.04),
            (Vector((0.0, 0.0, 2.3)), Vector((0.35, -1.05, 3.60)), 0.10, 0.04),
            (Vector((0.0, 0.0, 2.45)), Vector((-0.45, -0.85, 4.10)), 0.09, 0.035),
        ]
        for b_start, b_end, r0, r1 in branches:
            _add_tapered_limb(bm, b_start, b_end, r0, r1, 8, 0)

        lobes = [
            (np.array([0.0, 0.0, 4.25]), np.array([0.95, 0.95, 0.72])),
            (np.array([0.95, 0.45, 3.60]), np.array([0.75, 0.70, 0.58])),
            (np.array([-0.90, 0.40, 3.70]), np.array([0.78, 0.72, 0.60])),
            (np.array([0.25, -0.92, 3.55]), np.array([0.72, 0.68, 0.55])),
            (np.array([-0.38, -0.72, 4.05]), np.array([0.68, 0.65, 0.55])),
        ]
        local_corners = [
            Vector((-0.5, 0.0, -0.5)),
            Vector((0.5, 0.0, -0.5)),
            Vector((0.5, 0.0, 0.5)),
            Vector((-0.5, 0.0, 0.5)),
        ]
        quad_uvs = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]

        for i in range(leaf_card_count):
            lobe_c, lobe_r = lobes[i % len(lobes)]
            vec = rng.normal(size=3)
            vec /= max(float(np.linalg.norm(vec)), 1e-6)
            rad = float(rng.uniform(0.30, 1.0) ** 0.55)
            pos = Vector((lobe_c + vec * lobe_r * rad).tolist())
            card_size = float(rng.uniform(0.62, 0.96))
            rot = Euler(
                (float(rng.uniform(0.0, math.tau)), float(rng.uniform(0.0, math.tau)), float(rng.uniform(0.0, math.tau))),
                "XYZ",
            ).to_matrix().to_4x4()
            xf = Matrix.Translation(pos) @ rot @ Matrix.Scale(card_size, 4)
            verts = [bm.verts.new(xf @ c) for c in local_corners]
            face = bm.faces.new(verts)
            face.material_index = 1
            face.smooth = False
            for loop, uv in zip(face.loops, quad_uvs):
                loop[uv_layer].uv = uv

        mesh = bpy.data.meshes.new(name)
        bm.to_mesh(mesh)
    finally:
        bm.free()

    mesh.materials.append(mat_trunk)
    mesh.materials.append(mat_foliage)
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    return obj


def create_solid_prop_fixture(
    scene: bpy.types.Scene,
    name: str = "SolidProp",
) -> bpy.types.Object:
    """Create a ~0.3m beveled L-shaped hard-surface prop with Mirror + Array + Color Attribute."""
    bm = bmesh.new()
    try:
        # Lower wide base on [0, 0.09] so Mirror(X) forms a closed stepped profile
        bmesh.ops.create_cube(
            bm,
            size=1.0,
            matrix=Matrix.Translation((0.045, 0.0, 0.04)) @ Matrix.Diagonal((0.09, 0.08, 0.08, 1.0)),
        )
        # Upper stepped turret on [0, 0.055]
        bmesh.ops.create_cube(
            bm,
            size=1.0,
            matrix=Matrix.Translation((0.0275, 0.0, 0.115)) @ Matrix.Diagonal((0.055, 0.08, 0.07, 1.0)),
        )
        bmesh.ops.bevel(
            bm,
            geom=list(bm.edges),
            offset=0.010,
            segments=2,
            affect="EDGES",
            clamp_overlap=True,
        )
        mesh = bpy.data.meshes.new(name)
        bm.to_mesh(mesh)
    finally:
        bm.free()

    # Vivid multi-tone CORNER FLOAT_COLOR attribute (no image texture)
    col_attr = mesh.color_attributes.new("Col", "FLOAT_COLOR", "CORNER")
    n_loops = len(mesh.loops)
    colors = np.empty((n_loops, 4), dtype=np.float32)
    for poly in mesh.polygons:
        c = poly.center
        if c.z > 0.11:
            rgba = (0.78, 0.42, 0.12, 1.0)  # warm amber top
        elif c.x > 0.05:
            rgba = (0.16, 0.44, 0.72, 1.0)  # steel blue outer
        else:
            rgba = (0.62, 0.22, 0.20, 1.0)  # terracotta inner
        for li in poly.loop_indices:
            colors[li] = rgba
    col_attr.data.foreach_set("color", colors.ravel())
    mesh.color_attributes.active_color = col_attr

    mat = bpy.data.materials.new(f"{name}_VColMat")
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Roughness"].default_value = 0.75
    bsdf.inputs["Specular IOR Level"].default_value = 0.15
    attr_node = nt.nodes.new("ShaderNodeAttribute")
    attr_node.location = (-280, 120)
    attr_node.attribute_name = "Col"
    nt.links.new(attr_node.outputs["Color"], bsdf.inputs["Base Color"])
    mesh.materials.append(mat)

    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)

    # Active Mirror (X) + Array (Y) modifiers prove evaluated modifier handling
    mod_mirror = obj.modifiers.new("MirrorX", type="MIRROR")
    mod_mirror.use_axis[0] = True
    mod_mirror.use_clip = True

    mod_array = obj.modifiers.new("ArrayY", type="ARRAY")
    mod_array.count = 2
    mod_array.use_relative_offset = False
    mod_array.use_constant_offset = True
    mod_array.constant_offset_displace = (0.0, 0.11, 0.0)
    return obj


def create_bare_mesh_fixture(
    scene: bpy.types.Scene,
    name: str = "BareMesh",
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> bpy.types.Object:
    """Create a 2.0m Icosphere with 0 material slots (optional negative scale test)."""
    bm = bmesh.new()
    try:
        bmesh.ops.create_icosphere(bm, subdivisions=2, radius=1.0)
        mesh = bpy.data.meshes.new(name)
        bm.to_mesh(mesh)
    finally:
        bm.free()
    obj = bpy.data.objects.new(name, mesh)
    obj.scale = scale
    scene.collection.objects.link(obj)
    return obj
