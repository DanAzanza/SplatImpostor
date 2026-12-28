"""Non-destructive mesh, UV, material, and texture extraction for Blender 5.3+."""

import bmesh
import bpy
import numpy as np

from ..core.types import MaterialSampleSource, MeshTriangleData, TextureBuffer

_FOLIAGE_KEYWORDS = ("leaf", "leaves", "foliage", "canopy", "frond", "needle", "bush", "hedge")


def _find_principled_bsdf(mat: bpy.types.Material | None) -> bpy.types.Node | None:
    if mat is None or mat.node_tree is None:
        return None
    for node in mat.node_tree.nodes:
        if node.type == "BSDF_PRINCIPLED":
            return node
    return None


def _trace_image_node(socket: bpy.types.NodeSocket | None) -> tuple[bpy.types.Image | None, str]:
    """Follow upstream links (up to 4 hops) to locate an Image Texture node and socket name."""
    if socket is None or not socket.is_linked:
        return None, ""
    visited: set[str] = set()
    cur_link = socket.links[0]
    for _ in range(4):
        node = cur_link.from_node
        out_name = cur_link.from_socket.name
        if node.name in visited:
            break
        visited.add(node.name)
        if node.type == "TEX_IMAGE":
            img = getattr(node, "image", None)
            return img, out_name
        # Follow first linked input socket if passing through a color/math node
        next_link = None
        for inp in node.inputs:
            if inp.is_linked:
                next_link = inp.links[0]
                break
        if next_link is None:
            break
        cur_link = next_link
    return None, ""


def _read_blender_image(img: bpy.types.Image | None) -> TextureBuffer | None:
    if img is None:
        return None
    w, h = int(img.size[0]), int(img.size[1])
    if w <= 0 or h <= 0:
        return None
    buf = np.empty(w * h * 4, dtype=np.float32)
    try:
        img.pixels.foreach_get(buf)
    finally:
        try:
            img.buffers_free()
        except (AttributeError, RuntimeError):
            pass
    rgba = buf.reshape((h, w, 4)).copy()
    colorspace = img.colorspace_settings.name if img.colorspace_settings is not None else "sRGB"
    is_linear = colorspace != "sRGB"
    # Blender Image.pixels is bottom-to-top (row 0 == V=0.0)
    return TextureBuffer(rgba=rgba, is_linear=is_linear, origin_bottom_left=True)


def classify_foliage_materials(
    obj: bpy.types.Object,
    explicit_names: set[str] | None = None,
) -> set[int]:
    """Return material slot indices classified as foliage.

    If ``explicit_names`` is provided (even if empty), strictly honors the user selection.
    Otherwise auto-detects slots with linked Alpha textures or foliage naming.
    """
    if obj.type != "MESH" or obj.data is None:
        return set()
    slots: set[int] = set()
    for idx, slot in enumerate(obj.material_slots):
        mat = slot.material
        if mat is None:
            continue
        if explicit_names is not None:
            if mat.name in explicit_names:
                slots.add(idx)
            continue
        bsdf = _find_principled_bsdf(mat)
        alpha_img, _ = _trace_image_node(bsdf.inputs.get("Alpha")) if bsdf is not None else (None, "")
        low_name = mat.name.lower()
        if alpha_img is not None or any(k in low_name for k in _FOLIAGE_KEYWORDS):
            slots.add(idx)
    return slots


def extract_material_sources(
    obj: bpy.types.Object,
    foliage_slot_indices: set[int],
) -> dict[int, MaterialSampleSource]:
    """Build pure-NumPy MaterialSampleSource entries for each foliage material slot."""
    sources: dict[int, MaterialSampleSource] = {}
    for idx in sorted(foliage_slot_indices):
        if idx < 0 or idx >= len(obj.material_slots):
            continue
        mat = obj.material_slots[idx].material
        if mat is None:
            sources[idx] = MaterialSampleSource(material_index=idx, name=f"Slot_{idx}")
            continue
        bsdf = _find_principled_bsdf(mat)
        base_col = (0.18, 0.35, 0.08, 1.0)
        tex_buf: TextureBuffer | None = None
        alpha_buf: TextureBuffer | None = None
        alpha_from_luma = False

        if bsdf is not None:
            bc_sock = bsdf.inputs.get("Base Color")
            if bc_sock is not None:
                c = bc_sock.default_value
                al_sock = bsdf.inputs.get("Alpha")
                a_def = float(al_sock.default_value) if al_sock is not None else 1.0
                base_col = (float(c[0]), float(c[1]), float(c[2]), a_def)
                bc_img, _ = _trace_image_node(bc_sock)
                tex_buf = _read_blender_image(bc_img)

                alpha_img, alpha_out = _trace_image_node(al_sock)
                if alpha_img is not None and (alpha_img != bc_img or alpha_out != "Alpha"):
                    alpha_buf = _read_blender_image(alpha_img)
                    alpha_from_luma = alpha_out != "Alpha"

        sources[idx] = MaterialSampleSource(
            material_index=idx,
            name=mat.name,
            base_color_linear=base_col,
            texture=tex_buf,
            alpha_texture=alpha_buf,
            alpha_from_luma=alpha_from_luma,
        )
    return sources


def extract_foliage_triangles(
    obj: bpy.types.Object,
    depsgraph: bpy.types.Depsgraph,
    foliage_slot_indices: set[int],
    vertex_group_name: str = "",
) -> tuple[MeshTriangleData, int]:
    """Extract foliage loop triangles in object-scale-normalized meter space.

    Returns ``(MeshTriangleData, total_lod0_triangle_count)``.
    """
    if obj.type != "MESH" or obj.data is None:
        raise ValueError(f"Object '{obj.name}' is not a mesh object")
    if not foliage_slot_indices:
        raise ValueError(f"No foliage material slots selected on '{obj.name}'")

    eval_obj = obj.evaluated_get(depsgraph)
    mesh = eval_obj.to_mesh()
    if mesh is None:
        raise RuntimeError(f"Failed to evaluate mesh datablock for '{obj.name}'")

    try:
        mesh.calc_loop_triangles()
        total_tris = len(mesh.loop_triangles)
        if total_tris == 0:
            raise ValueError(f"Evaluated mesh '{obj.name}' contains 0 triangles")

        # Optional vertex group mask (all vertices of a triangle must have weight >= 0.5)
        vg_idx = -1
        if vertex_group_name:
            vg = obj.vertex_groups.get(vertex_group_name)
            if vg is not None:
                vg_idx = vg.index

        n_verts = len(mesh.vertices)
        v_co = np.empty(n_verts * 3, dtype=np.float32)
        mesh.vertices.foreach_get("co", v_co)
        v_co = v_co.reshape((n_verts, 3))
        # Bake object scale into local meter coordinates (avoid non-uniform scale distortion)
        obj_scale = np.array(
            [float(obj.scale[0]), float(obj.scale[1]), float(obj.scale[2])], dtype=np.float32
        )
        v_co *= obj_scale[None, :]

        inv_scale = np.where(np.abs(obj_scale) > 1e-6, 1.0 / obj_scale, 1.0).astype(np.float32)

        uv_layer = mesh.uv_layers.active
        uv_data = None
        if uv_layer is not None:
            uv_buf = np.empty(len(mesh.loops) * 2, dtype=np.float32)
            uv_layer.data.foreach_get("uv", uv_buf)
            uv_data = uv_buf.reshape((len(mesh.loops), 2))

        lt_verts = np.empty(total_tris * 3, dtype=np.int32)
        lt_loops = np.empty(total_tris * 3, dtype=np.int32)
        lt_mats = np.empty(total_tris, dtype=np.int32)
        lt_nrms = np.empty(total_tris * 3, dtype=np.float32)
        mesh.loop_triangles.foreach_get("vertices", lt_verts)
        mesh.loop_triangles.foreach_get("loops", lt_loops)
        mesh.loop_triangles.foreach_get("material_index", lt_mats)
        mesh.loop_triangles.foreach_get("normal", lt_nrms)
        lt_verts = lt_verts.reshape((total_tris, 3))
        lt_loops = lt_loops.reshape((total_tris, 3))
        lt_nrms = lt_nrms.reshape((total_tris, 3))

        foliage_lut = np.zeros(max(int(np.max(lt_mats)) + 1, 1), dtype=bool)
        for sidx in foliage_slot_indices:
            if 0 <= sidx < len(foliage_lut):
                foliage_lut[sidx] = True
        mask = foliage_lut[lt_mats]

        if vg_idx >= 0:
            v_ok = np.zeros(n_verts, dtype=bool)
            for v in mesh.vertices:
                for g in v.groups:
                    if g.group == vg_idx and g.weight >= 0.5:
                        v_ok[v.index] = True
                        break
            mask &= v_ok[lt_verts[:, 0]] & v_ok[lt_verts[:, 1]] & v_ok[lt_verts[:, 2]]

        sel_verts = lt_verts[mask]
        sel_loops = lt_loops[mask]
        sel_mats = lt_mats[mask].astype(np.int32)
        sel_nrms = lt_nrms[mask] * inv_scale[None, :]
        n_len = np.linalg.norm(sel_nrms, axis=1, keepdims=True)
        sel_nrms = np.where(
            n_len > 1e-8,
            sel_nrms / np.maximum(n_len, 1e-8),
            np.array([0.0, 0.0, 1.0], dtype=np.float32),
        ).astype(np.float32)

        if int(sel_verts.shape[0]) == 0:
            raise ValueError(
                f"Selected foliage materials/vertex group matched 0 triangles on '{obj.name}'"
            )

        v0 = v_co[sel_verts[:, 0]]
        v1 = v_co[sel_verts[:, 1]]
        v2 = v_co[sel_verts[:, 2]]

        if uv_data is not None:
            uv0 = uv_data[sel_loops[:, 0]]
            uv1 = uv_data[sel_loops[:, 1]]
            uv2 = uv_data[sel_loops[:, 2]]
        else:
            default_uv = np.full((int(sel_verts.shape[0]), 2), 0.5, dtype=np.float32)
            uv0, uv1, uv2 = default_uv, default_uv.copy(), default_uv.copy()

        return (
            MeshTriangleData(
                v0=v0,
                v1=v1,
                v2=v2,
                uv0=uv0,
                uv1=uv1,
                uv2=uv2,
                face_normals=sel_nrms,
                material_indices=sel_mats,
            ),
            total_tris,
        )
    finally:
        eval_obj.to_mesh_clear()


def _create_filtered_mesh_copy(
    source_obj: bpy.types.Object,
    name: str,
    keep_mat_indices: set[int],
    collection: bpy.types.Collection,
) -> bpy.types.Object | None:
    """Create a scale-applied mesh duplicate keeping only specified material slots."""
    src_mesh = source_obj.data
    if src_mesh is None:
        return None
    bm = bmesh.new()
    try:
        bm.from_mesh(src_mesh)
        bm.faces.ensure_lookup_table()
        to_delete = [f for f in bm.faces if f.material_index not in keep_mat_indices]
        if len(to_delete) == len(bm.faces):
            return None
        if to_delete:
            bmesh.ops.delete(bm, geom=to_delete, context="FACES")
        # Bake source object scale into local vertex coordinates
        sx, sy, sz = float(source_obj.scale[0]), float(source_obj.scale[1]), float(source_obj.scale[2])
        if abs(sx - 1.0) > 1e-6 or abs(sy - 1.0) > 1e-6 or abs(sz - 1.0) > 1e-6:
            for v in bm.verts:
                v.co.x *= sx
                v.co.y *= sy
                v.co.z *= sz
        out_mesh = bpy.data.meshes.new(name)
        bm.to_mesh(out_mesh)
    finally:
        bm.free()

    for slot in source_obj.material_slots:
        out_mesh.materials.append(slot.material)
    out_obj = bpy.data.objects.new(name, out_mesh)
    out_obj.matrix_world.identity()
    collection.objects.link(out_obj)
    return out_obj


def split_trunk_and_foliage_meshes(
    source_obj: bpy.types.Object,
    foliage_slot_indices: set[int],
    root_name: str,
    collection: bpy.types.Collection,
    trunk_decimate_ratio: float = 1.0,
) -> tuple[bpy.types.Object | None, bpy.types.Object]:
    """Non-destructively split a mesh into Trunk and Foliage LOD0 objects.

    The original ``source_obj`` datablock stays intact (only hidden from
    viewport/render) so there is zero Z-fighting against generated LODs.
    """
    all_slots = set(range(len(source_obj.material_slots)))
    trunk_slots = all_slots - foliage_slot_indices

    trunk_obj = None
    if trunk_slots:
        trunk_obj = _create_filtered_mesh_copy(
            source_obj, f"{root_name}_Trunk", trunk_slots, collection
        )
        if trunk_obj is not None and 0.05 <= trunk_decimate_ratio < 0.999:
            dec = trunk_obj.modifiers.new("TrunkDecimate", type="DECIMATE")
            dec.ratio = float(trunk_decimate_ratio)

    foliage_obj = _create_filtered_mesh_copy(
        source_obj, f"{root_name}_Foliage_LOD0", foliage_slot_indices, collection
    )
    if foliage_obj is None:
        raise ValueError(
            f"Foliage extraction produced an empty mesh for '{source_obj.name}'"
        )

    return trunk_obj, foliage_obj
