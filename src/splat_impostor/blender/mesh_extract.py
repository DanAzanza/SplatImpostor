"""Evaluated mesh, modifier, normal, vertex-color, and material extraction (Blender 5.3+)."""

import bmesh
import bpy
import numpy as np
from mathutils import Matrix

from ..core.models import (
    NEUTRAL_FALLBACK_ALBEDO,
    AssetPreset,
    MaterialSampleSource,
    MeshTriangleData,
    TextureBuffer,
)

_FOLIAGE_KEYWORDS = ("leaf", "leaves", "foliage", "canopy", "frond", "needle", "bush", "hedge")


def _find_principled_bsdf(mat: bpy.types.Material | None) -> bpy.types.Node | None:
    if mat is None or mat.node_tree is None:
        return None
    for node in mat.node_tree.nodes:
        if node.type == "BSDF_PRINCIPLED":
            return node
    return None


_CHANNEL_SOCKET_MAP = {
    "red": "R",
    "r": "R",
    "green": "G",
    "g": "G",
    "blue": "B",
    "b": "B",
}


def compute_root_and_local_transform(
    eval_obj: bpy.types.Object,
) -> tuple[tuple[float, float, float], tuple[float, float, float], Matrix]:
    """Decompose ``eval_obj.matrix_world`` into root (location, euler) and local_to_root matrix."""
    loc, rot_quat, _scale = eval_obj.matrix_world.decompose()
    rot_euler = rot_quat.to_euler("XYZ")
    root_mat = Matrix.Translation(loc) @ rot_quat.to_matrix().to_4x4()
    local_to_root = root_mat.inverted() @ eval_obj.matrix_world
    return (
        (float(loc.x), float(loc.y), float(loc.z)),
        (float(rot_euler.x), float(rot_euler.y), float(rot_euler.z)),
        local_to_root,
    )


def _trace_image_channel(
    socket: bpy.types.NodeSocket | None,
) -> tuple[bpy.types.Image | None, str, str]:
    """Follow upstream links (up to 4 hops) to locate an Image Texture, output, and channel."""
    if socket is None or not socket.is_linked:
        return None, "", ""
    visited: set[str] = set()
    cur_link = socket.links[0]
    channel_override = ""
    for _ in range(4):
        node = cur_link.from_node
        out_name = cur_link.from_socket.name
        if node.name in visited:
            break
        visited.add(node.name)
        if node.type in {"SEPARATE_COLOR", "SEPRGB"} and not channel_override:
            channel_override = _CHANNEL_SOCKET_MAP.get(out_name.lower(), "")
        if node.type == "TEX_IMAGE":
            return getattr(node, "image", None), out_name, channel_override
        next_link = None
        for inp in node.inputs:
            if inp.is_linked:
                next_link = inp.links[0]
                break
        if next_link is None:
            break
        cur_link = next_link
    return None, "", channel_override


def _trace_image_node(socket: bpy.types.NodeSocket | None) -> tuple[bpy.types.Image | None, str]:
    """Follow upstream links (up to 4 hops) to locate an Image Texture node and output name."""
    img, out_name, _ch = _trace_image_channel(socket)
    return img, out_name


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
    return TextureBuffer(rgba=rgba, is_linear=(colorspace != "sRGB"), origin_bottom_left=True)


def classify_retained_materials(
    obj: bpy.types.Object,
    preset: AssetPreset,
    explicit_retained_names: set[str] | None = None,
) -> set[int]:
    """Return material slot indices to retain as classical mesh geometry.

    - ``SOLID_ASSET`` (without explicit override): retains nothing (100% splatted,
      including meshes with 0 material slots).
    - ``FOLIAGE_HYBRID`` (without explicit override): retains non-foliage slots
      (slots without linked Alpha texture and without foliage naming).
    - Explicit override: strictly honors ``explicit_retained_names``.
    """
    if obj.type != "MESH" or obj.data is None:
        return set()
    if explicit_retained_names is not None:
        return {
            idx
            for idx, slot in enumerate(obj.material_slots)
            if slot.material is not None and slot.material.name in explicit_retained_names
        }
    if preset == AssetPreset.SOLID_ASSET:
        return set()

    retained: set[int] = set()
    for idx, slot in enumerate(obj.material_slots):
        mat = slot.material
        if mat is None:
            continue
        bsdf = _find_principled_bsdf(mat)
        alpha_img, _ = _trace_image_node(bsdf.inputs.get("Alpha")) if bsdf is not None else (None, "")
        low_name = mat.name.lower()
        is_foliage = alpha_img is not None or any(k in low_name for k in _FOLIAGE_KEYWORDS)
        if not is_foliage:
            retained.add(idx)
    return retained


def extract_material_sources(
    obj: bpy.types.Object,
    retained_slot_indices: set[int],
) -> dict[int, MaterialSampleSource]:
    """Build pure-NumPy MaterialSampleSource entries for all non-retained material slots."""
    sources: dict[int, MaterialSampleSource] = {}
    for idx, slot in enumerate(obj.material_slots):
        if idx in retained_slot_indices:
            continue
        mat = slot.material
        if mat is None:
            sources[idx] = MaterialSampleSource(
                material_index=idx,
                name=f"Slot_{idx}",
                base_color_linear=NEUTRAL_FALLBACK_ALBEDO,
            )
            continue

        bsdf = _find_principled_bsdf(mat)
        base_col = NEUTRAL_FALLBACK_ALBEDO
        tex_buf: TextureBuffer | None = None
        alpha_buf: TextureBuffer | None = None
        alpha_from_luma = False
        alpha_channel = ""
        roughness_val = 0.85
        specular_val = 0.50
        metallic_val = 0.0

        if bsdf is not None:
            bc_sock = bsdf.inputs.get("Base Color")
            if bc_sock is not None:
                c = bc_sock.default_value
                al_sock = bsdf.inputs.get("Alpha")
                a_def = float(al_sock.default_value) if al_sock is not None else 1.0
                base_col = (float(c[0]), float(c[1]), float(c[2]), a_def)
                bc_img, _ = _trace_image_node(bc_sock)
                tex_buf = _read_blender_image(bc_img)

                alpha_img, alpha_out, alpha_ch_override = _trace_image_channel(al_sock)
                if alpha_img is not None and (
                    alpha_img != bc_img or alpha_out != "Alpha" or alpha_ch_override
                ):
                    alpha_buf = _read_blender_image(alpha_img)
                    alpha_channel = alpha_ch_override or (
                        "A" if alpha_out == "Alpha" else "LUMA"
                    )
                    alpha_from_luma = alpha_channel == "LUMA"

            r_sock = bsdf.inputs.get("Roughness")
            if r_sock is not None:
                r_img, _r_out = _trace_image_node(r_sock)
                if r_img is not None and int(r_img.size[0]) > 0 and int(r_img.size[1]) > 0:
                    w_r, h_r = int(r_img.size[0]), int(r_img.size[1])
                    r_buf = np.empty(w_r * h_r * 4, dtype=np.float32)
                    try:
                        r_img.pixels.foreach_get(r_buf)
                    finally:
                        try:
                            r_img.buffers_free()
                        except (AttributeError, RuntimeError):
                            pass
                    r_vals = r_buf[0::64]
                    roughness_val = float(np.clip(np.mean(r_vals), 0.15, 0.95))
                else:
                    roughness_val = float(np.clip(float(r_sock.default_value), 0.15, 0.95))

            sp_sock = bsdf.inputs.get("Specular IOR Level")
            if sp_sock is not None:
                specular_val = float(np.clip(float(sp_sock.default_value), 0.05, 0.50))

            m_sock = bsdf.inputs.get("Metallic")
            if m_sock is not None:
                m_img, _m_out = _trace_image_node(m_sock)
                if m_img is not None and int(m_img.size[0]) > 0 and int(m_img.size[1]) > 0:
                    w_m, h_m = int(m_img.size[0]), int(m_img.size[1])
                    m_buf = np.empty(w_m * h_m * 4, dtype=np.float32)
                    try:
                        m_img.pixels.foreach_get(m_buf)
                    finally:
                        try:
                            m_img.buffers_free()
                        except (AttributeError, RuntimeError):
                            pass
                    metallic_val = float(np.clip(np.mean(m_buf[0::64]), 0.0, 1.0))
                else:
                    metallic_val = float(np.clip(float(m_sock.default_value), 0.0, 1.0))

        sources[idx] = MaterialSampleSource(
            material_index=idx,
            name=mat.name,
            base_color_linear=base_col,
            texture=tex_buf,
            alpha_texture=alpha_buf,
            alpha_from_luma=alpha_from_luma,
            alpha_channel=alpha_channel,
            roughness=roughness_val,
            specular_ior_level=specular_val,
            metallic=metallic_val,
        )
    return sources


def _read_active_color_attribute(
    mesh: bpy.types.Mesh,
    sel_verts: np.ndarray,
    sel_loops: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Read active linear RGB color attribute (CORNER or POINT domain) per triangle corner."""
    color_attrs = getattr(mesh, "color_attributes", None)
    if color_attrs is None:
        return None
    active = getattr(color_attrs, "active_color", None)
    if active is None or len(active.data) == 0:
        return None

    count = len(active.data)
    buf = np.empty(count * 4, dtype=np.float32)
    try:
        active.data.foreach_get("color", buf)
    except (AttributeError, RuntimeError):
        return None
    rgba = np.clip(buf.reshape((count, 4))[:, :3], 0.0, 1.0).astype(np.float32)

    if active.domain == "CORNER":
        return rgba[sel_loops[:, 0]], rgba[sel_loops[:, 1]], rgba[sel_loops[:, 2]]
    if active.domain == "POINT":
        return rgba[sel_verts[:, 0]], rgba[sel_verts[:, 1]], rgba[sel_verts[:, 2]]
    return None


def extract_splat_triangles(
    obj: bpy.types.Object,
    depsgraph: bpy.types.Depsgraph,
    retained_slot_indices: set[int],
    vertex_group_name: str = "",
) -> tuple[MeshTriangleData, int]:
    """Extract evaluated triangles to be splatted in object-scale-normalized meter space.

    Handles 0 material slots, active modifiers, corner normals, vertex/color attributes,
    and negative object scale (correcting both normal matrix and triangle winding).
    """
    if obj.type != "MESH" or obj.data is None:
        raise ValueError(f"Object '{obj.name}' is not a mesh object")

    eval_obj = obj.evaluated_get(depsgraph)
    emesh = eval_obj.to_mesh()
    if emesh is None:
        raise RuntimeError(f"Failed to evaluate mesh datablock for '{obj.name}'")

    try:
        emesh.calc_loop_triangles()
        total_tris = len(emesh.loop_triangles)
        if total_tris == 0:
            raise ValueError(f"Evaluated mesh '{obj.name}' contains 0 triangles")

        n_verts = len(emesh.vertices)
        v_co = np.empty(n_verts * 3, dtype=np.float32)
        emesh.vertices.foreach_get("co", v_co)
        v_co = v_co.reshape((n_verts, 3))

        _, _, local_to_root = compute_root_and_local_transform(eval_obj)
        mat_3x3 = np.asarray(local_to_root.to_3x3(), dtype=np.float32)
        trans = np.asarray(local_to_root.to_translation(), dtype=np.float32)
        v_co = (v_co @ mat_3x3.T + trans[None, :]).astype(np.float32)
        neg_det = float(np.linalg.det(mat_3x3.astype(np.float64))) < 0.0
        nrm_mat = np.asarray(
            local_to_root.to_3x3().inverted_safe().transposed(), dtype=np.float32
        )

        uv_data = None
        uv_layer = emesh.uv_layers.active
        if uv_layer is not None:
            uv_buf = np.empty(len(emesh.loops) * 2, dtype=np.float32)
            uv_layer.data.foreach_get("uv", uv_buf)
            uv_data = uv_buf.reshape((len(emesh.loops), 2))

        lt_verts = np.empty(total_tris * 3, dtype=np.int32)
        lt_loops = np.empty(total_tris * 3, dtype=np.int32)
        lt_mats = np.empty(total_tris, dtype=np.int32)
        lt_nrms = np.empty(total_tris * 3, dtype=np.float32)
        emesh.loop_triangles.foreach_get("vertices", lt_verts)
        emesh.loop_triangles.foreach_get("loops", lt_loops)
        emesh.loop_triangles.foreach_get("material_index", lt_mats)
        emesh.loop_triangles.foreach_get("normal", lt_nrms)
        lt_verts = lt_verts.reshape((total_tris, 3))
        lt_loops = lt_loops.reshape((total_tris, 3))
        lt_nrms = lt_nrms.reshape((total_tris, 3))

        # Select every triangle NOT assigned to a retained material slot
        mask = np.ones(total_tris, dtype=bool)
        if retained_slot_indices:
            retained_lut = np.zeros(max(int(np.max(lt_mats)) + 1, 1), dtype=bool)
            for sidx in retained_slot_indices:
                if 0 <= sidx < len(retained_lut):
                    retained_lut[sidx] = True
            mask &= ~retained_lut[lt_mats]

        if vertex_group_name:
            vg = obj.vertex_groups.get(vertex_group_name)
            if vg is not None:
                vg_idx = vg.index
                v_ok = np.zeros(n_verts, dtype=bool)
                for v in emesh.vertices:
                    for g in v.groups:
                        if g.group == vg_idx and g.weight >= 0.5:
                            v_ok[v.index] = True
                            break
                mask &= v_ok[lt_verts[:, 0]] & v_ok[lt_verts[:, 1]] & v_ok[lt_verts[:, 2]]

        sel_verts = lt_verts[mask]
        sel_loops = lt_loops[mask]
        sel_mats = lt_mats[mask].astype(np.int32)
        sel_nrms = lt_nrms[mask] @ nrm_mat.T
        n_len = np.linalg.norm(sel_nrms, axis=1, keepdims=True)
        sel_nrms = np.where(
            n_len > 1e-8,
            sel_nrms / np.maximum(n_len, 1e-8),
            np.array([0.0, 0.0, 1.0], dtype=np.float32),
        ).astype(np.float32)

        if int(sel_verts.shape[0]) == 0:
            raise ValueError(
                f"No triangles left to splat on '{obj.name}'. "
                "Adjust retained materials or vertex group mask."
            )

        # Read evaluated corner normals for accurate smooth/split SURFACE shading
        n0 = n1 = n2 = None
        if hasattr(emesh, "corner_normals") and len(emesh.corner_normals) == len(emesh.loops):
            cn_buf = np.empty(len(emesh.corner_normals) * 3, dtype=np.float32)
            emesh.corner_normals.foreach_get("vector", cn_buf)
            cn = cn_buf.reshape((len(emesh.loops), 3)) @ nrm_mat.T
            cn_len = np.linalg.norm(cn, axis=1, keepdims=True)
            cn = np.where(
                cn_len > 1e-8,
                cn / np.maximum(cn_len, 1e-8),
                np.array([0.0, 0.0, 1.0], dtype=np.float32),
            ).astype(np.float32)
            n0 = cn[sel_loops[:, 0]]
            n1 = cn[sel_loops[:, 1]]
            n2 = cn[sel_loops[:, 2]]

        colors = _read_active_color_attribute(emesh, sel_verts, sel_loops)
        c0, c1, c2 = colors if colors is not None else (None, None, None)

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

        # Negative determinant scale flips triangle winding; swap corners (1, 2) to stay outward
        if neg_det:
            v1, v2 = v2, v1
            uv1, uv2 = uv2, uv1
            if n1 is not None and n2 is not None:
                n1, n2 = n2, n1
            if c1 is not None and c2 is not None:
                c1, c2 = c2, c1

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
                n0=n0,
                n1=n1,
                n2=n2,
                c0=c0,
                c1=c1,
                c2=c2,
            ),
            total_tris,
        )
    finally:
        eval_obj.to_mesh_clear()


def _copy_evaluated_subset(
    emesh: bpy.types.Mesh,
    source_obj: bpy.types.Object,
    local_to_root: Matrix,
    name: str,
    keep_face_fn,
    collection: bpy.types.Collection,
) -> bpy.types.Object | None:
    """Create a transform-applied object copy from evaluated mesh keeping matching faces."""
    neg_det = local_to_root.to_3x3().determinant() < 0.0

    bm = bmesh.new()
    try:
        bm.from_mesh(emesh)
        bm.faces.ensure_lookup_table()
        to_delete = [f for f in bm.faces if not keep_face_fn(f.material_index)]
        if len(to_delete) == len(bm.faces):
            return None
        if to_delete:
            bmesh.ops.delete(bm, geom=to_delete, context="FACES")
        bmesh.ops.transform(bm, matrix=local_to_root, verts=bm.verts)
        if neg_det and len(bm.faces) > 0:
            bmesh.ops.reverse_faces(bm, faces=list(bm.faces))
        out_mesh = bpy.data.meshes.new(name)
        bm.to_mesh(out_mesh)
    finally:
        bm.free()

    # CRITICAL: append original Main-DB material pointers from source_obj.material_slots
    # (never emesh.materials from evaluated CoW mesh, which frees on to_mesh_clear()!).
    for slot in source_obj.material_slots:
        out_mesh.materials.append(slot.material)
    out_obj = bpy.data.objects.new(name, out_mesh)
    out_obj.matrix_world.identity()
    collection.objects.link(out_obj)
    return out_obj


def build_evaluated_lod0_and_retained(
    source_obj: bpy.types.Object,
    depsgraph: bpy.types.Depsgraph,
    retained_slot_indices: set[int],
    root_name: str,
    collection: bpy.types.Collection,
    retained_decimate_ratio: float = 1.0,
) -> tuple[bpy.types.Object | None, bpy.types.Object]:
    """Create modifier-evaluated ``LOD0`` and optional ``Retained`` mesh objects."""
    eval_obj = source_obj.evaluated_get(depsgraph)
    emesh = eval_obj.to_mesh()
    if emesh is None:
        raise RuntimeError(f"Failed to evaluate mesh datablock for '{source_obj.name}'")

    _, _, local_to_root = compute_root_and_local_transform(eval_obj)
    retained_obj: bpy.types.Object | None = None
    try:
        if retained_slot_indices:
            retained_obj = _copy_evaluated_subset(
                emesh,
                source_obj,
                local_to_root,
                f"{root_name}_Retained",
                lambda mi: mi in retained_slot_indices,
                collection,
            )
            if retained_obj is not None and 0.05 <= retained_decimate_ratio < 0.999:
                dec = retained_obj.modifiers.new("RetainedDecimate", type="DECIMATE")
                dec.ratio = float(retained_decimate_ratio)

        lod0_obj = _copy_evaluated_subset(
            emesh,
            source_obj,
            local_to_root,
            f"{root_name}_LOD0",
            lambda mi: mi not in retained_slot_indices,
            collection,
        )
        if lod0_obj is None:
            if retained_obj is not None:
                ret_data = retained_obj.data
                bpy.data.objects.remove(retained_obj, do_unlink=True)
                if ret_data is not None and ret_data.users == 0:
                    bpy.data.meshes.remove(ret_data)
            raise ValueError(
                f"LOD0 extraction produced an empty mesh for '{source_obj.name}'"
            )
        return retained_obj, lod0_obj
    finally:
        eval_obj.to_mesh_clear()


def build_shadow_proxy_mesh(
    lod0_obj: bpy.types.Object,
    root_name: str,
    bbox_diagonal: float,
    collection: bpy.types.Collection,
    view_layer: bpy.types.ViewLayer,
    target_tris: int = 300,
) -> bpy.types.Object | None:
    """Build an invisible inward-shrunk low-poly mesh that casts clean shadows on meshes."""
    if lod0_obj.type != "MESH" or lod0_obj.data is None:
        return None
    src_mesh = lod0_obj.data
    if len(src_mesh.polygons) < 4:
        return None

    src_mesh.calc_loop_triangles()
    n_tris = len(src_mesh.loop_triangles)

    temp_mesh = src_mesh.copy()
    temp_mesh.materials.clear()
    temp_obj = bpy.data.objects.new(f"{root_name}_ShadowProxyTmp", temp_mesh)
    temp_obj.matrix_world.identity()
    collection.objects.link(temp_obj)
    try:
        if n_tris > target_tris:
            mod_dec = temp_obj.modifiers.new("ProxyDecimate", type="DECIMATE")
            mod_dec.ratio = float(max(0.005, min(1.0, float(target_tris) / float(n_tris))))
        shrink = max(0.003, float(bbox_diagonal) * 0.018)
        mod_disp = temp_obj.modifiers.new("ProxyShrink", type="DISPLACE")
        mod_disp.strength = -shrink
        mod_disp.mid_level = 0.0

        view_layer.update()
        depsgraph = getattr(view_layer, "depsgraph", None)
        if depsgraph is None and bpy.context is not None:
            depsgraph = bpy.context.evaluated_depsgraph_get()
        if depsgraph is None:
            return None
        eval_obj = temp_obj.evaluated_get(depsgraph)
        emesh = eval_obj.to_mesh()
        if emesh is None:
            return None
        try:
            proxy_mesh = emesh.copy()
            proxy_mesh.name = f"{root_name}_ShadowProxy"
            proxy_mesh.materials.clear()
        finally:
            eval_obj.to_mesh_clear()
    finally:
        bpy.data.objects.remove(temp_obj, do_unlink=True)
        if temp_mesh.users == 0:
            bpy.data.meshes.remove(temp_mesh)

    if len(proxy_mesh.polygons) == 0:
        bpy.data.meshes.remove(proxy_mesh)
        return None

    proxy_obj = bpy.data.objects.new(f"{root_name}_ShadowProxy", proxy_mesh)
    proxy_obj.matrix_world.identity()
    proxy_obj.visible_camera = False
    proxy_obj.visible_diffuse = False
    proxy_obj.visible_glossy = False
    proxy_obj.visible_transmission = False
    proxy_obj.visible_volume_scatter = False
    proxy_obj.visible_shadow = True
    collection.objects.link(proxy_obj)
    return proxy_obj
