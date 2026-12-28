"""Dynamic Sun-relightable EEVEE material for Blender 5.3+ Gaussian Splat LODs."""

import bpy


def create_relighting_material(
    name: str,
    ao_strength: float = 0.35,
    roughness: float = 0.85,
    specular_ior_level: float = 0.05,
) -> bpy.types.Material:
    """Create or rebuild a dynamically relightable foliage splat material (no emission).

    Verified Blender 5.3.1 invariants:
      - ``surface_render_method = "DITHERED"`` (``"BLENDED"`` with unlinked Alpha renders 0 px).
      - ``Principled BSDF.Alpha`` stays UNLINKED so ``radiance:base.w`` is not squared.
      - ``Emission Strength = 0.0`` so splats react strictly to scene lights.
      - ``canopy_normal`` is transformed from OBJECT to WORLD space using ``NORMAL`` mode.
    """
    existing = bpy.data.materials.get(name)
    mat = existing if existing is not None else bpy.data.materials.new(name)
    mat.surface_render_method = "DITHERED"

    nt = mat.node_tree
    if nt is None:
        raise RuntimeError(f"Material '{name}' has no node_tree")
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (620, 0)

    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (320, 0)
    bsdf.inputs["Roughness"].default_value = float(roughness)
    bsdf.inputs["Specular IOR Level"].default_value = float(specular_ior_level)
    bsdf.inputs["Emission Strength"].default_value = 0.0

    attr_albedo = nt.nodes.new("ShaderNodeAttribute")
    attr_albedo.location = (-360, 180)
    attr_albedo.attribute_name = "albedo"

    attr_ao = nt.nodes.new("ShaderNodeAttribute")
    attr_ao.location = (-360, -20)
    attr_ao.attribute_name = "ao"

    # Blender 5.3.1 ShaderNodeMix FLOAT sockets: 0=Factor_Float, 2=A_Float, 3=B_Float -> 0=Result_Float
    ao_mix = nt.nodes.new("ShaderNodeMix")
    ao_mix.location = (-120, -20)
    ao_mix.data_type = "FLOAT"
    ao_mix.inputs[0].default_value = float(max(0.0, min(1.0, ao_strength)))
    ao_mix.inputs[2].default_value = 1.0

    # Blender 5.3.1 ShaderNodeMix RGBA sockets: 0=Factor_Float, 6=A_Color, 7=B_Color -> 2=Result_Color
    col_mul = nt.nodes.new("ShaderNodeMix")
    col_mul.location = (100, 140)
    col_mul.data_type = "RGBA"
    col_mul.blend_type = "MULTIPLY"
    col_mul.inputs[0].default_value = 1.0

    attr_normal = nt.nodes.new("ShaderNodeAttribute")
    attr_normal.location = (-360, -240)
    attr_normal.attribute_name = "canopy_normal"

    vxf = nt.nodes.new("ShaderNodeVectorTransform")
    vxf.location = (-120, -240)
    vxf.vector_type = "NORMAL"
    vxf.convert_from = "OBJECT"
    vxf.convert_to = "WORLD"

    nrm_norm = nt.nodes.new("ShaderNodeVectorMath")
    nrm_norm.location = (100, -240)
    nrm_norm.operation = "NORMALIZE"

    nt.links.new(attr_ao.outputs["Factor"], ao_mix.inputs[3])
    nt.links.new(attr_albedo.outputs["Color"], col_mul.inputs[6])
    nt.links.new(ao_mix.outputs[0], col_mul.inputs[7])
    nt.links.new(col_mul.outputs[2], bsdf.inputs["Base Color"])

    nt.links.new(attr_normal.outputs["Vector"], vxf.inputs["Vector"])
    nt.links.new(vxf.outputs["Vector"], nrm_norm.inputs[0])
    nt.links.new(nrm_norm.outputs["Vector"], bsdf.inputs["Normal"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat
