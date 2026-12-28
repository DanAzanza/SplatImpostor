"""Native Blender 5.3+ PointCloud GAUSSIAN_SPLAT builder & reader."""

import bpy
import numpy as np

from ..core.models import SplatCloud


def create_splat_pointcloud_object(
    name: str,
    cloud: SplatCloud,
    material: bpy.types.Material,
    collection: bpy.types.Collection,
    cast_shadows: bool = False,
    cycles_opacity_boost: float = 2.5,
) -> bpy.types.Object:
    """Create a native Blender 5.3+ 3D Gaussian Splat PointCloud object from a SplatCloud."""
    n = cloud.count
    pc = bpy.data.pointclouds.new(name)
    pc.type = "GAUSSIAN_SPLAT"
    pc.resize(n)

    pc.attributes["position"].data.foreach_set(
        "vector", np.ascontiguousarray(cloud.positions, dtype=np.float32).ravel()
    )
    pc.attributes.new("scale", "FLOAT_VECTOR", "POINT").data.foreach_set(
        "vector", np.ascontiguousarray(cloud.scales, dtype=np.float32).ravel()
    )
    pc.attributes.new("rotation", "QUATERNION", "POINT").data.foreach_set(
        "value", np.ascontiguousarray(cloud.rotations, dtype=np.float32).ravel()
    )

    radiance = np.empty((n, 4), dtype=np.float32)
    radiance[:, :3] = np.clip(cloud.albedo, 0.0, 1.0)
    # Boost Blender-internal render opacity for solid Cycles ray convergence;
    # the custom "opacity" attribute (used by .splimp export) stays strictly in [0, 1].
    radiance[:, 3] = np.clip(cloud.opacity, 0.0, 1.0) * np.float32(
        max(float(cycles_opacity_boost), 1.0)
    )
    pc.attributes.new("radiance:base", "FLOAT4", "POINT").data.foreach_set(
        "vector", np.ascontiguousarray(radiance, dtype=np.float32).ravel()
    )

    albedo_rgba = np.ones((n, 4), dtype=np.float32)
    albedo_rgba[:, :3] = np.clip(cloud.albedo, 0.0, 1.0)
    pc.attributes.new("albedo", "FLOAT_COLOR", "POINT").data.foreach_set(
        "color", np.ascontiguousarray(albedo_rgba, dtype=np.float32).ravel()
    )

    pc.attributes.new("canopy_normal", "FLOAT_VECTOR", "POINT").data.foreach_set(
        "vector", np.ascontiguousarray(cloud.canopy_normals, dtype=np.float32).ravel()
    )
    pc.attributes.new("ao", "FLOAT", "POINT").data.foreach_set(
        "value", np.ascontiguousarray(cloud.ao, dtype=np.float32).ravel()
    )
    pc.attributes.new("opacity", "FLOAT", "POINT").data.foreach_set(
        "value", np.ascontiguousarray(cloud.opacity, dtype=np.float32).ravel()
    )

    parent_idx = (
        cloud.parent_indices
        if cloud.parent_indices is not None
        else np.full(n, 0xFFFF, dtype=np.int32)
    )
    pc.attributes.new("parent_index", "INT", "POINT").data.foreach_set(
        "value", np.ascontiguousarray(parent_idx, dtype=np.int32).ravel()
    )

    pc.materials.append(material)
    obj = bpy.data.objects.new(name, pc)
    obj.visible_shadow = bool(cast_shadows)
    if not cast_shadows:
        obj.visible_diffuse = False
        obj.visible_glossy = False
    collection.objects.link(obj)
    return obj


def read_splat_cloud_from_pointcloud(obj: bpy.types.Object) -> SplatCloud:
    """Read a SplatImpostor PointCloud object back into a pure-NumPy SplatCloud."""
    if obj.type != "POINTCLOUD" or obj.data is None:
        raise ValueError(f"Object '{obj.name}' is not a PointCloud")
    pc = obj.data
    n = len(pc.points)
    if n == 0:
        raise ValueError(f"PointCloud '{obj.name}' contains 0 points")

    attrs = pc.attributes
    for required in ("position", "scale", "rotation", "albedo", "canopy_normal", "ao", "opacity"):
        if required not in attrs:
            raise ValueError(f"PointCloud '{obj.name}' missing required attribute '{required}'")

    positions = np.empty(n * 3, dtype=np.float32)
    attrs["position"].data.foreach_get("vector", positions)
    positions = positions.reshape((n, 3))

    scales = np.empty(n * 3, dtype=np.float32)
    attrs["scale"].data.foreach_get("vector", scales)
    scales = scales.reshape((n, 3))

    rotations = np.empty(n * 4, dtype=np.float32)
    attrs["rotation"].data.foreach_get("value", rotations)
    rotations = rotations.reshape((n, 4))

    albedo_rgba = np.empty(n * 4, dtype=np.float32)
    attrs["albedo"].data.foreach_get("color", albedo_rgba)
    albedo = albedo_rgba.reshape((n, 4))[:, :3].copy()

    normals = np.empty(n * 3, dtype=np.float32)
    attrs["canopy_normal"].data.foreach_get("vector", normals)
    normals = normals.reshape((n, 3))

    ao = np.empty(n, dtype=np.float32)
    attrs["ao"].data.foreach_get("value", ao)

    opacity = np.empty(n, dtype=np.float32)
    attrs["opacity"].data.foreach_get("value", opacity)

    parent_indices = None
    if "parent_index" in attrs:
        pbuf = np.empty(n, dtype=np.int32)
        attrs["parent_index"].data.foreach_get("value", pbuf)
        parent_indices = pbuf

    return SplatCloud(
        positions=positions,
        scales=scales,
        raw_scales=scales.copy(),
        rotations=rotations,
        albedo=albedo,
        canopy_normals=normals,
        ao=ao,
        opacity=opacity,
        weights=np.ones(n, dtype=np.float32),
        parent_indices=parent_indices,
    )
