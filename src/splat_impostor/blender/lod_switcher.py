"""Camera-distance LOD switcher hierarchy using C simple-expression drivers."""

import bpy


def _remove_object_and_data(obj: bpy.types.Object) -> None:
    data = obj.data
    bpy.data.objects.remove(obj, do_unlink=True)
    if data is not None and data.users == 0:
        if isinstance(data, bpy.types.Mesh):
            bpy.data.meshes.remove(data)
        elif isinstance(data, bpy.types.PointCloud):
            bpy.data.pointclouds.remove(data)


def remove_existing_lod_root(root_name: str) -> None:
    """Cleanly remove a previously generated ``{root_name}_Root`` hierarchy."""
    full_name = f"{root_name}_Root"
    existing = bpy.data.objects.get(full_name)
    if existing is None:
        return
    for child in list(existing.children):
        _remove_object_and_data(child)
    bpy.data.objects.remove(existing, do_unlink=True)


def _clear_visibility_drivers(obj: bpy.types.Object) -> None:
    for prop in ("hide_viewport", "hide_render"):
        try:
            obj.driver_remove(prop)
        except (TypeError, RuntimeError):
            pass


def _attach_hide_driver(
    obj: bpy.types.Object,
    root: bpy.types.Object,
    camera: bpy.types.Object,
    prop_path: str,
    expression: str,
) -> bool:
    fcurve = obj.driver_add(prop_path)
    drv = fcurve.driver
    drv.type = "SCRIPTED"
    drv.use_self = False

    v_dist = drv.variables.new()
    v_dist.name = "dist"
    v_dist.type = "LOC_DIFF"
    v_dist.targets[0].id = root
    v_dist.targets[1].id = camera

    for var_name, custom_prop in (("d1", "lod_d1"), ("d2", "lod_d2"), ("d3", "lod_d3")):
        var = drv.variables.new()
        var.name = var_name
        var.type = "SINGLE_PROP"
        var.targets[0].id_type = "OBJECT"
        var.targets[0].id = root
        var.targets[0].data_path = f'["{custom_prop}"]'

    drv.expression = expression
    return bool(drv.is_simple_expression)


def _lod_hide_expression(level: int, total_levels: int) -> str:
    last = total_levels - 1
    if total_levels == 1:
        return "0"
    if level == 0:
        return "dist >= d1"
    if level == 1:
        return "dist < d1" if last == 1 else "dist < d1 or dist >= d2"
    if level == 2:
        return "dist < d2" if last == 2 else "dist < d2 or dist >= d3"
    return "dist < d3"


def bind_camera_to_lod_root(
    root: bpy.types.Object,
    camera: bpy.types.Object | None,
) -> int:
    """Bind all ``spim_role == 'splat_lod'`` and ``'shadow_proxy'`` children to ``camera``."""
    lod_children = sorted(
        [c for c in root.children if c.get("spim_role") == "splat_lod"],
        key=lambda o: int(o.get("spim_lod_level", 99)),
    )
    proxy_children = [c for c in root.children if c.get("spim_role") == "shadow_proxy"]
    if not lod_children and not proxy_children:
        return 0
    installed = 0
    for idx, child in enumerate(lod_children):
        _clear_visibility_drivers(child)
        if camera is None:
            child.hide_viewport = idx != 0
            child.hide_render = idx != 0
            continue
        expr = _lod_hide_expression(idx, len(lod_children))
        for prop in ("hide_viewport", "hide_render"):
            _attach_hide_driver(child, root, camera, prop, expr)
            installed += 1
    for proxy in proxy_children:
        _clear_visibility_drivers(proxy)
        if camera is None:
            proxy.hide_viewport = True
            proxy.hide_render = True
            continue
        for prop in ("hide_viewport", "hide_render"):
            _attach_hide_driver(proxy, root, camera, prop, "dist < d1")
            installed += 1
    return installed


def setup_distance_lod_hierarchy(
    root_name: str,
    location: tuple[float, float, float],
    rotation_euler: tuple[float, float, float],
    retained_obj: bpy.types.Object | None,
    lod_objects: list[bpy.types.Object],
    distances: tuple[float, float, float],
    camera: bpy.types.Object | None,
    collection: bpy.types.Collection,
    shadow_proxy_obj: bpy.types.Object | None = None,
) -> bpy.types.Object:
    """Create the Asset-Root empty, parent optional retained mesh + LOD0..N, attach drivers."""
    root = bpy.data.objects.new(f"{root_name}_Root", None)
    root.empty_display_type = "PLAIN_AXES"
    root.empty_display_size = 0.5
    root.location = location
    root.rotation_euler = rotation_euler
    root["spim_is_root"] = True
    root["lod_d1"] = float(distances[0])
    root["lod_d2"] = float(distances[1])
    root["lod_d3"] = float(distances[2])

    for prop, desc, mn, mx in (
        ("lod_d1", "Switch distance from LOD0 Mesh to LOD1 Splats (m)", 0.1, 1000.0),
        ("lod_d2", "Switch distance from LOD1 Splats to LOD2 Splats (m)", 0.2, 2000.0),
        ("lod_d3", "Switch distance from LOD2 Splats to LOD3 Splats (m)", 0.5, 4000.0),
    ):
        ui = root.id_properties_ui(prop)
        ui.update(min=mn, max=mx, soft_min=mn, soft_max=mx, description=desc)

    collection.objects.link(root)

    if retained_obj is not None:
        retained_obj.parent = root
        retained_obj.matrix_parent_inverse.identity()
        retained_obj.hide_viewport = False
        retained_obj.hide_render = False
        retained_obj["spim_role"] = "retained_mesh"

    for level, obj in enumerate(lod_objects):
        obj.parent = root
        obj.matrix_parent_inverse.identity()
        obj["spim_role"] = "splat_lod"
        obj["spim_lod_level"] = level

    if shadow_proxy_obj is not None:
        shadow_proxy_obj.parent = root
        shadow_proxy_obj.matrix_parent_inverse.identity()
        shadow_proxy_obj["spim_role"] = "shadow_proxy"

    bind_camera_to_lod_root(root, camera)
    return root
