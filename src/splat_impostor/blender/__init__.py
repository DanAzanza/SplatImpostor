"""Registration lifecycle for the SplatImpostor Blender 5.3+ extension."""

import bpy

from .export_op import SPLAT_IMPOSTOR_OT_export_bundle
from .operator import (
    SPLAT_IMPOSTOR_OT_bind_camera,
    SPLAT_IMPOSTOR_OT_generate,
    SPLAT_IMPOSTOR_OT_refresh_materials,
    SplatImpostorMaterialItem,
    SplatImpostorSettings,
)
from .ui import SPLAT_IMPOSTOR_PT_main

_CLASSES = (
    SplatImpostorMaterialItem,
    SplatImpostorSettings,
    SPLAT_IMPOSTOR_OT_refresh_materials,
    SPLAT_IMPOSTOR_OT_generate,
    SPLAT_IMPOSTOR_OT_bind_camera,
    SPLAT_IMPOSTOR_OT_export_bundle,
    SPLAT_IMPOSTOR_PT_main,
)


def _rna_type_name(cls: type) -> str:
    bl_idname = getattr(cls, "bl_idname", "")
    if "." in bl_idname:
        ns, op = bl_idname.split(".", 1)
        return f"{ns.upper()}_OT_{op}"
    return cls.__name__


def _unregister_existing(cls: type) -> None:
    if getattr(cls, "is_registered", False):
        try:
            bpy.utils.unregister_class(cls)
        except RuntimeError:
            pass
    for candidate in {cls.__name__, _rna_type_name(cls)}:
        existing = getattr(bpy.types, candidate, None)
        if existing is not None and getattr(existing, "is_registered", True):
            try:
                bpy.utils.unregister_class(existing)
            except RuntimeError:
                pass


def register() -> None:
    unregister()
    for cls in _CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.splat_impostor_settings = bpy.props.PointerProperty(
        type=SplatImpostorSettings
    )


def unregister() -> None:
    if hasattr(bpy.types.Scene, "splat_impostor_settings"):
        del bpy.types.Scene.splat_impostor_settings
    for cls in reversed(_CLASSES):
        _unregister_existing(cls)
