"""Registration lifecycle for the FoliageSplatLOD Blender 5.3+ extension."""

import bpy

from .operator import (
    FOLIAGESPLAT_OT_bind_camera,
    FOLIAGESPLAT_OT_generate,
    FOLIAGESPLAT_OT_refresh_materials,
    FoliageSplatMaterialItem,
    FoliageSplatSettings,
)
from .ui import FOLIAGESPLAT_PT_main

_CLASSES = (
    FoliageSplatMaterialItem,
    FoliageSplatSettings,
    FOLIAGESPLAT_OT_refresh_materials,
    FOLIAGESPLAT_OT_generate,
    FOLIAGESPLAT_OT_bind_camera,
    FOLIAGESPLAT_PT_main,
)


def _rna_type_name(cls: type) -> str:
    bl_idname = getattr(cls, "bl_idname", "")
    if "." in bl_idname:
        ns, op = bl_idname.split(".", 1)
        return f"{ns.upper()}_OT_{op}"
    return cls.__name__


def _unregister_existing(cls: type) -> None:
    for candidate in {cls.__name__, _rna_type_name(cls)}:
        existing = getattr(bpy.types, candidate, None)
        if existing is not None:
            try:
                bpy.utils.unregister_class(existing)
            except RuntimeError:
                pass


def register() -> None:
    for cls in _CLASSES:
        _unregister_existing(cls)
        bpy.utils.register_class(cls)
    bpy.types.Scene.foliage_splat_settings = bpy.props.PointerProperty(
        type=FoliageSplatSettings
    )


def unregister() -> None:
    if hasattr(bpy.types.Scene, "foliage_splat_settings"):
        del bpy.types.Scene.foliage_splat_settings
    for cls in reversed(_CLASSES):
        _unregister_existing(cls)
