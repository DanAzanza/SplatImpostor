"""SplatImpostor Blender 5.3+ extension entry point.

Pure NumPy core logic lives in `.core` and imports cleanly without `bpy`.
Blender integration in `.blender` is imported lazily inside `register()` /
`unregister()`.
"""


def register() -> None:
    """Register the SplatImpostor Blender extension classes."""
    from . import blender

    blender.register()


def unregister() -> None:
    """Unregister the SplatImpostor Blender extension classes."""
    from . import blender

    blender.unregister()
