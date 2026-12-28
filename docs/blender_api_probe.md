# Blender 5.3.1 API Probe (`SplatImpostor`)

Reproducible probe script: [probe_blender_api.py](../scripts/probe_blender_api.py).

## 1. Environment & Bundled Packages
- **Blender executable**: `C:\Program Files\Blender Foundation\Blender 5.3\blender.exe`
- **Blender version**: `5.3.1` (build `2026-12-08`, hash `6dba84d904e6`)
- **Bundled Python**: `3.13.13`
- **Bundled packages**:
  - `numpy`: `2.3.4` (available)
  - `scipy`: missing
  - `PIL`: missing
  - `pydantic`: missing
- **Host Python**: `3.14.5` (`numpy 2.4.6`, `pytest 9.1.1`, `PIL 12.2.0`, `pyright` available)

Consequence: `src/splat_impostor/` depends strictly on Python stdlib + NumPy.

## 2. Native `PointCloud` `GAUSSIAN_SPLAT` Schema
Blender 5.3.1 exposes native 3D Gaussian Splats on `bpy.types.PointCloud`:
- Data-block creation: `pc = bpy.data.pointclouds.new(name)`
- Type switch: `pc.type = "GAUSSIAN_SPLAT"` (enum: `['POINTS', 'GAUSSIAN_SPLAT']`)
- Resizing: `pc.resize(n)` (`pc.points.add()` does **not** exist in Blender 5.3.1)
- Verified `POINT`-domain attributes and `foreach_set` field names (pass contiguous `float32` flat arrays):

| Attribute | Data Type | Domain | `foreach_set` field | Semantics (empirically verified) |
| --- | --- | --- | --- | --- |
| `position` | `FLOAT_VECTOR` | `POINT` | `"vector"` (`3N`) | Built-in object-space splat center |
| `scale` | `FLOAT_VECTOR` | `POINT` | `"vector"` (`3N`) | **Linear** standard deviation (NOT log-space; EEVEE support reaches ~±2.65σ, diameter ~5.3× scale) |
| `rotation` | `QUATERNION` | `POINT` | `"value"` (`4N`) | Right-handed unit quaternion `(w, x, y, z)` |
| `radiance:base` | `FLOAT4` | `POINT` | `"vector"` (`4N`) | `[r, g, b, linear_opacity]`; `.w` drives native EEVEE Gaussian alpha (NOT logit-space) |
| `albedo` | `FLOAT_COLOR` | `POINT` | `"color"` (`4N`) | Custom linear RGBA `[r, g, b, 1.0]` |
| `canopy_normal` | `FLOAT_VECTOR` | `POINT` | `"vector"` (`3N`) | Custom unit normal in object space |
| `ao` | `FLOAT` | `POINT` | `"value"` (`N`) | Custom ambient occlusion scalar in `[0, 1]` |
| `opacity` | `FLOAT` | `POINT` | `"value"` (`N`) | Custom opacity copy in `[0, 1]` for inspection/export |

Empirical verification highlights:
- `scale = [-1, -1, -1]` filled the entire 4m×4m orthographic frame (confirming linear scale, not log-scale).
- `scale = [0.25, 0.25, 0.25]` rendered a ~1.28m×1.34m footprint (~5.2× `scale`).
- `scale = [0.5, 0.1, 0.1]` rotated by `(cos(pi/8), 0, sin(pi/8), 0)` (45° around +Y) placed pixels cleanly in the `(-X, +Z)` and `(+X, -Z)` quadrants (`895` and `910` px vs `127` and `136` px), confirming right-handed `(w, x, y, z)` quaternion convention.
- Importing a synthetic 3DGS PLY via `bpy.ops.wm.ply_import` converted `scale_i` via `exp()` and `opacity` via `sigmoid()` into the exact attributes `position`, `radiance:base` (`FLOAT4`), `scale`, `rotation`.

## 3. Rendering & Relighting Shader (`BLENDER_EEVEE`)
- `BLENDER_EEVEE`, `CYCLES`, and `BLENDER_WORKBENCH` are all selectable render engines.
- `mat.use_nodes = True` emits a deprecation warning (planned removal in 6.0); `mat.node_tree` exists by default on newly created materials.
- **Opacity & `surface_render_method` trap**:
  - `mat.surface_render_method = "DITHERED"` with `Principled BSDF.Alpha` **unlinked** respects `radiance:base.w` cleanly.
  - Linking `opacity` to `Principled BSDF.Alpha` squares opacity (`radiance:base.w * alpha`).
  - `mat.surface_render_method = "BLENDED"` with `Alpha` unlinked renders **0 pixels** in EEVEE.
- **Zero emission leak**: Rendering two splats with `radiance:base = (1, 1, 1, 1)` and zero scene lights under `Principled BSDF` produced `max_rgb = 0.003922` (effectively black), confirming `radiance:base.rgb` does not leak emission into `Principled BSDF`.
- **Dynamic Sun relighting**: Two opposite-normal splats (`(-1, 0, 0)` and `(+1, 0, 0)`) lit from `-X` rendered `left_mean = 0.5492` vs `right_mean = 0.0003` in EEVEE.
- **`ShaderNodeMix` socket indices/identifiers (Blender 5.3.1)**:
  - `data_type = "FLOAT"`: inputs `(0, "Factor_Float")`, `(2, "A_Float")`, `(3, "B_Float")`; output `(0, "Result_Float")`.
  - `data_type = "RGBA"`, `blend_type = "MULTIPLY"`: inputs `(0, "Factor_Float")`, `(6, "A_Color")`, `(7, "B_Color")`; output `(2, "Result_Color")`.
- **Normal transform**: `ShaderNodeVectorTransform` must use `vector_type = "NORMAL"`, `convert_from = "OBJECT"`, `convert_to = "WORLD"`, followed by `ShaderNodeVectorMath(operation="NORMALIZE")`.

## 4. Image Pixel Color Space & Row Order
- `Image.pixels` returns **bottom-to-top** scanlines (`row 0` corresponds to `V = 0.0`).
- For images with `colorspace_settings.name == "sRGB"`, `Image.pixels` exposes **sRGB-encoded** RGB values (confirmed: writing `[0.2, 0.5, 0.1, 1.0]` reads back `[0.2000, 0.5020, 0.1020, 1.0]`). Only RGB channels must be converted via IEC 61966-2-1 `srgb_to_linear`; alpha stays linear.
- Always call `img.buffers_free()` in `finally:` after `foreach_get`.

## 5. Distance LOD Drivers (`LOC_DIFF` + `SINGLE_PROP`)
- Simple-expression drivers combining `LOC_DIFF` (Asset-Root vs `scene.camera`) and `SINGLE_PROP` (`root["lod_d1"]`, `root["lod_d2"]`, `root["lod_d3"]`) on `hide_viewport` and `hide_render` evaluate purely in C even under `--factory-startup`:
  - `LOD0`: `dist >= d1`
  - `LOD1`: `dist < d1 or dist >= d2`
  - `LOD2`: `dist < d2 or dist >= d3`
  - `LOD3`: `dist < d3`
- Verified output across `(5m, 25m, 50m, 90m)`: exactly one LOD visible at every distance.

## 6. Known Blender 5.3.1 Limits & Quirks
- `LOC_DIFF` drivers track `scene.camera`, not free 3D viewport orbit navigation.
- Blender 5.3.1 native Gaussian Splats are import/in-scene only (no built-in `.ply` / `.spz` splat exporter).
- Cycles `GAUSSIAN_SPLAT` shading differs from EEVEE under identical `Principled BSDF` normal overrides (our Phase 1 MVP targets EEVEE for real-time dynamic relighting).
- EEVEE `DITHERED` transparency introduces high-frequency stipple at low sample counts; Visual-QA renders use `taa_render_samples >= 64`.
- `emesh.corner_normals` is available in Blender 5.3.1 for accurate smooth/split surface normals.
- `emesh.color_attributes.active_color` supports both `CORNER` and `POINT` domains (`FLOAT_COLOR` and `BYTE_COLOR`) with linear RGB readback via `foreach_get("color", ...)`.
- `bpy.ops.export_scene.gltf(..., export_format="GLB", export_yup=True, export_apply=True)` exports evaluated modifiers (including `DECIMATE`) on an unparented `obj.copy()` while mapping Blender RH Z-Up `(x, y, z)` to glTF RH Y-Up `(x, z, -y)`.
