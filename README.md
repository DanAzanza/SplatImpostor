# SplatImpostor

**SplatImpostor** is a Blender 5.3+ extension that converts arbitrary 3D meshes (props, architecture, vehicles, statues from `0.2 m` to `40 m`) **and** hybrid vegetation assets into dynamically relightable, hierarchical **3D Gaussian Splat LODs** without spherical harmonics (SH).

Instead of baked view-dependent radiance, each splat stores pure linear `albedo`, a surface or canopy normal, scalar `ao`, `opacity`, and a hierarchical `parent_index` for smooth bottom-up moment matching (`LOD1 -> LOD2 -> LOD3`).

---

## Key Features
- **Two Built-in Presets**
  - `SOLID_ASSET` (default): 100% of the evaluated mesh converted to splats, `SURFACE` interpolated corner/face normals (no hemisphere flip), `ao = 1.0`, `alpha_mode = IGNORE`, zero-material neutral gray `(0.5, 0.5, 0.5)` fallback, and Vertex/Color-Attribute support.
  - `FOLIAGE_HYBRID`: Retains trunk/branch materials as crisp low-poly mesh (optional `DECIMATE`), converts alpha-masked foliage cards using `CANOPY_RADIAL` normals, `RADIAL_SHELL` AO, and `ALPHA_CLIP` sampling.
- **Scale-Invariant Geometry Pipeline**: Clamps (`min_scale`, `max_scale`) and camera preview distances scale relative to the asset's bounding-box diagonal $D$ (`0.2 m` prop and `40 m` building behave proportionally out of the box), with optional manual overrides.
- **Evaluated Modifiers Everywhere**: `LOD0`, `retained_mesh`, sampling, and `.glb` export all evaluate active modifiers (Mirror, Array, Subsurf, Bevel, GeoNodes, Decimate) and handle negative object scales cleanly.
- **Compact `.splimp` Binary Format (`b"SPIM"`, v1, 32 B/splat)**: Little-endian, 16-byte-aligned container pairing an optional `<name>.glb` (`retained_mesh_asset` or `null`) with GPU-ready Y-Up splat LOD payloads.
- **Clean Architecture**: Pure Python stdlib + NumPy in `src/splat_impostor/core/` (zero `bpy` imports); thin Blender 5.3+ adapter in `src/splat_impostor/blender/`.

---

## `.splimp` Container Layout (Version 1, Little-Endian)
- **Header (16 bytes, `<4sHHII`)**: `magic = b"SPIM"`, `version = 1`, `flags = 0`, `json_byte_length` (padded with ASCII `0x20` to a multiple of 16 bytes), `bin_byte_length` (`sum(splat_count) * 32`).
- **JSON Manifest**: `schema = "splat_impostor/1.0"`, `coordinate_system = "RH_Y_UP"`, `quaternion_order = "XYZW"`, `albedo_encoding = "sRGB8"`, `splat_stride_bytes = 32`, `retained_mesh_asset` (`"<name>.glb"` or `null`), `bounds_min`, `bounds_max`, `canopy_center`, `lods`.
- **Binary Payload (32 bytes/splat)**:
  - `position` (`<f4[3]`, bytes `0..11`)
  - `albedo_opacity` (`u1[4]`, sRGB8 + linear opacity, bytes `12..15`)
  - `scale` (`<f2[3]`, bytes `16..21`)
  - `parent_index` (`<u2`, `0xFFFF` in coarsest LOD, bytes `22..23`)
  - `rotation` (`i1[4]`, `snorm8` XYZW, bytes `24..27`)
  - `normal_ao` (`u1[4]`, encoded Y-Up normal + AO, bytes `28..31`)

---

## Running Tests & Visual-QA
```powershell
# Host unit tests (pure NumPy core)
py -m pytest tests/unit -v

# Strict static type check on core + unit tests
pyright src/splat_impostor/core tests/unit

# Headless Blender 5.3+ E2E suite (solid_prop, bare_mesh, foliage_hybrid) & Visual-QA
py scripts/run_visual_qa.py
```

Visual-QA contact sheets, renders, `telemetry.json`, and `metrics.json` are generated under:
- `artifacts/visual_qa/foliage_hybrid/`
- `artifacts/visual_qa/solid_prop/`

---

## Known Limitations
- Complex procedural shader graphs (noise/mix/math chains driving `Base Color`) are not baked; extraction reads `Image Texture -> Color Attribute / Vertex Color -> Principled BSDF Base Color -> Neutral Gray (0.5, 0.5, 0.5)`.
- Camera distance drivers (`LOC_DIFF`) track `scene.camera`, not free 3D viewport orbit.
- Relighting shader verification targets **EEVEE** (`surface_render_method = 'DITHERED'`).
