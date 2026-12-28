# SplatImpostor

**SplatImpostor** is a Blender 5.3+ extension that converts arbitrary 3D meshes (props, architecture, vehicles, statues from `0.2 m` to `40 m`) **and** hybrid vegetation assets into dynamically relightable, hierarchical **3D Gaussian Splat LODs** without spherical harmonics (SH).

Instead of baked view-dependent radiance, each splat stores pure linear `albedo`, a surface or canopy normal, scalar `ao`, `opacity`, and a hierarchical `parent_index` for smooth bottom-up moment matching (`LOD1 -> LOD2 -> LOD3`).

![SplatImpostor tested on 4 real-world Megascans/FabLibrary assets (LOD0, LOD1, LOD2, and dynamic Sun relighting)](docs/images/fab_library_showcase.png)

---

## Key Features
- **Two Built-in Presets**
  - `SOLID_ASSET` (default): 100% of the evaluated mesh converted to splats, `SURFACE` interpolated corner/face normals (no hemisphere flip), `ao = 1.0`, `alpha_mode = IGNORE`, zero-material neutral gray `(0.5, 0.5, 0.5)` fallback, Vertex/Color-Attribute support, and seamless surfel defaults (`pca_scale_multiplier = 1.15`, `max_anisotropy = 10.0`, `min_opacity = 0.95`).
  - `FOLIAGE_HYBRID`: Retains trunk/branch materials as crisp low-poly mesh (optional `DECIMATE`), converts alpha-masked foliage cards using `CANOPY_RADIAL` normals, `RADIAL_SHELL` AO, `ALPHA_CLIP` sampling (including `Separate Color` / red-channel opacity masks), and `pca_scale_multiplier = 0.85`.
- **3D-SLIC Lloyd Relaxation, Feature-Adaptive Density & Area-Calibrated Surfels**:
  - Deterministic $O(N \log K)$ principal-axis k-d initialization boosted by local color & normal variance (allocating more splats to brick joints, rims, and creases instead of flat uniform regions).
  - Grid-accelerated pure-NumPy **3D-SLIC local Lloyd relaxation** over position, normal, and linear albedo (exact budget preservation, sharp color seams, and color-aware hierarchical merging across `LOD1 -> LOD2 -> LOD3`).
  - Area-calibrated tangent surfel fitting with bounded curvature sagitta offset (`SOLID_ASSET`) and source-matched PBR roughness / capped specular sheen (`<= 0.22`) for closer visual parity with `LOD0`.
  - Scale-invariant clamps (`min_scale`, `max_scale`) and preview distances derived from the bounding-box diagonal $D$.
- **Evaluated Modifiers & Parent Transforms**: `LOD0`, `retained_mesh`, sampling, and `.glb` export evaluate active modifiers (Mirror, Array, Subsurf, Bevel, GeoNodes, Decimate), decompose full `matrix_world` hierarchies (including FBX `world_root` scale/rotation), and handle negative object scales cleanly.
- **Compact `.splimp` Binary Format (`b"SPIM"`, v1, 32 B/splat)**: Little-endian, 16-byte-aligned container pairing an optional `<name>.glb` (`retained_mesh_asset` or `null`) with GPU-ready Y-Up splat LOD payloads.
- **Clean Architecture**: Pure Python stdlib + NumPy in `src/splat_impostor/core/` (zero `bpy` imports); thin Blender 5.3+ adapter in `src/splat_impostor/blender/`.

---

## Eliminating Waffle Gaps & Improving Mesh↔Splat Parity

Early testing on real Megascans solid assets (`uiujbcxva` barrel, `wcvoegp` T-pipe) revealed a visible rectangular gap/waffle pattern at `pca_scale_multiplier = 0.85` with axis-aligned k-d splits. Combining **principal-axis k-d initialization**, **feature-adaptive splitting**, **3D-SLIC local Lloyd relaxation**, and **area-calibrated thin surfels** (`pca_scale_multiplier = 1.15`, `max_anisotropy = 10.0`, `min_opacity = 0.95`) removed the black pinholes, cut `LOD2` bounding-box deviation on the barrel from `17.5%` to `3.3%`, and dropped foliage luminance delta (`wk1ncbxja`) from `46.8%` to `6.6%`:

![Before and after comparison showing removal of the waffle-gap pattern and 3D-SLIC optimization on real Megascans barrel and T-pipe assets](docs/images/waffle_fix_before_after.png)

*(Note: Individual surfels still carry a single constant normal per cluster, so close-up curved cylinders can show subtle diamond overlap shading at `LOD1` that vanishes at intended mid/far LOD distances.)*

---

## Benchmarks: No LOD vs. Mesh LOD (Decimate) vs. SplatImpostor

Measured in headless **Blender 5.3.1** (`BLENDER_EEVEE`, `1280x720`, `32` TAA samples, 1 warm-up + median of 3 timed frames) on Windows 11 (`AMD64`, 32 logical CPUs) using three real 4K Megascans/FabLibrary assets (`uiujbcxva` 14.4k-tri barrel, `wdpnchtdw` 65.0k-tri mine arch, `wk1ncbxja` 42.2k-tri alpha-masked foliage shrub).

Reproduce locally:
```powershell
blender --background --factory-startup --python scripts/benchmark_lods.py -- `
  --fab-dir "<path-to-FabLibrary>" --out-dir artifacts/benchmarks
```

*(If `--fab-dir` is omitted, the script falls back to the built-in procedural fixtures.)*

### 1. Single-Model Benchmark (Quality, Payload Size & Frame Time)

Decimate Mesh LODs use `15% / 5% / 1.5%` collapse ratios (`LOD1 / LOD2 / LOD3`) with the original 4K PBR materials; `SplatImpostor` uses `2000 / 600 / 180` splats (`87.55 KB` total `.splimp` for all three LODs, zero 4K textures needed at `LOD1–3`).

| Asset | Mode | LOD0 → LOD1/2/3 Size | Mid `LOD1` Time | Mid IoU / PSNR | Far `LOD2` Time | Far IoU / PSNR |
| :--- | :--- | :--- | ---: | :--- | ---: | :--- |
| **`uiujbcxva`** (14.4k tris) | No LOD | 341 KB geo / 12.8 MB full | 266.3 ms | ref | 203.8 ms | ref |
| | Mesh LOD | 84.5 KB geo sum / ~12.5 MB w/ tex | **257.7 ms** | **0.997 / 37.0 dB** | **219.8 ms** | **0.996 / 34.1 dB** |
| | SplatImpostor | **87.55 KB `.splimp` (no tex)** | 400.9 ms | 0.966 / 21.5 dB | 230.4 ms | 0.967 / 22.2 dB |
| **`wdpnchtdw`** (65.0k tris) | No LOD | 1.74 MB geo / 10.6 MB full | 306.3 ms | ref | 246.7 ms | ref |
| | Mesh LOD | 603.8 KB geo sum / ~9.0 MB w/ tex | 279.2 ms | **0.996 / 24.1 dB** | 258.5 ms | **0.989 / 20.8 dB** |
| | SplatImpostor | **87.55 KB `.splimp` (no tex)** | **247.3 ms** | 0.933 / 17.1 dB | **236.0 ms** | 0.901 / 17.3 dB |
| **`wk1ncbxja`** (42.2k tris, 4K alpha) | No LOD | 1.54 MB geo / 32.7 MB full | 271.5 ms | ref | 366.4 ms | ref |
| | Mesh LOD | 632.8 KB geo sum / ~31.3 MB w/ tex | 267.4 ms | **0.951 / 23.3 dB** | 235.0 ms | **0.879** / 20.4 dB |
| | SplatImpostor | **87.55 KB `.splimp` (no tex)** | **223.1 ms** | 0.828 / 21.0 dB | **233.4 ms** | 0.823 / **21.0 dB** |

![Single-model comparison of No LOD, Mesh LOD1, and Splat LOD1 on a Megascans barrel and foliage shrub](docs/images/benchmark_single_comparison.png)

### 2. Scattered-Field Benchmark (100 / 500 / 2,000 Instances on 120 m × 120 m)

All three modes use shared datablock instancing with identical deterministic placement (`LOD0 < 18 m`, `LOD1 18–40 m`, `LOD2 40–75 m`, `LOD3 >= 75 m`).

| Instances | Mode | Active Primitives | Build + Depsgraph | EEVEE Render | Speedup vs. No LOD | Speedup vs. Mesh LOD |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: |
| **100** | No LOD | 4.15M tris | 4.7 ms | 778.8 ms | 1.00× | — |
| | Mesh LOD | 355.6k tris | 4.9 ms | 492.1 ms | 1.58× | 1.00× |
| | **SplatImpostor** | **98.8k tris + 79.2k splats** | 4.9 ms | **425.5 ms** | **1.83×** | **1.16× (+13.5% faster)** |
| **500** | No LOD | 20.86M tris | 33.6 ms | 1,968.1 ms | 1.00× | — |
| | Mesh LOD | 1.52M tris | 33.2 ms | 710.9 ms | 2.77× | 1.00× |
| | **SplatImpostor** | **266.0k tris + 355.1k splats** | 28.3 ms | **583.2 ms** | **3.37×** | **1.22× (+18.0% faster)** |
| **2,000** | No LOD | 80.97M tris | 156.1 ms | 4,796.8 ms | 1.00× | — |
| | Mesh LOD | 5.76M tris | 160.3 ms | 1,288.0 ms | 3.72× | 1.00× |
| | **SplatImpostor** | **973.5k tris + 1.43M splats** | 161.2 ms | **1,083.2 ms** | **4.43×** | **1.19× (+15.9% faster)** |

![500-instance scattered field comparing No LOD (1968 ms), Mesh LOD (711 ms), and SplatImpostor (583 ms)](docs/images/benchmark_field_500.png)

### Honest Takeaways & Trade-offs
- **Where SplatImpostor wins clearly:**
  - **Large scattered scenes:** Consistently **1.83× – 4.43× faster than No LOD** and **13.5% – 18.0% faster than Decimate Mesh LODs** across 100, 500, and 2,000 instances.
  - **Storage & streaming bandwidth for mid/far LODs:** Every asset packs all three LODs (`2000/600/180`) into a fixed **`87.55 KB`** `.splimp` with **zero 4K textures required** (`6.9× – 7.2×` smaller than geometry-only `MeshLOD1–3` on dense assets, and `100× – 360×` smaller than textured `.glb` exports).
  - **Dense foliage:** At `Far LOD2`, `SplatImpostor` matches or beats Decimate Mesh LOD on both PSNR (`21.0 dB` vs. `20.4 dB`) and render time while eliminating harsh specular aliasing on distant alpha-tested leaves.
- **Where traditional Mesh LODs remain better:**
  - **Single close/mid textured solid props:** Decimate Mesh LODs retain full 4K UV detail (`PSNR 34–37 dB` on the barrel vs. `21.5–22.2 dB` for splats) and render slightly faster on single isolated solid meshes.
  - **Thin wire grids / gratings:** Very sparse wire structures (e.g. `xf3pcdc`) collapse into thicker blurred planes as solid splats and are better served by mesh or alpha-card LODs.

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
- Static impostors only: armatures, skeletal animations, and shape keys are baked at the currently evaluated pose.
- Camera distance drivers (`LOC_DIFF`) track `scene.camera`, not free 3D viewport orbit.
- Relighting shader verification targets **EEVEE** (`surface_render_method = 'DITHERED'`).
