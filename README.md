# SplatImpostor

[![CI](https://github.com/DanAzanza/SplatImpostor/actions/workflows/ci.yml/badge.svg)](https://github.com/DanAzanza/SplatImpostor/actions/workflows/ci.yml)
![Blender 5.3+](https://img.shields.io/badge/Blender-5.3%2B-E87D0D?logo=blender&logoColor=white)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/License-GPL--3.0--or--later-blue.svg)](LICENSE)
![Pyright: Standard](https://img.shields.io/badge/Pyright-standard-3178C6)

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
  - Area-calibrated tangent surfel fitting with bounded curvature sagitta offset (`SOLID_ASSET`), source-matched PBR `Roughness` / `Metallic` / preset-aware `Specular IOR Level` (`<= 0.50` solid, `<= 0.22` foliage), and `ULTRA (8000/2400/600)` / `HERO (4000/1200/360)` / `MEDIUM (2000/600/180)` / `DISTANT (1000/320/100)` budgets.
  - **Self-Shadow-Free Splats + Automatic `ShadowProxy` Mesh**: Splat PointClouds disable inter-splat self-shadowing (`visible_shadow = False`, `visible_diffuse = False`, `visible_glossy = False`) to eliminate diagonal fish-scale shading and Cycles bounce occlusion, while an inward-shrunk ~300-tri `ShadowProxy` (`visible_camera = False, visible_shadow = True`, active on `LOD1–3`) casts crisp ground shadows in both EEVEE and Cycles (ignored by `.splimp` export). Cycles uses an internal `2.5×` `radiance:base.w` boost while keeping `.splimp` opacity strictly in `[0, 1]`.
  - Scale-invariant clamps (`min_scale`, `max_scale`) and preview distances derived from the bounding-box diagonal $D$.
- **Evaluated Modifiers & Parent Transforms**: `LOD0`, `retained_mesh`, sampling, and `.glb` export evaluate active modifiers (Mirror, Array, Subsurf, Bevel, GeoNodes, Decimate), decompose full `matrix_world` hierarchies (including FBX `world_root` scale/rotation), and handle negative object scales cleanly.
- **Compact `.splimp` Binary Format (`b"SPIM"`, v1, 32 B/splat)**: Little-endian, 16-byte-aligned container pairing an optional `<name>.glb` (`retained_mesh_asset` or `null`) with GPU-ready Y-Up splat LOD payloads.
- **Clean Architecture**: Pure Python stdlib + NumPy in `src/splat_impostor/core/` (zero `bpy` imports); thin Blender 5.3+ adapter in `src/splat_impostor/blender/`.

---

## Installation & Quickstart

### Installation
1. Download `splat_impostor-0.1.0.zip` from the [GitHub Releases](https://github.com/DanAzanza/SplatImpostor/releases) page.
2. Open **Blender 5.3+** and navigate to **Edit → Preferences → Get Extensions**.
3. Open the top-right dropdown menu (∨) → **Install from Disk…** and select `splat_impostor-0.1.0.zip`.
4. Ensure **SplatImpostor** is enabled in the extension list.

### Quickstart
1. Select a target **Mesh** object in the 3D Viewport.
2. Press `N` to open the sidebar and switch to the **SplatImpostor** tab.
3. Choose an asset preset (**`SOLID_ASSET`** for full-mesh props/architecture or **`FOLIAGE_HYBRID`** for retained trunks + alpha-masked foliage cards) and a splat budget (`MEDIUM`, `HERO`, `ULTRA`, or `DISTANT`).
4. Click **Generate Splat Impostor LODs**, then optionally **Export Engine Bundle** to write `<asset>.splimp` (plus `<asset>.glb` when a retained mesh is present).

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

## 50-Model Real-World Stress Test (FabLibrary / Megascans)

To verify stability, binary roundtrip fidelity, and visual parity beyond cherry-picked props, `scripts/benchmark_50_models.py` runs a stratified selection of **50 unique real-world Megascans/FabLibrary assets** across three packs (`African Slate Quarry`: 20, `Junkyard`: 15, `Old Mine`: 15; `44 SOLID_ASSET` + `6 FOLIAGE_HYBRID`, skipping FBX files `> 5 MB`).

All assets were imported into headless **Blender 5.3.1** (`BLENDER_EEVEE`, `384x384`, `24` TAA samples), wired with their sibling 4K PBR textures (including red-channel opacity auto-detection), converted with default budgets (`2000 / 600 / 180` splats), exported to `.splimp`, roundtrip-validated, and compared against `LOD0` geometry-only `.glb` exports. Total runtime: **289.6 s** (~5.8 s/asset incl. import, bake, export, and 7 renders).

Reproduce locally:
```powershell
blender --background --factory-startup --python scripts/benchmark_50_models.py -- `
  --fab-dir "<path-to-FabLibrary>" --limit 50 --out-dir artifacts/benchmark_50
```

![50-model FabLibrary stress-test gallery (LOD0 vs LOD1 across 16 diverse assets)](docs/images/benchmark_50_mosaic.png)

### Aggregate Results (50 / 50 Succeeded, 0 Crashes)

| Metric | Median | Mean | P10 – P90 | Range / Pass Rate |
| :--- | ---: | ---: | :--- | :--- |
| **Pipeline Success / `.splimp` Roundtrip** | — | — | — | **50 / 50 (100.0%)** |
| **Source Triangles (`LOD0`)** | 13,718 | 18,162 | 5,230 – 28,715 | 24 – 129,112 tris |
| **Asset Scale (BBox Diagonal)** | 1.61 m | 2.24 m | 0.27 – 4.57 m | 0.14 – 8.30 m |
| **Generation Time** | 3.97 s | 4.11 s | 3.59 – 4.76 s | 3.49 – 6.18 s |
| **`.splimp` Size vs. `LOD0` Geo `.glb`** | **87.55 KB** | **87.55 KB** | 87.55 – 87.55 KB | **3.57× median** (up to **63.0×**) |
| **Silhouette `IoU LOD1` (side)** | **0.908** | 0.866 | 0.789 – 0.950 | **90.0% `>= 0.78`** |
| **Silhouette `IoU LOD2` (side)** | **0.905** | 0.859 | 0.757 – 0.945 | **94.0% `>= 0.68`** |
| **Silhouette `IoU Top-Down 60°`** | **0.935** | 0.905 | 0.819 – 0.971 | **92.0% `>= 0.75`** |
| **`PSNR LOD1` (union mask)** | **23.31 dB** | 23.05 dB | 19.77 – 25.78 dB | 13.03 – 30.09 dB |
| **`PSNR LOD2` (union mask)** | **22.53 dB** | 22.40 dB | 19.09 – 25.46 dB | 13.16 – 28.16 dB |
| **Contrast `Luma-Std Ratio`** | 0.788 | 1.014 | 0.629 – 1.074 | **94.0% `>= 0.55`** |
| **Luminance Delta (`Luma-Δ%`)** | 16.37% | 20.07% | 5.65% – 33.82% | **44.0% `<= 15%`** (66.0% `<= 20%`) |
| **Dynamic Relighting (min L/R ratio)** | 2.02× | 7.46× | 0.99× – 17.80× | **78.0% `>= 1.25×`** |
| **Floaters (`> 10%` BBox margin)** | **0.00%** | **0.00%** | 0.00% – 0.00% | **50 / 50 (100.0% zero floaters)** |

*(Multi-mesh FBXs—`ufghbgyfa`, `vdjkbfmiw`, `wcskfaidw`—were cleaned to their largest mesh before generation and rendering to avoid sibling-mesh occlusion during measurement.)*

### Per-Pack & Per-Preset Breakdown

| Group | Assets | Mean Tris | Med. Gen | Med. Geo Ratio | Med. `IoU1` | Med. `IoU2` | Med. `PSNR1` | Med. `Luma-Δ%` | Relight Pass |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **African Slate Quarry** | 20 | 19,596 | 4.00 s | 3.62× | 0.903 | 0.918 | 22.45 dB | 13.42% | 85.0% |
| **Junkyard** | 15 | 15,556 | 3.75 s | 3.36× | **0.942** | **0.924** | **25.42 dB** | 18.16% | 86.7% |
| **Old Mine** | 15 | 18,854 | 4.05 s | **3.90×** | 0.862 | 0.857 | 22.86 dB | 21.35% | 60.0% |
| **`SOLID_ASSET` preset** | 44 | 17,029 | 3.97 s | **3.60×** | **0.912** | **0.911** | **24.00 dB** | 16.37% | 75.0% |
| **`FOLIAGE_HYBRID` preset** | 6 | 26,465 | 3.99 s | 0.84× | 0.778 | 0.723 | 18.25 dB | 20.48% | **100.0%** |

### Best vs. Hardest Real-World Archetypes
- **Top 5 by `PSNR LOD1` (all `SOLID_ASSET`, `Junkyard`):** `wcvoegp` (`30.09 dB`, `IoU1 = 0.947`, `LΔ = 3.7%`), `wcljea1` (`28.35 dB`, `IoU1 = 0.949`), `vktifj1ga` (`26.24 dB`), `wcvodih` (`26.01 dB`, `IoU1 = 0.956`), and `wclifak` (`26.00 dB`). Compact, opaque mechanical props and rocks consistently hit **24–30 dB** with near-exact silhouettes (`IoU 0.91–0.96`).
- **Bottom 5 by `PSNR LOD1` (mostly ultra-sparse foliage & flat rubble):** `wk1ncbxja_VarI` (`18.31 dB`, `IoU1 = 0.888`, `RL = 22.9×`), `uddmcgbia_VarJ` (`18.19 dB`, `IoU1 = 0.593`), `xb5ebhf` (`17.88 dB`, flat rubble pile), `uddmcgbia_VarH` (`17.16 dB`, `IoU1 = 0.668`), and `uddmcgbia_VarG` (`13.03 dB`, `IoU1 = 0.136`, only **24 source triangles / 0.18 m** single alpha-cutout twig where 2,000 splats oversample sub-pixel gaps).
- **Relighting & `Luma-Δ%` notes:** Only **26.0%** cleared *every* strict single-asset QA gate simultaneously — primarily due to `Luma-Δ <= 15%` (median `16.4%`, with `66.0% <= 20%`, largely from dark metallic/rusty Megascans assets shifting brightness slightly under constant-normal surfel shading) and **11 / 50** assets scoring `< 1.25×` on strict left/right mean-luma ratio. Those 11 are overwhelmingly flat horizontal rails/mounds (`ul4lehiga`, `wcskfaidw`, `xf3pcdc`) or geometrically asymmetric spikes (`tkpmbcnjw`) where top-facing normals or thicker heads dominate mean brightness regardless of sun side. Conversely, **all 6 foliage assets passed relighting (`100%`, `1.41× – 47.8×`)**, and **all 50 assets had `0.00%` floaters**.

---

## Screen-Size Verification (`50% / 25% / 12.5%`), Cycles Parity & Shadow Proxy

After eliminating inter-splat self-shadowing, matching `Metallic` / `Specular IOR Level`, adding Cycles ray-visibility + opacity parity (`2.5×` internal `radiance:base.w`), tuning edge-sharp 3D-SLIC (`color_weight = 10.0`, `feature_split_weight = 5.0`, `lloyd_iterations = 6`), and attaching the automatic inward-shrunk ~300-tri `ShadowProxy`, three 4K Megascans assets were evaluated at exact vertical screen heights (`50% / 25% / 12.5%` on `1280×720`) in both **EEVEE** (`64` TAA samples) and **Cycles** (`32` CPU samples, denoised).

Reproduce locally:
```powershell
blender --background --factory-startup --python scripts/test_screensize_lods.py -- `
  --fab-dir "<path-to-FabLibrary>" --out-dir artifacts/screensize_qa
```

| Asset | Engine / Budget | `50%` (`LOD1`) | `25%` (`LOD2`) | `12.5%` (`LOD3`) | Ground-Shadow PSNR (vs. No Shadow) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`uiujbcxva`** (metallic barrel, `Metal=1.0`) | **EEVEE** `2k / 600 / 180` | `26.34 dB` · `LΔ 0.2%` · `A 0.970` | `27.28 dB` · `IoU 0.952` | `26.34 dB` · `IoU 0.889` | — |
| | **EEVEE** `4k / 1.2k / 360` | **`27.16 dB`** · `LΔ 0.6%` · `A 0.961` | **`27.84 dB`** · `IoU 0.965` | **`28.64 dB`** · `IoU 0.937` | **`28.43 dB`** (`+5.81 dB`) |
| | **EEVEE** `8k / 2.4k / 600` | **`27.39 dB`** · `LΔ 0.4%` · `A 0.947` | **`29.08 dB`** · `IoU 0.975` | **`29.69 dB`** · `IoU 0.957` | — |
| | **Cycles** `4k / 1.2k / 360` | **`26.21 dB`** · `LΔ 0.2%` · **`A 1.000`** | **`26.54 dB`** · `IoU 0.958` | **`26.87 dB`** · `IoU 0.919` | **`29.10 dB`** (`+6.56 dB`) |
| **`xiwcfassc`** (pallet + tarp, `Metal=0.0`) | **EEVEE** `4k / 1.2k / 360` | **`21.79 dB`** · `LΔ 0.1%` · `A 0.968` | **`22.68 dB`** · `IoU 0.929` | `19.88 dB` · `IoU 0.822` | **`27.21 dB`** (`+2.72 dB`) |
| | **EEVEE** `8k / 2.4k / 600` | **`22.42 dB`** · `LΔ 0.6%` · `A 0.957` | **`23.41 dB`** · `IoU 0.941` | **`22.03 dB`** · `IoU 0.889` | — |
| | **Cycles** `4k / 1.2k / 360` | `20.67 dB` · `LΔ 4.1%` · **`A 1.000`** | `20.52 dB` · `IoU 0.916` | `19.08 dB` · `IoU 0.795` | **`25.93 dB`** (`+2.93 dB`) |
| **`wk1ncbxja_VarA`** (42k-tri shrub) | **EEVEE** `4k / 1.2k / 360` | **`21.02 dB`** · `LΔ 3.2%` · `A 0.818` | **`21.23 dB`** · `IoU 0.902` | **`21.67 dB`** · `IoU 0.904` | — |
| | **Cycles** `4k / 1.2k / 360` | `19.63 dB` · `LΔ 19.9%` · `A 0.945` | `20.07 dB` · `IoU 0.891` | `20.11 dB` · `IoU 0.892` | — |

*(Before these fixes, `uiujbcxva` at `50%` scored `21.56 dB / LΔ 27.4%` in EEVEE with visible diagonal fish-scale self-shadowing; `Cycles` `transparent_max_bounces = 8` vs. `24` produced identical results on `wk1ncbxja_VarA`.)*

![1:1 native-pixel comparison at 50% screen height across EEVEE (LOD0, 4K, 8K) and Cycles (LOD0, 4K)](docs/images/screensize_eevee_vs_cycles_50pct.png)

![Ground-shadow comparison with the automatic ~300-tri ShadowProxy vs. no shadow in EEVEE and Cycles](docs/images/screensize_ground_shadow_eevee_cycles.png)

---

## Honest Verdict: Are 3D Gaussian Splats Viable as Game LODs?

Testing this prototype end-to-end across 50 real 4K Megascans assets, 2,000-instance scattered fields, EEVEE, and Cycles led to a clear, pragmatic conclusion:

**For traditional mesh-based open-world games, classic Octahedral Impostors (such as RAGE / Unreal *ImpostorBaker* / Unity *Amplify*) remain the better choice.**

| Criterion | Decimate Mesh LOD | Octahedral Impostor | SplatImpostor (3DGS LOD) |
| :--- | :--- | :--- | :--- |
| **Draw Geometry (far LOD)** | Hundreds–thousands of tris | **2 triangles (1 quad)** | Hundreds–thousands of overlapping ellipsoids |
| **Texture / Edge Sharpness** | **Full 4K UV detail** | **High (baked atlas views + parallax)** | Soft above ~25% screen height (1 color per splat) |
| **VRAM / Streaming per Asset** | Low geo + full PBR textures | `4–16 MB` atlas (Albedo/Normal/Depth) | **`87.5 KB` fixed (no textures at LOD1–3)** |
| **View-Angle Parallax** | Exact 3D | Quantized cells (slight morphing) | **Continuous 3D volume** (VR / steep flyovers) |
| **Deferred Lighting & Shadows** | Native G-buffer | Native G-buffer + Pixel-Depth-Offset | Needs `ShadowProxy` / sorted blending (no self-shadow) |
| **Best Fit** | **`LOD0–LOD1` (`> 25%` screen)** | **Open-world horizon (`<= 25%`)** | **Extreme VRAM budgets, dense foliage, native 3DGS worlds** |

**Bottom line:** `SplatImpostor` is a working, fast, dynamically relightable research/production tool (`1.8×–4.4×` faster than No LOD and `14%–18%` faster than Decimate Mesh LODs in our 500–2,000-instance EEVEE field benchmark, with a `87.5 KB` texture-free `.splimp` bundle). Even so, for most conventional mesh-based games the strongest LOD chain remains:

`Mesh LOD0 -> Mesh LOD1/2 (> 25% screen height) -> Octahedral Impostor (or SplatImpostor under tight atlas VRAM budgets / native 3DGS pipelines)`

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

# Static type check (pyright standard mode) on core + unit tests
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
- Relighting shader verification targets **EEVEE** (`surface_render_method = 'DITHERED'`). Against high-contrast bright white floors in Blender 5.3.1, stochastic `DITHERED` alpha still lets ~`3–4%` faint floor speckles bleed through dark solid splats (and EEVEE lacks per-pair shadow exclusion for the `ShadowProxy`); sorted alpha-blending rasterizers do not exhibit this artifact.
- In Blender 5.3.1 **Cycles**, native `GAUSSIAN_SPLAT` ray integration produces faint cellular shading blotches on smooth solids up close and darkens foliage by ~`20%` (`transparent_max_bounces = 8` and `24` behave identically).

---

## License

SplatImpostor is licensed under the **GNU General Public License v3.0 or later** (`GPL-3.0-or-later`). See [LICENSE](LICENSE) for details.
