# SplatImpostor

[![CI](https://github.com/DanAzanza/SplatImpostor/actions/workflows/ci.yml/badge.svg)](https://github.com/DanAzanza/SplatImpostor/actions/workflows/ci.yml)
![Blender 5.3+](https://img.shields.io/badge/Blender-5.3%2B-E87D0D?logo=blender&logoColor=white)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/License-GPL--3.0--or--later-blue.svg)](LICENSE)
![Pyright: Standard](https://img.shields.io/badge/Pyright-standard-3178C6)

**SplatImpostor** is a Blender 5.3+ extension that converts arbitrary 3D meshes (`0.2 m` to `40 m`) and hybrid vegetation assets into dynamically relightable, hierarchical **3D Gaussian Splat LODs** (`LOD1 -> LOD2 -> LOD3`) without spherical harmonics or ML dependencies.

![SplatImpostor tested on 4 real-world Megascans/FabLibrary assets](docs/images/fab_library_showcase.png)

## Installation & Quickstart

1. Download `splat_impostor-0.1.0.zip` from [GitHub Releases](https://github.com/DanAzanza/SplatImpostor/releases).
2. In **Blender 5.3+**, go to **Edit → Preferences → Get Extensions → ∨ → Install from Disk…** and select the ZIP.
3. Select a **Mesh** object, press `N` in the 3D Viewport, and open the **SplatImpostor** tab.
4. Pick a preset (`SOLID_ASSET` or `FOLIAGE_HYBRID`) and budget (`MEDIUM`, `HERO`, `ULTRA`, or `DISTANT`), then click **Generate Splat Impostor LODs**.

## Key Features

- **`SOLID_ASSET` & `FOLIAGE_HYBRID` presets**: Full-mesh conversion with `SURFACE` normals and `ao = 1.0` (including zero-material neutral gray and vertex color support), or retained trunk mesh (with optional `DECIMATE`) plus alpha-clipped foliage cards using `CANOPY_RADIAL` normals and `RADIAL_SHELL` AO.
- **3D-SLIC & hierarchical covariance merging**: Feature-adaptive principal-axis k-d initialization, grid-accelerated Lloyd relaxation over position/normal/albedo, area-calibrated thin surfels, and bottom-up moment matching across `LOD1 -> LOD2 -> LOD3`.
- **Dynamic relighting without SH + `ShadowProxy`**: Stores linear `albedo`, normal, `ao`, and `opacity` per splat with source-matched `Roughness` / `Metallic` / `Specular IOR Level`. Self-shadowing is disabled on splat PointClouds to eliminate fish-scale artifacts, while an automatic inward-shrunk ~300-tri `ShadowProxy` casts ground shadows in both EEVEE and Cycles.
- **Evaluated modifiers & transforms**: Evaluates active modifiers (Mirror, Array, Subsurf, Bevel, GeoNodes, Decimate), decomposes parent hierarchies, handles negative scales, and scales clamps/distances from the bounding-box diagonal.
- **Minimal pure-NumPy core**: `src/splat_impostor/core/` has zero `bpy` imports; `src/splat_impostor/blender/` is a thin Blender 5.3+ adapter.

## Benchmark Highlights

Measured in headless **Blender 5.3.1** on real 4K Megascans/FabLibrary assets (`1280×720`, `BLENDER_EEVEE`, `32` TAA samples).

### Scattered-Field Rendering (120 m × 120 m, shared instancing)

| Instances | No LOD | Mesh LOD (Decimate) | SplatImpostor | Speedup vs. No LOD / Mesh LOD |
| ---: | ---: | ---: | ---: | :--- |
| **100** | 778.8 ms | 492.1 ms | **425.5 ms** | **1.83× / 1.16× (+13.5%)** |
| **500** | 1,968.1 ms | 710.9 ms | **583.2 ms** | **3.37× / 1.22× (+18.0%)** |
| **2,000** | 4,796.8 ms | 1,288.0 ms | **1,083.2 ms** | **4.43× / 1.19× (+15.9%)** |

![500-instance scattered field comparing No LOD, Mesh LOD, and SplatImpostor](docs/images/benchmark_field_500.png)

### 50-Model Stress Test & Screen-Size Parity

- **50-model FabLibrary stress test** (`44 SOLID_ASSET` + `6 FOLIAGE_HYBRID`, `2000/600/180` splats, `289.6 s`): **50/50** succeeded with **0.00% floaters**, median `IoU LOD1 = 0.908` (`90% >= 0.78`), `IoU LOD2 = 0.905` (`94% >= 0.68`), `IoU Top-Down = 0.935` (`92% >= 0.75`), `PSNR LOD1 = 23.31 dB`, `Luma-Δ = 16.37%`, and relighting pass rate `78.0% >= 1.25×` (`100%` on foliage).
- **EEVEE vs. Cycles at `50% / 25% / 12.5%` screen height** (`4000/1200/360` budget, `ShadowProxy` enabled):
  - `uiujbcxva` (metallic barrel): EEVEE `27.16 / 27.84 / 28.64 dB`, Cycles `26.21 / 26.54 / 26.87 dB` (`+5.81 dB` / `+6.56 dB` ground-shadow PSNR).
  - `xiwcfassc` (pallet + tarp): EEVEE `21.79 / 22.68 / 19.88 dB`, Cycles `20.67 / 20.52 / 19.08 dB`.
  - `wk1ncbxja_VarA` (42k-tri shrub): EEVEE `21.02 / 21.23 / 21.67 dB`, Cycles `19.63 / 20.07 / 20.11 dB`.

![1:1 comparison at 50% screen height across EEVEE and Cycles](docs/images/screensize_eevee_vs_cycles_50pct.png)

Reproduce locally with `scripts/benchmark_lods.py`, `scripts/benchmark_50_models.py`, and `scripts/test_screensize_lods.py`.

## Honest Verdict: Are 3D Gaussian Splats Viable as Game LODs?

For conventional mesh-based open-world games, classic **Octahedral Impostors** remain the stronger choice.

| Criterion | Decimate Mesh LOD | Octahedral Impostor | SplatImpostor (3DGS LOD) |
| :--- | :--- | :--- | :--- |
| **Draw Geometry (far LOD)** | Hundreds–thousands of tris | **2 triangles (1 quad)** | Hundreds–thousands of ellipsoids |
| **Texture / Edge Sharpness** | **Full 4K UV detail** | **High (baked atlas views)** | Soft above ~25% screen height |
| **VRAM / Streaming per Asset** | Low geo + full PBR textures | `4–16 MB` atlas | **`~87.5 KB` compact splat data (no textures at LOD1–3)** |
| **View-Angle Parallax** | Exact 3D | Quantized cells | **Continuous 3D volume** |
| **Deferred Lighting & Shadows** | Native G-buffer | Native G-buffer + PDO | Needs `ShadowProxy` (no self-shadow) |
| **Best Fit** | **`LOD0–LOD1` (`> 25%` screen)** | **Open-world horizon (`<= 25%`)** | **Extreme VRAM budgets, dense foliage, 3DGS worlds** |

**Bottom line:** `SplatImpostor` is fast and compact in large EEVEE fields (`1.8×–4.4×` vs. No LOD, `14%–18%` vs. Decimate Mesh LODs), but for most mesh-based games `Mesh LOD0 -> Mesh LOD1/2 -> Octahedral Impostor` remains the better default.

## Tests & Known Limitations

```powershell
# Host unit tests (pure NumPy core)
py -m pytest tests/unit -v

# Static type check (pyright standard mode)
pyright src/splat_impostor/core tests/unit

# Headless Blender 5.3+ E2E suite & Visual-QA
py scripts/run_visual_qa.py
```

- Procedural shader graphs driving `Base Color` are not baked (`Image Texture -> Color Attribute -> Base Color -> Neutral Gray`).
- Static impostors only; armatures and shape keys are evaluated at the current pose.
- Camera distance drivers track `scene.camera`, not free viewport orbit.
- In Blender 5.3.1, stochastic EEVEE `DITHERED` alpha can leak faint speckles against bright white backgrounds, and Cycles `GAUSSIAN_SPLAT` ray integration darkens foliage by ~`20%` with minor blotches on smooth solids up close.

## License

SplatImpostor is licensed under the **GNU General Public License v3.0 or later** (`GPL-3.0-or-later`). See [LICENSE](LICENSE) for details.
