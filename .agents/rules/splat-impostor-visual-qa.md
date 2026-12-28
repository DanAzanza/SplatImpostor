---
trigger: always_on
description: Dual-Verification Visual-QA & Parameter-Tuning rules for SplatImpostor (SOLID_ASSET & FOLIAGE_HYBRID)
---

# Rule: Visual-QA & Parameter-Tuning für SplatImpostor

## Geltungsbereich
Greift nach jeder Änderung an Sampling, Clustering, PCA-Ellipsoid-Fitting, Kovarianz-Merging, Normal-Modi (`SURFACE` / `CANOPY_RADIAL`), AO (`NONE` / `RADIAL_SHELL`), dem Relighting-Shader oder dem `.splimp`-Exporter – und zwingend vor Abschluss eines Tasks.

## Grundprinzip: Dual-Verification (Keine subjektiven Urteile)
Ein einfaches „sieht gut aus“ ist unzulässig. Jede Prüfung kombiniert:
1. **Deterministische Bildmetriken (Python/NumPy)** auf den PNGs in:
   - `artifacts/visual_qa/foliage_hybrid/`
   - `artifacts/visual_qa/solid_prop/`
2. **Direkte visuelle Inspektion** der gerenderten Bilder (`contact_sheet.png` + Einzelrenders).
Widersprechen sich Metrik und visueller Eindruck, gilt der strengere Befund.

---

## Visual-QA-Checkliste (Pass / Fail & Tuning-Hebel)

Prüfe alle 5 Kriterien für jedes Fixture anhand von `compare_side_lod0..3.png`, `compare_topdown_lod0..1.png` und `relight_sun_left/right.png`:

### 1. Silhouette & Volumen-Treue (Side + Top-Down)
- **Messung:** Alpha-Masken-IoU zwischen `LOD0` und `LOD1` (Ziel: `>= 0.78`), `LOD0` und `LOD2` (Ziel: `>= 0.68`) sowie `compare_topdown_lod0` vs. `lod1` (`>= 0.75`).
- **Visuell:** Keine abgeflachten Ebenen in der 60°-Draufsicht, keine markanten Lücken am Rand.
- **Tuning-Hebel bei Fail:** `pca_scale_multiplier` (`±0.15`), Opacity-Kompensation beim Merging.

### 2. Anti-Wattebausch-Check (Schärfe & Struktur)
- **Primäres Gate:** Luminanz-Standardabweichung innerhalb der Objekt-/Kronenmaske: `contrast_luma_std_ratio_lod1 >= 0.55`.
- **Diagnose-Metrik (nicht blockierend):** `contrast_laplacian_ratio_lod1` bleibt als reine Diagnose im Report (`metrics.json`), blockiert aber keinen Pass mehr (native $C^\infty$-Gaussians besitzen prinzipbedingt geringere 1px-Hochfrequenzenergie als harte Dreiecks-/Alpha-Kanten).
- **Visuell:** Keine verwaschene Wolke / Rauch-Anmutung; erkennbare Cluster- bzw. Facettenstruktur.

### 3. Farb- & Helligkeitstreue (sRGB / Linear-Falle)
- **Messung:** Relative Luminanz-Abweichung `LOD1` vs. `LOD0` `<= 15 %`, kein Farb-Drift oder Popping.
- **Tuning-Hebel bei Fail:** sRGB-vs.-Linear-Konvertierung bei Texturen / Color-Attributes prüfen; bei `FOLIAGE_HYBRID` ggf. `ao_strength` senken.

### 4. Dynamisches Relighting & Tiefenwirkung
- **Messung:** `relight_sun_left.png` links `>= 1.25×` heller als rechts; `relight_sun_right.png` rechts `>= 1.25×` heller als links; Coverage jeweils `>= 5 %`.
- **Visuell:** Klare Licht- und Schattenseite, kein Emission-Rest (`Emission Strength = 0.0`).
- **Tuning-Hebel bei Fail:** `normal_mode` prüfen (`SURFACE` ohne Hemisphere-Flip für solide Meshes, `CANOPY_RADIAL` für Vegetation).

### 5. Sauberkeit, Retained-Mesh & Floaters
- **Messung:** `0 %` der Splat-Zentren außerhalb der Original-Bounding-Box plus `10 %` Randtoleranz.
- **Visuell:** Bei `FOLIAGE_HYBRID` bleibt das `retained_mesh` (Stamm) scharf und sichtbar; bei `SOLID_ASSET` wird 100 % des Meshes ohne abgerissene Floaters repräsentiert.

---

## Verbindlicher Auto-Tuning-Loop
1. **Budget:** Maximal **3 Tuning-Iterationen** pro Run.
2. **Isolierte Änderungen:** Höchstens **1–2 Parameter** pro Iteration ändern, danach Unit-Tests + Headless-Visual-QA komplett neu ausführen.
3. **Protokollpflicht:** Tabelle `Iteration | Fixture | Geänderte Parameter | IoU (LOD1) | Luma-Std-Ratio | Lap-Diag | Luma-Delta | Relight-Ratio | Visueller Befund`.
4. **Rollback-Regel:** Fällt eine bereits bestandene Kernmetrik signifikant (z. B. IoU `-0.05`), Änderung zurückrollen.
5. **Sauberer Abbruch:** Nach 3 Iterationen beste Konfiguration behalten und offene Ursachen benennen.
