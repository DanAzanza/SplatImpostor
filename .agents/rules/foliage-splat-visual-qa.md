---
trigger: always_on
description: Visual-QA & Parameter-Tuning rules, dual-verification checklist, and 3-iteration auto-tuning loop for FoliageSplatLOD
---

# Rule: Visual-QA & Parameter-Tuning für FoliageSplatLOD

## Geltungsbereich
Greift nach jeder Änderung an Sampling, Clustering, PCA-Ellipsoid-Fitting, Kovarianz-Merging, Canopy-Normalen, AO oder dem Relighting-Shader – und zwingend vor Abschluss eines Tasks.

## Grundprinzip: Dual-Verification (Keine subjektiven Urteile)
Ein einfaches „sieht gut aus“ ist unzulässig. Jede Prüfung kombiniert:
1. **Deterministische Bildmetriken (Python/NumPy)** auf den PNGs in `artifacts/visual_qa/`.
2. **Direkte visuelle Inspektion** der gerenderten Bilder (`contact_sheet.png` + Einzelrenders).
Widersprechen sich Metrik und visueller Eindruck, gilt der strengere Befund.

---

## Visual-QA-Checkliste (Pass / Fail & Tuning-Hebel)

Prüfe alle 5 Kriterien anhand von `compare_side_lod0..3.png`, `compare_topdown_lod0..1.png` und `relight_sun_left/right.png`:

### 1. Silhouette & Volumen-Treue (Side + Top-Down)
- **Messung:** Alpha-Masken-IoU (Intersection over Union) der Krone zwischen `LOD0` und `LOD1` (Ziel: `>= 0.78`) sowie `LOD0` und `LOD2` (Ziel: `>= 0.68`). Gleicher Check für `compare_topdown_lod0` vs. `lod1` (`>= 0.75`).
- **Visuell:** Keine abgeflachten Ebenen in der 60°-Draufsicht, keine markanten Lücken am Kronenrand.
- **Tuning-Hebel bei Fail:**
  - Krone zu klein / löchrig -> `pca_scale_multiplier` schrittweise anheben (`+0.15`) oder Opacity-Kompensation beim Merging erhöhen.
  - Krone aufgebläht -> `pca_scale_multiplier` senken (`-0.15`), maximale Splat-Achsenlänge strenger clampen.

### 2. Anti-Wattebausch-Check (Schärfe & Struktur)
- **Messung:** Vergleiche die lokale Kontrast-/Kanten-Varianz (z. B. Laplacian-Varianz oder Luminanz-Standardabweichung innerhalb der Kronenmaske) von `LOD1` zu `LOD0`. Ziel: `LOD1` behält mindestens `45 %` der lokalen Kontraststruktur von `LOD0` (darunter = matschiger Nebel/Wattebausch).
- **Visuell:** Einzelne Laub-Cluster müssen noch erkennbar strukturiert wirken, nicht wie eine glatte grüne Wolke oder verwaschener Rauch.
- **Tuning-Hebel bei Fail:**
  - Zu wattig/neblig -> `pca_scale_multiplier` reduzieren (typischer Sweet Spot: `1.2` bis `1.6`), `min_opacity` anheben, `max_anisotropy` prüfen (zu kugelige Splats erzeugen Wolken-Look; leicht flache Cluster-Ellipsoide behalten Blatt-Charakter).
  - Zu körnig/löchrig („Schweizer Käse“) -> `pca_scale_multiplier` leicht erhöhen oder Cluster-Mindestpunktzahl anpassen.

### 3. Farb- & Helligkeitstreue (sRGB / Linear-Falle)
- **Messung:** Mittlere Luminanz und RGB-Mittelwert innerhalb der Kronenmaske (`LOD1` vs. `LOD0`). Ziel: Relative Luminanz-Abweichung `<= 15 %`, kein deutlicher Farb-Drift (z. B. ausgewaschenes Hellgrün oder abgesoffenes Schwarzgrün).
- **Visuell:** `LOD0` und `LOD1` dürfen beim Umschalten keinen sichtbaren Helligkeits- oder Sättigungssprung („Popping“) haben.
- **Tuning-Hebel bei Fail:**
  - `LOD1` deutlich zu hell/milchig -> Farb-Konvertierung beim Auslesen von `image.pixels` prüfen (sRGB vs. Linear-Space im Blender-Shader!).
  - `LOD1` deutlich zu dunkel -> `ao_strength` reduzieren oder prüfen, ob zu viele halbtransparente Splats sich dunkel überlagern.

### 4. Dynamisches Relighting & Tiefenwirkung
- **Messung:** Auf `relight_sun_left.png` muss die linke Kronenhälfte mindestens Faktor `1.25` heller sein als die rechte; auf `relight_sun_right.png` umgekehrt (rechte Hälfte `>= 1.25x` heller als linke).
- **Visuell:** Klar erkennbare Licht- und Schattenseite, weicher Übergang ohne hartes Flickern, dunklerer Kronenkern (Fake-AO) für räumliche Tiefe.
- **Tuning-Hebel bei Fail:**
  - Zu flach / gleichmäßig hell -> `canopy_normal`-Anteil erhöhen, Shader auf Emission-Reste prüfen (Emission muss `0` sein), `ao_strength` leicht erhöhen.
  - Zu harte / fleckige Schatten -> `canopy_normal` stärker Richtung sphärischem Kronen-Zentrum glätten.

### 5. Hybrid-Sauberkeit & Floaters
- **Messung:** `0 %` der Splat-Zentren liegen außerhalb der Original-Kronen-Bounding-Box plus `10 %` Randtoleranz.
- **Visuell:** Stamm-Mesh bleibt scharf und sichtbar; keine abgerissenen schwebenden Punkte neben dem Baum.
- **Tuning-Hebel bei Fail:** `alpha_threshold` beim Sampling anheben (`0.5 -> 0.65`), statistischen Outlier-Filter vor dem Clustering schärfen.

---

## Verbindlicher Auto-Tuning-Loop
1. **Budget:** Maximal **3 Tuning-Iterationen** pro Run. Keine Endlosschleifen.
2. **Isolierte Änderungen:** Ändere pro Iteration höchstens **1 bis 2 Parameter**, generiere die LODs neu und führe Unit-Tests + Headless-Visual-QA komplett neu aus.
3. **Protokollpflicht:** Dokumentiere jede Iteration knapp in einer Tabelle:
   `Iteration | Geänderte Parameter | IoU (LOD1) | Kontrast-Ratio | Luma-Delta | Relight-Ratio | Visueller Befund`
4. **Rollback-Regel:** Verschlechtert ein Tuning-Schritt eine bereits bestandene Kernmetrik signifikant (z. B. IoU fällt um mehr als `0.05`), rolle die Änderung zurück.
5. **Sauberer Abbruch:** Sind nach 3 Iterationen noch Kriterien rot, stoppe den Loop, behalte die beste erreichte Konfiguration und benenne im Abschlussbericht konkret die vermutete Ursache (z. B. Shader-Limitierung in Blender 5.3 statt Parameterproblem).
6. Teste selbständig in Blender per MCP oder cli.
