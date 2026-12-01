# MonoPoseInjuryBiomechanics

**Single-Camera Pose & MuJoCo Biomechanics Analyzer** — Lawrence Technological University Experimental Biomechanics Laboratory (LTU EBL, Dr. Eric G. Meyer).

**Live Web App:** https://ltuebl.github.io/MonoPoseInjuryBiomechanics/  
**Lab Portal:** https://ltuebl.github.io/

A 100% client-side, zero-build-step web application that extracts 13 lower-extremity & trunk landmarks from single-camera sports/injury videos via **MediaPipe PoseLandmarker**, normalizes kinematics to the **Unified ISB / Grood & Suntay Coordinate Standard**, executes a **500 Hz MuJoCo WASM (`mujoco-js`)** lower-extremity impact twin rendered in **Three.js**, and evaluates **Meyer Lab knee (`K1`–`K5`) & ankle (`A1`–`A3`) failure mechanisms**, **Button/Wei/Meyer (2013)** shoe-stiffness transfer, **6-zone tibial plateau PTOA & FEA Tresca exceedances**, and **7-item OpenLESS** screening.

---

## Key Features

1. **Tab 1 — Video Input, ROI Target Lock & Benchmark Cases**
   - Instant precomputed MediaPipe-33 trajectories (`data/demo_celebrations.json`) or live browser MediaPipe re-extraction on 3 NFL jump-landing celebration clips (`tulloch`, `houston`, `hutchinson`).
   - Drag-and-drop local video upload (`MP4`/`MOV`/`WebM`) with click-to-lock athlete ROI targeting (`targetNormPt`).
   - Adaptive **1-Euro (`1€`)** + zero-phase **4th-order Butterworth** filtering (`3–10 Hz`), median bone-length invariance, and **auto-gravity plausibility calibration** for slow-motion footage (`0.25×–1.00×`).
   - Subject anthropometrics, 6 playing surfaces (`FieldTurf`, `AstroPlay`, `Natural Grass Sand`, `Natural Grass Native`, `Turf PE + Nylon Root`, `Hardwood Court`), shoe/tape rotational stiffness (`10–55 N·m/deg` + presets), and morphological risk multipliers (**PTS**, **MTD**, **ACL CSA**).

2. **Tab 2 — Pose & 3D MuJoCo Physics Studio**
   - Synchronized 2D video + 13-keypoint skeleton + `COM_BOS` floor projection HUD alongside an interactive **Three.js** 3D biomechanical twin with dynamic Meyer-threshold stress spheres, GRF arrows, CoM trail, and `Follow / Sagittal / Frontal / Axial` camera presets.
   - Frame-by-frame playback (`0.1×`–`1.0×`), annotated `P1 (IC)` / `Collapse` scrubber pins, **manual IC frame override (`-1` / `+1` / `Auto`)**, and clickable synchronized **Chart.js** kinematics & kinetics time-series plots with `P2 (0–50 ms)` shading and Meyer threshold lines.

3. **Tab 3 — Injury Mechanisms, Button Sweep & PTOA Map**
   - Explicit causal timing separation between **`P2` (0–50 ms)** rupture mechanics and **`P3` (>50 ms)** post-rupture secondary collapse.
   - Ranked diagnostic cards for **`K1`–`K5`** (Axial TFC/URL, ITT Turf Torsion, Dynamic Valgus Collapse, Hyperextension, Direct Contact) and **`A1`–`A3`** (High Ankle ATiFL, Deltoid/Complex ATiFL+ADL, Lateral Supination).
   - **Button, Wei, Meyer & Haut (2013)** shoe/tape rotational stiffness sweep (`10–55 N·m/deg`).
   - Interactive **6-zone Tibial Plateau PTOA & FEA Tresca SVG map** (`≥25 MPa` acute chondrocyte death, `≥30 MPa` severe microcrack, `AC`/`TB`/`SB` Tresca limits, and MRI bone-bruise match).
   - **OpenLESS 7-item** automated jump-landing error table, **3-case NFL celebration benchmark comparison**, and **CSV / JSON / jsPDF report** exports.

4. **Tab 4 — 2024–2026 Pose & Physics Literature**
   - Synthesis of `OpenCap Monocular`, `WHAM`, `GVHMR`, `CameraHMR`, `SAM 3D Body`, `BioPose`, `PBL`, `PhysPT`, `MonoMSK`, `GRF-MV`, `arXiv:2605.24776`, `AddBiomechanics 1.0`, `Sports2D/Pose2Sim`, and `MuJoCo WASM`, plus KaTeX equations and Meyer Lab thresholds.

---

## Included NFL Celebration Benchmark Cases (`data/demo_celebrations.json`)

| Case | Athlete & Event | Injured Limb | Surface | Camera View | Slow-Mo | IC Frame |
|---|---|---|---|---|---|---|
| `tulloch` | Stephen Tulloch (#55) — Lions vs. Packers (2014) | Left | FieldTurf | Oblique-Sagittal | `0.70×` | `78` |
| `houston` | Lamarr Houston (#99) — Bears vs. Patriots (2014) | Right | FieldTurf | Oblique-Frontal | `0.70×` | `75` |
| `hutchinson` | Aidan Hutchinson (#97) — Split-Stance Celebration | Left | FieldTurf | Sagittal | `0.85×` | `19` |

---

## Unified Coordinate Standard (`ISB / Grood & Suntay`)

- **Knee:** `+` Flexion (`−` Hyperextension, `0°` full extension) · `+` Valgus / Abduction (`−` Varus) · `+` Internal Tibial Rotation (`ITR`)
- **Ankle:** `+` Dorsiflexion (`−` Plantarflexion, `0°` neutral `90°` shank–foot) · `+` Inversion (`−` Eversion) · `+` Internal Foot Rotation (`−` External Rotation `TI_rot`)
- **Trunk:** `+` Posterior / Upright (`URL`) · `−` Forward Lean (`LFL`)
- **MuJoCo World (`Z-Up`) → Three.js (`Y-Up`):** `(mx, my, mz) → (mx, mz, -my)`

---

## Local Usage & Python Precomputation

Because the app uses native ES modules and loads `data/demo_celebrations.json` and `videos/*.mp4` via `fetch`, serve the directory over a local HTTP server (no build step required):

```bash
cd MonoPoseInjuryBiomechanics
python -m http.server 8000
# Open http://localhost:8000/
```

To regenerate `data/demo_celebrations.json` from the MP4 clips using YOLOv8n + MediaPipe PoseLandmarker (Heavy):

```bash
python python/precompute_demos.py
```

---

## License

Released under the [MIT License](LICENSE) — Lawrence Technological University Experimental Biomechanics Laboratory (LTU EBL).
