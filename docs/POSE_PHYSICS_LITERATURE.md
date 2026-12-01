# Single-Camera Video Pose + Physics Simulation Literature Synthesis (2024–2026)

**Project:** `MonoPoseInjuryBiomechanics` — Orthopaedic & Sports Injury Biomechanics Laboratory (Dr. Eric G. Meyer, PhD, Lawrence Technological University)  
**Companion Specification:** [`MASTER_SPECS.md`](file:///c:/Users/emeyer/Documents/Work/Teaching/Orthopedics/S2027/ACLMechanisms/MASTER_SPECS.md)  
**Scope:** Synthesis of 2024–2026 peer-reviewed journals, conference proceedings, and preprints bridging monocular human pose/mesh recovery, signal-processing/differentiable inverse dynamics, physics-informed musculoskeletal simulation, and real-world ACL / syndesmotic ankle injury classification — plus an explicit architecture mapping from **Server/GPU Research Pipelines** to **Browser-Native WASM/WebGL Inference** (`MediaPipe Pose` / `1€ Filter` / `mujoco-js`).

---

## 1. Executive Takeaway: Why Monocular Video Needs Physics & Temporal Normalization

Extracting clinically meaningful knee and ankle injury mechanics (`P1` Initial Contact `t = 0 ms`, `P2` Causal Rupture Window `0–50 ms`, and `P3` Secondary Collapse `50–250+ ms`) from single-camera broadcast or smartphone video exposes three fundamental failure modes of raw computer-vision (CV) keypoint detectors:

1. **The "MPJPE vs. Joint-Angle" Paradox:** Standard 3D pose benchmarks optimize Mean Per-Joint Position Error (`MPJPE`), which weights positional error isotropically across Euclidean joint centers. Small errors perpendicular to a bone axis—or misoriented hip/pelvis twist—leave `MPJPE` low (`35–50 mm`) while corrupting internal anatomical rotations (knee valgus/varus, internal tibial rotation `ITR`, ankle plantar/dorsiflexion) by `10°–20°+`.
2. **Perspective & Out-of-Plane Valgus Aliasing:** As documented in [`Carlson2016_ReviewACLvideos.pdf`](file:///c:/Users/emeyer/Documents/Work/Teaching/Orthopedics/S2027/ACLMechanisms/01_references/01_Knee_ACL_Injury_Mechanisms_and_Kinematics/Carlson2016_ReviewACLvideos.pdf) and [`Utturkar2012valgus%20collapse.pdf`](file:///c:/Users/emeyer/Documents/Work/Teaching/Orthopedics/S2027/ACLMechanisms/01_references/01_Knee_ACL_Injury_Mechanisms_and_Kinematics/Utturkar2012valgus%20collapse.pdf), single-camera 2D projections diverge from 3D model-based image matching (`MBIM`) by `19°` in flexion and `5.1°` in valgus at `33 ms` (`P2`), and hip internal rotation + tibial external rotation can mimic apparent coronal valgus (`CPA = +5.3°`) despite true joint varus (`V/V = -1.0°`).
3. **1,000× Noise Amplification in Inverse Dynamics:** Differentiating discrete per-frame pose estimates twice ($\ddot{q} \approx \Delta^2 q / \Delta t^2$) to compute joint moments and ground reaction forces (`GRF`) amplifies high-frequency pose jitter by **~1,000×**—and **10× worse** at proximal joints (hip/spine) than distal segments (`arXiv:2605.24776`).

Modern 2024–2026 pipelines solve these failures by combining **world-grounded / gravity-aligned mesh recovery**, **anatomically constrained inverse kinematics (`OpenSim` / `NeurIK` / `SKEL` / `MHR`)**, **adaptive or zero-phase low-pass filtering**, and **physics-informed dynamics (`Euler-Lagrange`, `ODE`, `MuJoCo`)**.

---

## 2. Monocular & Smartphone Biomechanics Pipelines (OpenCap, OpenLESS, BioPose, PBL)

### 2.1 OpenCap Monocular
* **Citation:** Gilon, S., Miller, E. Y., & Uhlrich, S. D. (March 2026). *OpenCap Monocular: 3D Human Kinematics and Musculoskeletal Dynamics from a Single Smartphone Video*. `arXiv:2603.24733` (Movement Bioengineering Lab, University of Utah).
* **Methodology:** Replaces OpenCap's calibrated multi-camera triangulation front-end with single-camera world-grounded 3D human mesh recovery (**WHAM**), followed by **OpenSim** musculoskeletal inverse-kinematics optimization (enforcing anatomical joint DOFs and segment-length consistency across the trial) and a **hybrid physics simulation + machine-learning dynamics** stage to predict ground reaction forces and joint moments (e.g., external knee adduction moment `KAM` and knee extension moment `KEM`).
* **Quantitative Performance:** Validated against laboratory marker-based motion capture and force plates across walking, squatting, and sit-to-stand tasks, achieving **`4.8°` rotational degree-of-freedom MAE** and **`3.4 cm` pelvis translation MAE**—a **50–70% accuracy improvement** over raw off-the-shelf computer-vision pose estimation.
* **Relevance to `MonoPoseInjuryBiomechanics`:** Proves that a *single static camera* can recover clinically actionable knee sagittal and frontal moments when vision outputs are constrained by a scaled anatomical skeleton and physical contact dynamics.

### 2.2 OpenCap (Multi-View) & Marker Augmenter
* **Citation:** Uhlrich, S. D., Falisse, A., Kidziński, Ł., Muccini, J., Ko, M., Chaudhari, A. S., Hicks, J. L., & Delp, S. L. (2023). *OpenCap: Human movement dynamics from smartphone videos*. **PLOS Computational Biology**, 19(10), e1011462. DOI: `10.1371/journal.pcbi.1011462`.
* **Methodology:** Synchronizes 2+ smartphones, extracts 2D keypoints (`OpenPose` / `HRNet`), triangulates 3D sparse keypoints, and applies an LSTM **Marker Augmenter** trained on large optical motion-capture datasets to synthesize 43 anatomical 3D virtual markers (including pelvis ASIS/PSIS, medial/lateral femoral epicondyles, malleoli, and calcaneus/metatarsals) prior to OpenSim IK and optimal-control musculoskeletal simulation.
* **Key Takeaway for Keypoint Selection:** Sparse 17-keypoint CV skeletons lack the anatomical landmarks (heel, 1st/5th metatarsal, pelvic tilt) needed to resolve ankle plantarflexion/dorsiflexion and 3D tibial orientation—reinforcing `MASTER_SPECS.md` §2.3's requirement for `MediaPipe-33` (including `Heel` and `Foot_Index`) or anatomical marker augmentation.

### 2.3 OpenLESS (Automated Jump-Landing ACL Screening Validation)
* **Citation:** Turner, J. A., Reiche, E. T., Hartshorne, M. T., Lee, C. C., Blodgett, J. M., & Padua, D. A. (2024). *Open Source, Open Science: Development of OpenLESS as the Automated Landing Error Scoring System*. **medRxiv** (2024; later published in *Journal of Athletic Training*). DOI: `10.1101/2024.11.28.24318160`.
* **Methodology & Validation:** Automates the 17-item clinical Landing Error Scoring System (`LESS`, cf. [`PaduaLESS.pdf`](file:///c:/Users/emeyer/Documents/Work/Teaching/Orthopedics/S2027/ACLMechanisms/01_references/05_Injury_Prevention_Bracing_Taping_and_Training/PaduaLESS.pdf)) using OpenCap markerless 3D kinematics during drop-vertical-jump landings, achieving **`r ≈ 0.84`** correlation against gold-standard Vicon optical motion capture for composite landing risk scoring.
* **Relevance:** Directly validates automated markerless extraction of `P1` (`IC`) knee flexion, trunk lean, heel-vs-toe strike (`URL` vs `LFL`), and dynamic knee valgus excursion (`ΔValgus_IC`) for ACL injury screening.

### 2.4 BioPose
* **Citation:** Koleini, F., et al. (2025). *BioPose: Biomechanically-accurate 3D Pose Estimation from Monocular Videos*. **IEEE/CVF Winter Conference on Applications of Computer Vision (WACV 2025)**. `arXiv:2501.07800`.
* **Methodology:** Couples a **Multi-Query Human Mesh Recovery (`MQ-HMR`)** transformer backbone with a **Neural Inverse Kinematics (`NeurIK`)** solver trained on anatomical joint degrees of freedom rather than unconstrained SMPL ball-and-socket rotations.
* **Contribution:** Enforces physiological hinge/saddle constraints at the knee and ankle directly inside the neural network's kinematic chain, eliminating physically impossible hyper-valgus or axial-twist hallucinations common in unconstrained HMR regressors.

### 2.5 Portable Biomechanics Laboratory (PBL)
* **Citation:** Peiffer, J. D., Shah, K., Djuraskovic, I., Anarwala, S., Abdou, K., Patel, R., Jayabalan, P., Pennicooke, B., & Cotton, R. J. (2024–2026). *Portable Biomechanics Laboratory: Clinically Accessible Movement Analysis from a Handheld Smartphone*. **npj Digital Medicine** / arXiv preprint (Shirley Ryan AbilityLab & Northwestern University).
* **Methodology & Validation:** Fits an anatomically constrained biomechanical skeleton to video from an *uncalibrated, handheld, moving* smartphone camera using multi-frame camera trajectory optimization and learned anatomical priors. Achieves **`< 3°` mean joint-angle error** against laboratory optical motion capture across healthy, neurological, and prosthetic cohorts.
* **Relevance to Game Film:** Broadcast NFL/NBA cameras pan, tilt, and zoom continuously (unlike static lab tripods). PBL and WHAM/GVHMR demonstrate that separating camera ego-motion from athlete global translation is essential before computing `URL` trunk inclination ($\theta_{\text{thorax}}$) or Base-of-Support offset ($\text{COM}_{\text{BOS}} / L_{\text{femur}}$).

---

## 3. World-Grounded & Perspective-Aware 3D Human Mesh Recovery (HMR)

Standard 2D-to-3D lifters predict skeletons in *camera-relative* coordinates under weak-perspective assumptions, which distort sagittal knee flexion and apparent valgus whenever the camera is elevated, zoomed, or panning. Four 2024–2026 foundation models resolve this:

| Model | Authors & Venue | Identifier | Core Architectural Innovation | Biomechanical Advantage for Injury Video |
|---|---|---|---|---|
| **WHAM** | Shin, S., Kim, J., Halilaj, E., & Black, M. J. (**CVPR 2024**) | `arXiv:2312.07531` | Combines 2D keypoint trajectories, visual SLAM camera angular velocity, and foot-ground contact prediction to recover **world-grounded** 3D motion. | Separates camera pan from athlete pelvis velocity; prevents foot-sliding artifacts; serves as OpenCap Monocular's vision backbone. |
| **GVHMR** | Shen, Z., et al. (**SIGGRAPH Asia 2024**) | `arXiv:2409.06662` | Introduces a **Gravity-View (`GV`) coordinate frame** aligned with physical gravity $-\vec{g}$ and camera view per frame. | Eliminates yaw/roll drift on long panning clips; guarantees upright vertical $+Y_G$ reference for `URL` posterior trunk lean ($\theta_{\text{thorax}}$). |
| **CameraHMR** | Patel, P., & Black, M. J. (**3DV 2025**) | `arXiv:2411.08128` | Pairs full-perspective camera projection with **`HumanFoV`**, a learned focal-length / field-of-view estimator. | Corrects perspective foreshortening under wide-angle or telephoto broadcast lenses (critical for `2D` vs `3D` valgus/flexion distortion). |
| **SAM 3D Body** (`3DB`) | Yang, X., et al. (**Meta AI, 2025/CVPR**) | `arXiv:2602.15989` (`facebookresearch/sam-3d-body`) | Promptable full-body HMR (accepts 2D keypoints/masks as prompts) built on the **Momentum Human Rig (`MHR`, `arXiv:2511.15586`)**, decoupling skeletal kinematics from soft-tissue shape. | Allows clinician-guided prompting of the injured athlete during crowded tackle/pileup occlusions (`K5`, `A1`); `MHR` provides clean skeletal rig decoupling vs. SMPL. |

---

## 4. Signal Conditioning & Noise Amplification in Inverse Dynamics

### 4.1 "How Noisy Poses Break Inverse Dynamics" (`arXiv:2605.24776`)
* **Citation:** Kim, D., Kim, C., Jeong, E., Kwon, Y., & Hwang, S. J. (May 2026). *How Noisy Poses Break Inverse Dynamics: Analysis and Mitigation for Video-Based Joint Torque Estimation*. `arXiv:2605.24776` (Emory University & Yonsei University).
* **Core Finding — ~1,000× Noise Amplification:** Frame-by-frame pose estimators exhibit sub-centimeter/few-degree high-frequency jitter ($\epsilon$) that appears visually benign. However, computing angular velocities ($\dot{q}$) and accelerations ($\ddot{q}$) via finite differences scales noise as $\epsilon / \Delta t^2$, amplifying pose estimation error by **~1,000×** into joint-torque error.
* **Proximal Vulnerability:** Because proximal joints carry the inertial mass and moment arms of the entire distal kinematic chain, **hip and spine torque errors are up to 10× worse** than distal joints (wrist/ankle).
* **Mitigation — `SMPL-Dynamics` & Filtering:** The authors demonstrate that proper low-pass filtering (e.g., Butterworth) before differentiation dramatically reduces error, and introduce **`SMPL-Dynamics`**—a fully differentiable Recursive Newton-Euler Algorithm (`RNEA`) for SMPL requiring no external simulator—which refines pose trajectories via physics-consistency gradients to cut **torque error by up to 93%** with negligible visual pose change.

### 4.2 Real-Time vs. Offline Filtering Standards
* **One-Euro (`1€`) Filter (Online / Browser Real-Time):**
  * *Citation:* Casiez, G., Roussel, N., & Vogel, D. (2012). *1€ Filter: A Simple Speed-based Low-pass Filter for Noisy Input in Interactive Systems*. **ACM CHI 2012**, pp. 2527–2530. DOI: `10.1145/2207676.2208639`.
  * *Mechanism:* Adaptive first-order exponential low-pass filter whose cutoff frequency $f_c = f_{c,\min} + \beta |\dot{\hat{x}}|$ scales linearly with signal speed. At low velocity (stance/post-collapse), low $f_{c,\min}$ suppresses keypoint jitter; during explosive `P2 (0–50 ms)` deceleration or valgus snap, high $\beta |\dot{\hat{x}}|$ raises $f_c$ to preserve peak amplitude with minimal phase lag. Ideal for live webcam or interactive browser playback.
* **Zero-Phase 4th-Order Butterworth Filter (Offline / Post-Capture Replay):**
  * *Standard Biomechanics Protocol (`Winter` / `OpenSim` / `arXiv:2605.24776`):* Forward–backward (`filtfilt`) 2nd-order Butterworth (effective 4th-order, **zero phase shift**) at $f_c \approx 6\text{–}12\text{ Hz}$ for standard 30–60 fps kinematics, ensuring exact temporal alignment of `IC (t = 0 ms)` and peak moments without the group delay of causal filters. Note: For `30 fps` (`33.3 ms/frame`) game clips, Nyquist is `15 Hz`, so $f_c \in [6, 10]\text{ Hz}$ must be applied carefully so `P2` (`0–50 ms`) transients are not over-damped.

---

## 5. Physics-Informed Dynamics, Ground Reaction Forces & Musculoskeletal Simulation

Moving from kinematics ("what angle did the knee reach?") to kinetics ("did `TFC` exceed `6.0 kN` / `3.7 kN`, `ITT` exceed `41 N·m`, or ankle torque exceed `71 N·m`?") requires solving Newton–Euler equations with ground contact constraints:

1. **PhysPT** — Zhang, Y., et al. (**CVPR 2024**, `arXiv:2404.04430`): *PhysPT: Physics-aware Pretrained Transformer for Estimating Human Dynamics from Monocular Videos*. Self-supervised transformer embedding **Euler-Lagrange equations of motion** and explicit **foot-ground contact force losses** to refine monocular kinematics and infer external contact forces and internal joint torques without force plates.
2. **GRF-MV** — Katsu, J., Dasgupta, E., & Chang, H. J. (**BMVC 2024** / ANIMA Workshop, Univ. of Birmingham): *GRF-MV: Ground Reaction Force Estimation from Monocular Video*. Pairs deep 3D mesh recovery (`HybrIK-XL`) with physics-based trajectory optimization to recover 3D Ground Reaction Forces (`vGRF` and shear `pGRF/mGRF`) from a single camera.
3. **MonoMSK** — Koleini, F., et al. (Nov 2025, `arXiv:2511.19326`): *MonoMSK: Monocular 3D Musculoskeletal Dynamics Estimation*. Extends `BioPose` with a transformer-based inverse dynamics predictor coupled to an **ODE-based forward musculoskeletal physics layer**, enforcing dynamic consistency between estimated 3D joint angles, ground reaction forces, and net joint moments.
4. **MusclePose & SPUD (`SKEL` + Muscle Torque Generators)** — Univ. of Waterloo (2025–2026): Replaces graphics-oriented SMPL joints with **`SKEL`** (an anatomically accurate biomechanical skeleton with realistic rotational axes) and regularizes monocular pose optimization with **muscle torque generators** (`MusclePose`) and **diffusion-based kinetic/bone priors** (`SPUD`) for dynamic sports maneuvers.
5. **Sports2D & Pose2Sim** — Pagnon, D., Domalain, M., & Réveret, L.:
   * **Sports2D** (**JOSS 2024**, DOI: `10.21105/joss.06849`): Single-camera 2D pose (`RTMPose`) → planar segment/joint angles + OpenSim-compatible `.trc`/`.mot` export.
   * **Pose2Sim** (**Sensors 2021/2022** & **JOSS 2022**): Multi-view `RTMPose → OpenSim` pipeline achieving **`2°–6°` joint-angle RMSE** and **`CMC > 0.85–0.95`** across walking, running, and sports movements.
6. **AddBiomechanics** — Werling, K., Bianco, N. A., Raitor, M., Stingel, J., Hicks, J. L., Collins, S. H., Delp, S. L., & Liu, C. K. (**PLOS ONE 2023**, DOI: `10.1371/journal.pone.0295152`; **ECCV 2024 Dataset**, `arXiv:2406.18537`): Differentiable physics engine (`Nimble`) automating scaling, marker registration, IK, and ID across **70+ hours / 24M+ frames** of human motion (~`1.38–1.5 cm` marker RMSE), providing large-scale physically consistent priors for modern monocular dynamics models.
7. **MuJoCo, MyoSuite 3 & `mujoco-js` (WASM):**
   * **MyoSuite 3** (2025–2026): High-throughput MuJoCo musculoskeletal models (`MyoLeg`, `MyoFullBody` with 416 muscles / 123 DOFs) with GPU-accelerated backends (`mjlab` / `MJX`) and standardized fatigue/noise wrappers.
   * **`mujoco-js` (WebAssembly):** Compiles the full C/C++ MuJoCo rigid-body & contact solver into browser-native WASM, enabling interactive forward/inverse biomechanical simulation (e.g., simulating `URL` vs `LFL` landing impacts, `TFC` vs `VB` failure envelopes, and `Button 2013` ankle-shoe stiffness models) directly on the client at 60 Hz with zero server GPU latency.

---

## 6. 2024–2026 Single-Camera ACL Valgus Consensus

Across 2024–2026 markerless clinical validation studies (including `OpenLESS`, `OpenCap Monocular`, and single-camera `FPPA` evaluations), a strong methodological consensus has emerged:

1. **Why Raw Static 2D Angles Fail (`MPJPE` vs. Joint Angle Paradox):** Absolute 2D Frontal Plane Projection Angle (`FPPA`) or single-frame camera-relative valgus suffers `15°–19°` systematic offsets due to camera azimuth error, pelvic yaw, hip internal rotation, and depth foreshortening—matching [`Carlson2016_ReviewACLvideos.pdf`](file:///c:/Users/emeyer/Documents/Work/Teaching/Orthopedics/S2027/ACLMechanisms/01_references/01_Knee_ACL_Injury_Mechanisms_and_Kinematics/Carlson2016_ReviewACLvideos.pdf) (`19°` flexion / `5.1°` valgus error at `33 ms`) and [`Utturkar2012valgus%20collapse.pdf`](file:///c:/Users/emeyer/Documents/Work/Teaching/Orthopedics/S2027/ACLMechanisms/01_references/01_Knee_ACL_Injury_Mechanisms_and_Kinematics/Utturkar2012valgus%20collapse.pdf) (`CPA +5.3°` artifact despite `-1.0°` true varus).
2. **Excursion From Initial Contact (`ΔValgus_IC` / `ΔFPPA`) Outperforms Raw Static Angles:** Anchoring frontal-plane knee excursion to the exact **Initial Contact frame (`t_IC = 0 ms`)**—computing $\Delta\text{Valgus}(t) = \text{Valgus}(t) - \text{Valgus}(t_{\text{IC}})$ and normalizing medial knee displacement ($X_2 - X_1$) by limb length—cancels out constant camera-azimuth bias and static anatomical alignment offsets (such as baseline varus/valgus posture).
3. **Timing Separates Causal Mechanism (`P2`) from Post-Rupture Collapse (`P3`):** A sudden surge in $\Delta\text{Valgus}_{\text{IC}}$ *after* `50–100 ms` (`P3`) following an upright/heel-strike `URL` impact (`P1`) confirms **Meyer Mechanism `K1` (`TFC` rupture followed by secondary valgus/ER collapse)** rather than primary isolated valgus (`K3`). Conversely, synchronous shallow flexion + rapid `0–50 ms` $\Delta\text{Valgus}_{\text{IC}}$ + `ITR` indicates multiplanar `K3` (`3.7 kN` reduced `TFC` threshold) or `K2` (`ITR → Valgus` unidirectional coupling, [`Kiapour2014ASBaward.pdf`](file:///c:/Users/emeyer/Documents/Work/Teaching/Orthopedics/S2027/ACLMechanisms/01_references/01_Knee_ACL_Injury_Mechanisms_and_Kinematics/Kiapour2014ASBaward.pdf)).

---

## 7. Browser-Native Implementation vs. Server/GPU Research Pipeline Mapping

To deliver an interactive, zero-install teaching and clinical triage web application (`MonoPoseInjuryBiomechanics`) grounded in Dr. Eric Meyer's [`MASTER_SPECS.md`](file:///c:/Users/emeyer/Documents/Work/Teaching/Orthopedics/S2027/ACLMechanisms/MASTER_SPECS.md), each stage of the state-of-the-art Server/GPU research stack maps directly to a deterministic Browser-Native WASM/WebGL equivalent:

| Pipeline Stage | Server / GPU Research Pipeline (2024–2026 SOTA) | Browser-Native Web App (`MonoPoseInjuryBiomechanics`) | `MASTER_SPECS.md` Biomechanical Thresholds & Rules Enforced |
|---|---|---|---|
| **1. Landmark & Mesh Extraction** | `WHAM` / `GVHMR` / `CameraHMR` / `SAM 3D Body (MHR)` / `BioPose (NeurIK)` | **`MediaPipe Pose Landmarker (33-pt Heavy, WebGL/WASM)`** extracting Nose/Shoulder, Hip, Knee, Ankle, **Heel**, and **Foot_Index** (`x, y, z_rel, visibility`). | `COCO-17` rejected (`MASTER_SPECS` §2.3): **Heel + Foot_Index** required to detect **Heel-vs-Forefoot (`URL` vs `LFL`)** and tibia-to-shoe orientation ($TI_{\text{dorsi}}, TI_{\text{rot}}, TI_{\text{ever}}$). |
| **2. Camera & View Normalization** | `SLAM` camera velocity (`WHAM`), Gravity-View (`GVHMR`), `HumanFoV` (`CameraHMR`), Handheld camera opt. (`PBL`). | **View-plane auto-classifier + Gravity `+Y_G` / Facing `+X_G` frame transform** + limb-length normalization ($L_{\text{femur}}, L_{\text{tibia}}$) + user view override (`Sagittal` / `Frontal` / `Oblique`). | Enforces Unified Coordinate Standard (§2.1): Knee `+` Flex / `+` Valgus / `+` ITR; Ankle `+` DF / `+` Inv / `+` Int Foot Rot; flags `2D` out-of-plane perspective caveats (`Carlson 2016`, `Utturkar 2012`). |
| **3. Temporal Denoising & Differentiation** | Zero-phase 4th-order `Butterworth` (`filtfilt`, `6–12 Hz`) + `SMPL-Dynamics` differentiable pose refinement (`arXiv:2605.24776`). | **Adaptive `1€ Filter` (Casiez 2012)** for live frame-by-frame scrubbing + **Zero-phase `Butterworth` pass** on full extracted clip buffer prior to $\dot{q}, \ddot{q}$ differentiation. | Prevents **`~1,000×` inverse-dynamics noise amplification** (`arXiv:2605.24776`) while preserving rapid `P2 (0–50 ms)` impact deceleration transients (`36 ms` `URL` peak vGRF vs `66 ms` `LFL`). |
| **4. Event Detection & Excursion Metrics** | `OpenLESS` (`r ≈ 0.84` vs Vicon) automated IC/peak extraction + `OpenSim` IK constraints (`OpenCap Monocular`, `4.8°` MAE). | **Automated `IC (t = 0 ms)` detector** (vertical ankle/heel velocity arrest & foot-ground contact) + **`ΔValgus_IC` (`ΔFPPA`)**, **Heel-First flag** ($y_{\text{heel}} \le y_{\text{toe}}$), **Thoracic inclination** ($\theta_{\text{thorax}}$), and **$\text{COM}_{\text{BOS}} / L_{\text{femur}}$**. | Classifies **`URL` vs `LFL`** (`+14.1°` vs `-1.0°` trunk lean; `5.3 BW @ 36 ms` vs `3.9 BW @ 66 ms`; `+56%` KEM at `-26.7°` vs `-37.5°`); flags $\text{COM}_{\text{BOS}}/L_{\text{femur}} \approx 1.5$ (injured) vs `0.7` (control); separates `P2 (0–50 ms)` causal tear from `P3 (>50 ms)` collapse. |
| **5. Surrogate Kinetics & Physics Simulation** | `PhysPT` (Euler-Lagrange), `GRF-MV`, `MonoMSK` (ODE layer), `MusclePose/SPUD` (`SKEL`), `MyoSuite 3` (`GPU`). | **Client-side Rigid-Body / Spring-Mass Impact Estimator + `mujoco-js` WASM twin** + **Myer 2010 `KAM` nomogram** + **Button, Wei, Meyer & Haut (2013) Ankle Transfer Equations**. | Evaluates **Meyer Lab failure thresholds**: Knee `TFC` **`6.0 ± 1.9 kN`** isolated vs **`3.7 ± 1.3 kN`** with valgus (`38%` drop, `p=0.03`); Knee `ITT` **`41 N·m`** (`37±17 N·m` fail); Knee `HE` **`108 N·m @ -34°`**; `Myer KAM` **`> 21.74 N·m`** (2D clinic) / **`> 25.25 N·m`** (lab); Ankle **`71 N·m`** (`50%` threshold) via $AJ_{\text{dorsi}}, AJ_{\text{rot}}, AJ_{\text{ever}}$ vs. shoe stiffness (`21–50 N·m/deg`) & FieldTurf (`118.3 N·m`) vs Grass (`83.1 N·m`). |
| **6. Mechanism Classification (`K1–K5`, `A1–A3`)** | Multi-view `OpenCap` + `AddBiomechanics` inverse dynamics. | **Transparent Rule + Physics Scoring Engine** computing posterior likelihoods across `K1` (`TFC/URL`), `K2` (`ITT`), `K3` (`VB+TFC+ITR`), `K4` (`HE`), `K5` (Direct Contact), and `A1–A3` (High Ankle / Deltoid / Supination). | Surfaces exact `MASTER_SPECS.md` §5.1 signatures, PTOA `>25–30 MPa` cartilage/subchondral bone risk footprint (§3.6B), and container timing caveats (`33.3 ms`/frame = 1–2 frames in `P2`). |

---

## 8. Primary References Index

1. **Gilon, S., Miller, E. Y., & Uhlrich, S. D.** (2026). *OpenCap Monocular: 3D Human Kinematics and Musculoskeletal Dynamics from a Single Smartphone Video*. `arXiv:2603.24733`.
2. **Uhlrich, S. D., Falisse, A., Kidziński, Ł., Muccini, J., Ko, M., Chaudhari, A. S., Hicks, J. L., & Delp, S. L.** (2023). *OpenCap: Human movement dynamics from smartphone videos*. PLOS Computational Biology, 19(10), e1011462. DOI: `10.1371/journal.pcbi.1011462`.
3. **Turner, J. A., Reiche, E. T., Hartshorne, M. T., Lee, C. C., Blodgett, J. M., & Padua, D. A.** (2024). *Open Source, Open Science: Development of OpenLESS as the Automated Landing Error Scoring System*. medRxiv. DOI: `10.1101/2024.11.28.24318160`.
4. **Shin, S., Kim, J., Halilaj, E., & Black, M. J.** (2024). *WHAM: Reconstructing World-grounded Humans with Accurate 3D Motion*. CVPR 2024. `arXiv:2312.07531`.
5. **Shen, Z., et al.** (2024). *GVHMR: World-Grounded Human Motion Recovery via Gravity-View Coordinates*. SIGGRAPH Asia 2024. `arXiv:2409.06662`.
6. **Patel, P., & Black, M. J.** (2025). *CameraHMR: Aligning People with Perspective*. 3DV 2025. `arXiv:2411.08128`.
7. **Yang, X., et al.** (2025/2026). *SAM 3D Body: Robust Full-Body Human Mesh Recovery* (`arXiv:2602.15989`, `facebookresearch/sam-3d-body`) & *MHR: Momentum Human Rig* (`arXiv:2511.15586`).
8. **Koleini, F., et al.** (2025). *BioPose: Biomechanically-accurate 3D Pose Estimation from Monocular Videos*. WACV 2025. `arXiv:2501.07800`.
9. **Peiffer, J. D., Shah, K., Djuraskovic, I., Anarwala, S., Abdou, K., Patel, R., Jayabalan, P., Pennicooke, B., & Cotton, R. J.** (2024–2026). *Portable Biomechanics Laboratory: Clinically Accessible Movement Analysis from a Handheld Smartphone*. npj Digital Medicine / arXiv.
10. **Kim, D., Kim, C., Jeong, E., Kwon, Y., & Hwang, S. J.** (2026). *How Noisy Poses Break Inverse Dynamics: Analysis and Mitigation for Video-Based Joint Torque Estimation*. `arXiv:2605.24776`.
11. **Casiez, G., Roussel, N., & Vogel, D.** (2012). *1€ Filter: A Simple Speed-based Low-pass Filter for Noisy Input in Interactive Systems*. ACM CHI 2012, pp. 2527–2530. DOI: `10.1145/2207676.2208639`.
12. **Zhang, Y., et al.** (2024). *PhysPT: Physics-aware Pretrained Transformer for Estimating Human Dynamics from Monocular Videos*. CVPR 2024. `arXiv:2404.04430`.
13. **Katsu, J., Dasgupta, E., & Chang, H. J.** (2024). *GRF-MV: Ground Reaction Force Estimation from Monocular Video*. BMVC 2024.
14. **Koleini, F., et al.** (2025). *MonoMSK: Monocular 3D Musculoskeletal Dynamics Estimation*. `arXiv:2511.19326`.
15. **Univ. of Waterloo Biomechanics / Vision Lab** (2025–2026). *MusclePose & SPUD: Physics-Based Human Pose Estimation with `SKEL` and Muscle Torque Generators*.
16. **Pagnon, D., Domalain, M., & Réveret, L.** (2021–2024). *Sports2D* (JOSS 2024, DOI: `10.21105/joss.06849`) & *Pose2Sim* (Sensors 2021/2022; JOSS 2022).
17. **Werling, K., Bianco, N. A., Raitor, M., Stingel, J., Hicks, J. L., Collins, S. H., Delp, S. L., & Liu, C. K.** (2023–2024). *AddBiomechanics* (PLOS ONE 2023, DOI: `10.1371/journal.pone.0295152`; ECCV 2024 Dataset, `arXiv:2406.18537`).
18. **Meyer, E. G., Haut, R. C., Villwock, M. R., Button, K. D., & Wei, F.** (2005–2013). *Unified Knee & Ankle Failure Thresholds, Button 2013 Transfer Equations, and `URL`/`LFL` Guidelines*, consolidated in [`MASTER_SPECS.md`](file:///c:/Users/emeyer/Documents/Work/Teaching/Orthopedics/S2027/ACLMechanisms/MASTER_SPECS.md).
