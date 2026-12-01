/**
 * viewer-3d.js
 *
 * Three.js (r160) interactive 3D biomechanical landing viewport.
 * Exports `Viewport3D`:
 *   - Studio lighting + soft shadow map + surface-themed floor (NFL FieldTurf/AstroPlay, Grass, Hardwood Court)
 *   - Articulated 3D human figure (pelvis, torso+head, bilateral thigh/shank/foot) in Y-up coordinates
 *   - Dynamic glowing knee & ankle joint stress spheres calibrated to Meyer Lab failure thresholds
 *   - Live 3D Ground Reaction Force (GRF) arrows, Base-of-Support (COM_BOS) floor vector, and fading CoM trail
 *   - Zero per-frame allocations inside `updateFrame(poseSample, metrics)`
 *   - Camera presets: 'follow', 'sagittal', 'frontal', 'axial'
 */

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const MAX_TRAIL_POINTS = 180;

// Meyer Lab 50% / mean failure thresholds for dynamic stress coloring
const THRESHOLDS = Object.freeze({
  tfcKN: 6.0,       // Isolated TFC failure (drops toward 3.7 kN with combined valgus)
  tfcCombinedKN: 3.7,
  kamNm: 107.0,     // Meyer Ch. 6 VB failure (clinical risk > 25.25 N·m)
  atsN: 1800.0,     // ACL anterior shear rupture range
  itrNm: 41.0,      // Meyer Ch. 4 50% ITR ACL injury threshold (37 ± 17 N·m)
  ankleErNm: 71.0,  // Meyer SBC 2009 50% Ankle ER failure threshold
  ankleDfNm: 150.0  // High sagittal dorsiflexion load
});

const COLOR_GREEN = new THREE.Color('#10b981');
const COLOR_AMBER = new THREE.Color('#f59e0b');
const COLOR_RED = new THREE.Color('#ef4444');
const COLOR_TRAIL_HEAD = new THREE.Color('#38bdf8');
const COLOR_TRAIL_TAIL = new THREE.Color('#0f172a');

// ============================================================================
// PROCEDURAL FLOOR TEXTURE GENERATOR (TURF / GRASS / HARDWOOD COURT)
// ============================================================================

function createSurfaceTexture(surfaceId) {
  const id = String(surfaceId || 'fieldturf').toLowerCase();
  const canvas = document.createElement('canvas');
  canvas.width = 1024;
  canvas.height = 1024;
  const ctx = canvas.getContext('2d');

  if (id.includes('wood') || id.includes('court')) {
    // Maple hardwood court planks + basketball key/line markings
    ctx.fillStyle = '#c4935a';
    ctx.fillRect(0, 0, 1024, 1024);

    const plankH = 24;
    for (let y = 0; y < 1024; y += plankH) {
      const shade = ((y / plankH) % 3) * 7 - 7;
      ctx.fillStyle = `rgb(${194 + shade}, ${145 + shade}, ${88 + shade})`;
      ctx.fillRect(0, y, 1024, plankH - 1);
      ctx.fillStyle = 'rgba(92, 54, 20, 0.25)';
      ctx.fillRect(0, y + plankH - 1, 1024, 1);

      for (let x = ((y * 7) % 180); x < 1024; x += 220) {
        ctx.fillRect(x, y, 2, plankH);
      }
    }

    // Court markings
    ctx.strokeStyle = 'rgba(248, 250, 252, 0.85)';
    ctx.lineWidth = 8;
    ctx.strokeRect(110, 110, 804, 804);
    ctx.beginPath();
    ctx.arc(512, 512, 165, 0, Math.PI * 2);
    ctx.stroke();

    ctx.strokeStyle = 'rgba(30, 58, 138, 0.72)';
    ctx.lineWidth = 6;
    ctx.beginPath();
    ctx.moveTo(512, 40);
    ctx.lineTo(512, 984);
    ctx.stroke();
  } else if (id.includes('gym') || id.includes('mat') || id.includes('pad') || id.includes('foam')) {
    // Royal blue FIG gymnastics landing mat + white border & foam seam grid
    ctx.fillStyle = '#1e40af';
    ctx.fillRect(0, 0, 1024, 1024);

    for (let x = 0; x < 1024; x += 256) {
      ctx.fillStyle = (x / 256) % 2 === 0 ? '#1d4ed8' : '#2563eb';
      ctx.fillRect(x, 0, 256, 1024);
      ctx.fillStyle = 'rgba(15, 23, 42, 0.28)';
      ctx.fillRect(x, 0, 3, 1024);
    }
    ctx.strokeStyle = 'rgba(248, 250, 252, 0.88)';
    ctx.lineWidth = 10;
    ctx.strokeRect(96, 96, 832, 832);
    ctx.strokeStyle = 'rgba(248, 250, 252, 0.25)';
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(512, 96);
    ctx.lineTo(512, 928);
    ctx.stroke();
  } else {
    // Athletic field turf / natural grass palette
    let baseA = '#1c5e31';
    let baseB = '#216938';
    let grainAlpha = 0.09;
    if (id.includes('astro')) {
      baseA = '#1f6b3a';
      baseB = '#257842';
      grainAlpha = 0.08;
    } else if (id.includes('sand')) {
      baseA = '#2f6d2c';
      baseB = '#357832';
      grainAlpha = 0.12;
    } else if (id.includes('native') || id.includes('grass')) {
      baseA = '#356627';
      baseB = '#3d722d';
      grainAlpha = 0.14;
    } else if (id.includes('nylon')) {
      baseA = '#236636';
      baseB = '#28703c';
      grainAlpha = 0.10;
    }

    // Alternating mowed turf stripes
    const stripeW = 256;
    for (let x = 0; x < 1024; x += stripeW) {
      ctx.fillStyle = (x / stripeW) % 2 === 0 ? baseA : baseB;
      ctx.fillRect(x, 0, stripeW, 1024);
    }

    // Subtle infill / grass blade speckle
    for (let i = 0; i < 9000; i++) {
      const rx = (i * 1973) % 1024;
      const ry = (i * 4999) % 1024;
      ctx.fillStyle = i % 2 === 0
        ? `rgba(12, 32, 16, ${grainAlpha})`
        : `rgba(140, 220, 140, ${grainAlpha * 0.65})`;
      ctx.fillRect(rx, ry, 2, 3);
    }

    // Crisp white NFL yard lines & hash marks
    ctx.fillStyle = 'rgba(248, 250, 252, 0.82)';
    ctx.fillRect(0, 252, 1024, 10);
    ctx.fillRect(0, 762, 1024, 10);

    // Hash marks every 128 px
    for (let y = 64; y < 1024; y += 128) {
      ctx.fillRect(360, y - 3, 28, 6);
      ctx.fillRect(636, y - 3, 28, 6);
    }

    // Center field yard marker
    ctx.fillStyle = 'rgba(248, 250, 252, 0.45)';
    ctx.font = 'bold 54px Inter, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText('20', 180, 512);
    ctx.fillText('20', 844, 512);
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(3, 3);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  return tex;
}

// ============================================================================
// VIEWPORT 3D CLASS
// ============================================================================

export class Viewport3D {
  constructor(containerEl) {
    if (!containerEl) {
      throw new Error('Viewport3D requires a valid container DOM element.');
    }
    this.container = containerEl;
    this._disposed = false;
    this._cameraPreset = 'follow';
    this._surfaceId = 'fieldturf';
    this._lastTrailedTimeMs = -Infinity;
    this._trailCount = 0;
    this._injuredSide = 'left';
    this._overlayFlags = { grf: true, trail: true, stress: true, bos: true };

    // Pre-allocated math temporaries (zero per-frame allocations)
    this._tmpVecA = new THREE.Vector3();
    this._tmpVecB = new THREE.Vector3();
    this._tmpDir = new THREE.Vector3();
    this._tmpComProj = new THREE.Vector3();
    this._tmpCop = new THREE.Vector3();
    this._tmpDelta = new THREE.Vector3();
    this._tmpColor = new THREE.Color();
    this._prevCom = new THREE.Vector3(0, 0.95, 0);
    this._hasPrevCom = false;

    this._initScene();
    this._buildFloor();
    this._buildHumanFigure();
    this._buildOverlays();

    this._resizeObserver = new ResizeObserver(() => this.resize());
    this._resizeObserver.observe(this.container);
    this.setSurfaceTheme('fieldturf');
    this.setCameraPreset('follow');

    this._rafId = null;
    this._startLoop();
  }

  _initScene() {
    const w = Math.max(280, this.container.clientWidth || 640);
    const h = Math.max(220, this.container.clientHeight || 420);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x0b1220);
    this.scene.fog = new THREE.FogExp2(0x0b1220, 0.042);

    this.camera = new THREE.PerspectiveCamera(42, w / h, 0.05, 80);
    this.camera.up.set(0, 1, 0);
    this.camera.position.set(1.8, 1.45, 2.3);

    this.renderer = new THREE.WebGLRenderer({
      antialias: true,
      preserveDrawingBuffer: true,
      powerPreference: 'high-performance'
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setSize(w, h);
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.08;

    this.container.insertBefore(this.renderer.domElement, this.container.firstChild);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.maxPolarAngle = Math.PI * 0.492;
    this.controls.minDistance = 0.7;
    this.controls.maxDistance = 18;
    this.controls.target.set(0, 0.85, 0);
    this.controls.update();

    // Studio 3-point + hemisphere lighting
    const ambient = new THREE.AmbientLight(0xdbeafe, 0.55);
    this.scene.add(ambient);

    const hemi = new THREE.HemisphereLight(0xe0f2fe, 0x1e293b, 0.65);
    hemi.position.set(0, 12, 0);
    this.scene.add(hemi);

    const keyLight = new THREE.DirectionalLight(0xffffff, 1.55);
    keyLight.position.set(4.5, 8.0, 5.5);
    keyLight.castShadow = true;
    keyLight.shadow.mapSize.width = 2048;
    keyLight.shadow.mapSize.height = 2048;
    keyLight.shadow.camera.near = 0.5;
    keyLight.shadow.camera.far = 25;
    const d = 4.2;
    keyLight.shadow.camera.left = -d;
    keyLight.shadow.camera.right = d;
    keyLight.shadow.camera.top = d;
    keyLight.shadow.camera.bottom = -d;
    keyLight.shadow.bias = -0.0006;
    this.scene.add(keyLight);

    const rimLight = new THREE.DirectionalLight(0x93c5fd, 0.55);
    rimLight.position.set(-4.0, 4.5, -4.5);
    this.scene.add(rimLight);
  }

  _buildFloor() {
    const floorGeo = new THREE.PlaneGeometry(18, 18);
    floorGeo.rotateX(-Math.PI / 2);

    this._floorMat = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      roughness: 0.85,
      metalness: 0.04
    });

    this._floorMesh = new THREE.Mesh(floorGeo, this._floorMat);
    this._floorMesh.position.y = 0;
    this._floorMesh.receiveShadow = true;
    this.scene.add(this._floorMesh);

    this._gridHelper = new THREE.GridHelper(18, 36, 0x94a3b8, 0x334155);
    this._gridHelper.position.y = 0.002;
    this._gridHelper.material.transparent = true;
    this._gridHelper.material.opacity = 0.18;
    this.scene.add(this._gridHelper);
  }

  _buildHumanFigure() {
    this.figureGroup = new THREE.Group();
    this.scene.add(this.figureGroup);

    const matPelvis = new THREE.MeshStandardMaterial({ color: 0x334155, roughness: 0.55, metalness: 0.15 });
    const matTorso = new THREE.MeshStandardMaterial({ color: 0x475569, roughness: 0.52, metalness: 0.12 });
    const matHead = new THREE.MeshStandardMaterial({ color: 0xcbd5e1, roughness: 0.45, metalness: 0.08 });
    const matLimbL = new THREE.MeshStandardMaterial({ color: 0x3b82f6, roughness: 0.45, metalness: 0.15 });
    const matLimbR = new THREE.MeshStandardMaterial({ color: 0x2563eb, roughness: 0.45, metalness: 0.15 });
    const matShoe = new THREE.MeshStandardMaterial({ color: 0x1e293b, roughness: 0.65, metalness: 0.12 });
    const matStripe = new THREE.MeshStandardMaterial({ color: 0xe2e8f0, roughness: 0.5, metalness: 0.1 });

    // Unit dimensions matched to 1.82 m reference (dynamically rescaled per pose)
    this._baseThighLen = 0.446;
    this._baseShankLen = 0.448;

    // 1. Pelvis
    const pelvisGroup = new THREE.Group();
    const pelvisCore = new THREE.Mesh(new THREE.CapsuleGeometry(0.085, 0.19, 10, 18), matPelvis);
    pelvisCore.rotation.x = Math.PI / 2; // Along local Z (left-right)
    pelvisCore.position.set(0, -0.02, 0);
    pelvisCore.castShadow = true;
    pelvisGroup.add(pelvisCore);
    this.figureGroup.add(pelvisGroup);

    // 2. Torso + Shoulders + Neck + Head
    const torsoGroup = new THREE.Group();
    const abdomen = new THREE.Mesh(new THREE.CylinderGeometry(0.125, 0.095, 0.28, 18), matTorso);
    abdomen.position.set(0, 0.15, 0);
    abdomen.castShadow = true;
    torsoGroup.add(abdomen);

    const chest = new THREE.Mesh(new THREE.CylinderGeometry(0.145, 0.125, 0.25, 18), matTorso);
    chest.position.set(0, 0.40, 0);
    chest.castShadow = true;
    torsoGroup.add(chest);

    const shoulderBar = new THREE.Mesh(new THREE.CapsuleGeometry(0.052, 0.32, 8, 14), matTorso);
    shoulderBar.rotation.x = Math.PI / 2;
    shoulderBar.position.set(0, 0.50, 0);
    shoulderBar.castShadow = true;
    torsoGroup.add(shoulderBar);

    const neck = new THREE.Mesh(new THREE.CylinderGeometry(0.042, 0.048, 0.09, 12), matHead);
    neck.position.set(0, 0.56, 0);
    torsoGroup.add(neck);

    const head = new THREE.Mesh(new THREE.SphereGeometry(0.098, 20, 16), matHead);
    head.scale.set(1.02, 1.12, 0.92);
    head.position.set(0.01, 0.69, 0);
    head.castShadow = true;
    torsoGroup.add(head);

    this.figureGroup.add(torsoGroup);

    // Helper for bilateral thighs, shanks, feet, and joint stress spheres
    this._stressSpheres = {};
    this._limbScalers = {};

    const createLimb = (side) => {
      const matLimb = side === 'l' ? matLimbL : matLimbR;

      // Thigh (extends downward along -Y from hip origin)
      const thighGroup = new THREE.Group();
      const thighScaler = new THREE.Group();
      const thighMesh = new THREE.Mesh(
        new THREE.CylinderGeometry(0.068, 0.050, this._baseThighLen, 16),
        matLimb
      );
      thighMesh.position.set(0, -this._baseThighLen * 0.5, 0);
      thighMesh.castShadow = true;
      thighScaler.add(thighMesh);

      const hipCap = new THREE.Mesh(new THREE.SphereGeometry(0.068, 14, 12), matLimb);
      hipCap.castShadow = true;
      thighScaler.add(hipCap);

      thighGroup.add(thighScaler);
      this.figureGroup.add(thighGroup);
      this._limbScalers[`thigh_${side}`] = thighScaler;

      // Shank (origin at knee center, extends downward along -Y)
      const shankGroup = new THREE.Group();
      const shankScaler = new THREE.Group();
      const shankMesh = new THREE.Mesh(
        new THREE.CylinderGeometry(0.048, 0.034, this._baseShankLen, 16),
        matLimb
      );
      shankMesh.position.set(0, -this._baseShankLen * 0.5, 0);
      shankMesh.castShadow = true;
      shankScaler.add(shankMesh);
      shankGroup.add(shankScaler);
      this._limbScalers[`shank_${side}`] = shankScaler;

      // Glowing Knee Stress Sphere at origin (0,0,0)
      const kneeMat = new THREE.MeshStandardMaterial({
        color: COLOR_GREEN.clone(),
        emissive: COLOR_GREEN.clone(),
        emissiveIntensity: 0.35,
        roughness: 0.25,
        metalness: 0.15
      });
      const kneeSphere = new THREE.Mesh(new THREE.SphereGeometry(0.062, 20, 16), kneeMat);
      kneeSphere.castShadow = false;
      shankGroup.add(kneeSphere);
      this._stressSpheres[`knee_${side}`] = kneeSphere;

      this.figureGroup.add(shankGroup);

      // Foot / Athletic Cleat (origin at ankle center, extends +X forward and -Y down to sole)
      const footGroup = new THREE.Group();
      const shoeBody = new THREE.Mesh(new THREE.BoxGeometry(0.24, 0.056, 0.088), matShoe);
      shoeBody.position.set(0.055, -0.042, 0);
      shoeBody.castShadow = true;
      footGroup.add(shoeBody);

      const toeCap = new THREE.Mesh(new THREE.CapsuleGeometry(0.026, 0.048, 8, 12), matShoe);
      toeCap.rotation.x = Math.PI / 2;
      toeCap.position.set(0.165, -0.044, 0);
      toeCap.castShadow = true;
      footGroup.add(toeCap);

      const soleStripe = new THREE.Mesh(new THREE.BoxGeometry(0.245, 0.014, 0.092), matStripe);
      soleStripe.position.set(0.056, -0.063, 0);
      footGroup.add(soleStripe);

      // Glowing Ankle Stress Sphere at origin (0,0,0)
      const ankleMat = new THREE.MeshStandardMaterial({
        color: COLOR_GREEN.clone(),
        emissive: COLOR_GREEN.clone(),
        emissiveIntensity: 0.30,
        roughness: 0.25,
        metalness: 0.15
      });
      const ankleSphere = new THREE.Mesh(new THREE.SphereGeometry(0.046, 18, 14), ankleMat);
      footGroup.add(ankleSphere);
      this._stressSpheres[`ankle_${side}`] = ankleSphere;

      this.figureGroup.add(footGroup);

      return { thighGroup, shankGroup, footGroup };
    };

    const left = createLimb('l');
    const right = createLimb('r');

    this._bodyNodes = {
      pelvis: pelvisGroup,
      torso: torsoGroup,
      thigh_l: left.thighGroup,
      shank_l: left.shankGroup,
      foot_l: left.footGroup,
      thigh_r: right.thighGroup,
      shank_r: right.shankGroup,
      foot_r: right.footGroup
    };
  }

  _buildOverlays() {
    // 1. Live 3D GRF Arrows (left & right feet)
    this._grfArrowL = new THREE.ArrowHelper(
      new THREE.Vector3(0, 1, 0),
      new THREE.Vector3(0, 0.01, 0),
      0.5,
      0xf59e0b,
      0.16,
      0.08
    );
    this._grfArrowL.visible = false;
    this.scene.add(this._grfArrowL);

    this._grfArrowR = new THREE.ArrowHelper(
      new THREE.Vector3(0, 1, 0),
      new THREE.Vector3(0, 0.01, 0),
      0.5,
      0xf59e0b,
      0.16,
      0.08
    );
    this._grfArrowR.visible = false;
    this.scene.add(this._grfArrowR);

    // 2. Base-of-Support (COM_BOS) floor vector (pre-allocated 2-vertex line + floor discs + cone tip)
    this._bosGroup = new THREE.Group();
    this._bosPositions = new Float32Array(6);
    this._bosGeo = new THREE.BufferGeometry();
    this._bosPosAttr = new THREE.BufferAttribute(this._bosPositions, 3);
    this._bosGeo.setAttribute('position', this._bosPosAttr);
    this._bosMat = new THREE.LineBasicMaterial({ color: 0x38bdf8, transparent: true, opacity: 0.92 });
    this._bosLine = new THREE.Line(this._bosGeo, this._bosMat);
    this._bosLine.frustumCulled = false;
    this._bosGroup.add(this._bosLine);

    const ringGeo = new THREE.RingGeometry(0.035, 0.06, 24);
    ringGeo.rotateX(-Math.PI / 2);
    this._comFloorRing = new THREE.Mesh(
      ringGeo,
      new THREE.MeshBasicMaterial({ color: 0x38bdf8, side: THREE.DoubleSide, transparent: true, opacity: 0.85 })
    );
    this._comFloorRing.position.y = 0.012;
    this._bosGroup.add(this._comFloorRing);

    const copGeo = new THREE.RingGeometry(0.03, 0.055, 24);
    copGeo.rotateX(-Math.PI / 2);
    this._copFloorRing = new THREE.Mesh(
      copGeo,
      new THREE.MeshBasicMaterial({ color: 0xf43f5e, side: THREE.DoubleSide, transparent: true, opacity: 0.88 })
    );
    this._copFloorRing.position.y = 0.012;
    this._bosGroup.add(this._copFloorRing);

    const coneGeo = new THREE.ConeGeometry(0.036, 0.095, 12);
    coneGeo.rotateX(Math.PI / 2);
    this._bosHead = new THREE.Mesh(
      coneGeo,
      new THREE.MeshBasicMaterial({ color: 0x38bdf8 })
    );
    this._bosGroup.add(this._bosHead);
    this.scene.add(this._bosGroup);

    // 3. Fading CoM trajectory trail (pre-allocated buffer, zero per-frame allocations)
    this._trailPositions = new Float32Array(MAX_TRAIL_POINTS * 3);
    this._trailColors = new Float32Array(MAX_TRAIL_POINTS * 3);
    this._trailGeo = new THREE.BufferGeometry();
    this._trailPosAttr = new THREE.BufferAttribute(this._trailPositions, 3);
    this._trailColAttr = new THREE.BufferAttribute(this._trailColors, 3);
    this._trailGeo.setAttribute('position', this._trailPosAttr);
    this._trailGeo.setAttribute('color', this._trailColAttr);
    this._trailGeo.setDrawRange(0, 0);

    this._trailMat = new THREE.LineBasicMaterial({
      vertexColors: true,
      transparent: true,
      opacity: 0.9
    });
    this._trailLine = new THREE.Line(this._trailGeo, this._trailMat);
    this._trailLine.frustumCulled = false;
    this.scene.add(this._trailLine);
  }

  _startLoop() {
    const tick = () => {
      if (this._disposed) return;
      this.controls.update();
      this.renderer.render(this.scene, this.camera);
      this._rafId = requestAnimationFrame(tick);
    };
    this._rafId = requestAnimationFrame(tick);
  }

  resize() {
    if (this._disposed || !this.container) return;
    const w = Math.max(240, this.container.clientWidth || 640);
    const h = Math.max(200, this.container.clientHeight || 420);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
  }

  setSurfaceTheme(surfaceId) {
    if (this._disposed) return;
    this._surfaceId = surfaceId || 'fieldturf';
    const nextTex = createSurfaceTexture(this._surfaceId);
    const prevTex = this._floorMat.map;
    this._floorMat.map = nextTex;
    this._floorMat.needsUpdate = true;
    if (prevTex && typeof prevTex.dispose === 'function') {
      prevTex.dispose();
    }
  }

  setOverlayVisibility({ grf, trail, stress, bos } = {}) {
    if (typeof grf === 'boolean') this._overlayFlags.grf = grf;
    if (typeof trail === 'boolean') {
      this._overlayFlags.trail = trail;
      this._trailLine.visible = trail;
    }
    if (typeof stress === 'boolean') this._overlayFlags.stress = stress;
    if (typeof bos === 'boolean') {
      this._overlayFlags.bos = bos;
      this._bosGroup.visible = bos;
    }
  }

  resetTrail() {
    this._trailCount = 0;
    this._lastTrailedTimeMs = -Infinity;
    this._trailGeo.setDrawRange(0, 0);
  }

  setCameraPreset(preset) {
    if (this._disposed) return;
    const mode = preset || 'follow';
    this._cameraPreset = mode;
    const cx = this._hasPrevCom ? this._prevCom.x : 0;
    const cz = this._hasPrevCom ? this._prevCom.z : 0;

    if (mode === 'sagittal') {
      this.controls.target.set(cx, 0.90, cz);
      this.camera.position.set(cx, 0.95, cz + 3.1);
    } else if (mode === 'frontal') {
      this.controls.target.set(cx, 0.90, cz);
      this.camera.position.set(cx + 3.1, 0.95, cz);
    } else if (mode === 'axial') {
      this.controls.target.set(cx, 0.05, cz);
      this.camera.position.set(cx + 0.06, 3.85, cz + 0.35);
    } else {
      // 'follow' athletic 3/4 view
      this.controls.target.set(cx, 0.85, cz);
      this.camera.position.set(cx + 1.85, 1.45, cz + 2.25);
    }
    this.controls.update();
  }

  _updateLimbScales(bodies) {
    const syncScale = (proxKey, distKey, scalerKey, baseLen) => {
      const prox = bodies[proxKey];
      const dist = bodies[distKey];
      const scaler = this._limbScalers[scalerKey];
      if (!prox || !dist || !scaler) return;
      const dx = dist.pos[0] - prox.pos[0];
      const dy = dist.pos[1] - prox.pos[1];
      const dz = dist.pos[2] - prox.pos[2];
      const len = Math.hypot(dx, dy, dz);
      if (len > 0.15) {
        const ratio = len / baseLen;
        if (Math.abs(scaler.scale.y - ratio) > 0.008) {
          scaler.scale.set(1, ratio, 1);
        }
      }
    };

    syncScale('thigh_l', 'shank_l', 'thigh_l', this._baseThighLen);
    syncScale('thigh_r', 'shank_r', 'thigh_r', this._baseThighLen);
    syncScale('shank_l', 'foot_l', 'shank_l', this._baseShankLen);
    syncScale('shank_r', 'foot_r', 'shank_r', this._baseShankLen);
  }

  _applyStressToSphere(sphere, ratio) {
    if (!sphere) return;
    if (!this._overlayFlags.stress) {
      sphere.material.color.setHex(0x64748b);
      sphere.material.emissive.setHex(0x000000);
      sphere.material.emissiveIntensity = 0;
      sphere.scale.setScalar(0.85);
      return;
    }

    const r = Math.max(0, Math.min(1.4, ratio));
    if (r < 0.5) {
      const t = r / 0.5;
      this._tmpColor.copy(COLOR_GREEN).lerp(COLOR_AMBER, t * 0.55);
      sphere.material.emissiveIntensity = 0.25 + 0.25 * t;
    } else if (r < 0.9) {
      const t = (r - 0.5) / 0.4;
      this._tmpColor.copy(COLOR_AMBER).lerp(COLOR_RED, t);
      sphere.material.emissiveIntensity = 0.50 + 0.45 * t;
    } else {
      this._tmpColor.copy(COLOR_RED);
      sphere.material.emissiveIntensity = 1.05;
    }

    sphere.material.color.copy(this._tmpColor);
    sphere.material.emissive.copy(this._tmpColor);
    sphere.scale.setScalar(1.0 + Math.min(0.45, r * 0.35));
  }

  _updateGRFArrow(arrow, footBody, grfVec) {
    if (!arrow || !footBody || !grfVec || !this._overlayFlags.grf) {
      if (arrow) arrow.visible = false;
      return;
    }

    const fx = grfVec[0] || 0;
    const fy = Math.max(0, grfVec[1] || 0);
    const fz = grfVec[2] || 0;
    const magN = Math.hypot(fx, fy, fz);

    if (magN < 45) {
      arrow.visible = false;
      return;
    }

    this._tmpDir.set(fx, Math.max(25, fy), fz).normalize();
    const lenM = Math.min(2.3, Math.max(0.25, 0.18 + (magN / 1000) * 0.36));

    arrow.position.set(footBody.pos[0], 0.015, footBody.pos[2]);
    arrow.setDirection(this._tmpDir);
    arrow.setLength(lenM, Math.min(0.22, lenM * 0.26), 0.085);

    if (magN > 3200) arrow.setColor(0xef4444);
    else if (magN > 1800) arrow.setColor(0xf59e0b);
    else arrow.setColor(0x38bdf8);

    arrow.visible = true;
  }

  _updateBosVector(com, footPos, copOverride) {
    if (!this._overlayFlags.bos || !com) {
      this._bosGroup.visible = false;
      return;
    }
    this._bosGroup.visible = true;

    const comX = com[0] || 0;
    const comZ = com[2] || 0;
    const copX = copOverride ? copOverride[0] : (footPos ? footPos[0] : comX);
    const copZ = copOverride ? copOverride[2] : (footPos ? footPos[2] : comZ);

    this._bosPositions[0] = comX;
    this._bosPositions[1] = 0.018;
    this._bosPositions[2] = comZ;
    this._bosPositions[3] = copX;
    this._bosPositions[4] = 0.018;
    this._bosPositions[5] = copZ;
    this._bosPosAttr.needsUpdate = true;

    this._comFloorRing.position.set(comX, 0.012, comZ);
    this._copFloorRing.position.set(copX, 0.012, copZ);

    const dx = copX - comX;
    const dz = copZ - comZ;
    const horizLen = Math.hypot(dx, dz);
    if (horizLen > 0.03) {
      this._bosHead.visible = true;
      this._bosHead.position.set(copX, 0.018, copZ);
      this._tmpVecA.set(copX + dx, 0.018, copZ + dz);
      this._bosHead.lookAt(this._tmpVecA);
    } else {
      this._bosHead.visible = false;
    }
  }

  _updateTrail(com, tRelIcMs) {
    if (!this._overlayFlags.trail || !com) {
      this._trailLine.visible = false;
      return;
    }
    this._trailLine.visible = true;

    // Reset trail cleanly on timeline rewind/restart
    if (Number.isFinite(tRelIcMs) && tRelIcMs < this._lastTrailedTimeMs - 10) {
      this._trailCount = 0;
    }
    this._lastTrailedTimeMs = Number.isFinite(tRelIcMs) ? tRelIcMs : this._lastTrailedTimeMs;

    const cx = com[0] || 0;
    const cy = Math.max(0.03, com[1] || 0);
    const cz = com[2] || 0;

    // Avoid duplicate points at identical coordinates
    let shouldPush = this._trailCount === 0;
    if (!shouldPush) {
      const prevIdx = (this._trailCount - 1) * 3;
      const dist = Math.hypot(
        cx - this._trailPositions[prevIdx],
        cy - this._trailPositions[prevIdx + 1],
        cz - this._trailPositions[prevIdx + 2]
      );
      shouldPush = dist > 0.004;
    }

    if (shouldPush) {
      if (this._trailCount >= MAX_TRAIL_POINTS) {
        this._trailPositions.copyWithin(0, 3);
        this._trailCount = MAX_TRAIL_POINTS - 1;
      }
      const base = this._trailCount * 3;
      this._trailPositions[base] = cx;
      this._trailPositions[base + 1] = cy;
      this._trailPositions[base + 2] = cz;
      this._trailCount += 1;

      // Update gradient colors in place
      const denom = Math.max(1, this._trailCount - 1);
      for (let i = 0; i < this._trailCount; i++) {
        const u = i / denom;
        this._tmpColor.copy(COLOR_TRAIL_TAIL).lerp(COLOR_TRAIL_HEAD, u * u);
        const cBase = i * 3;
        this._trailColors[cBase] = this._tmpColor.r;
        this._trailColors[cBase + 1] = this._tmpColor.g;
        this._trailColors[cBase + 2] = this._tmpColor.b;
      }

      this._trailPosAttr.needsUpdate = true;
      this._trailColAttr.needsUpdate = true;
      this._trailGeo.setDrawRange(0, this._trailCount);
    }
  }

  /**
   * Updates all articulated body poses, GRF arrows, COM-BOS vector, CoM trail,
   * and Meyer-threshold joint stress spheres with zero per-frame allocations.
   */
  updateFrame(poseSample, metrics = {}) {
    if (this._disposed || !poseSample || !poseSample.bodies) return;

    const bodies = poseSample.bodies;
    for (const [key, mesh] of Object.entries(this._bodyNodes)) {
      const b = bodies[key];
      if (!b) continue;
      mesh.position.set(b.pos[0], b.pos[1], b.pos[2]);
      mesh.quaternion.set(b.quat[0], b.quat[1], b.quat[2], b.quat[3]);
    }

    this._updateLimbScales(bodies);

    // GRF arrows at left and right feet
    this._updateGRFArrow(this._grfArrowL, bodies.foot_l, poseSample.grfVecL);
    this._updateGRFArrow(this._grfArrowR, bodies.foot_r, poseSample.grfVecR);

    // Determine injured side for stress & COM-BOS targeting
    const sideStr = String(metrics.injuredSide || this._injuredSide || 'left').toLowerCase();
    const injKey = sideStr.startsWith('r') ? 'r' : 'l';
    const oppKey = injKey === 'l' ? 'r' : 'l';
    this._injuredSide = injKey === 'l' ? 'left' : 'right';

    const injFoot = bodies[`foot_${injKey}`];
    this._updateBosVector(poseSample.com, injFoot ? injFoot.pos : null, poseSample.cop || metrics.copPos);
    this._updateTrail(poseSample.com, poseSample.tRelIcMs);

    // Compute normalized Meyer Lab joint stress ratios
    const tfc = Math.abs(Number(metrics.tfCompression_kN) || 0);
    const kam = Math.abs(Number(metrics.extKAM_Nm) || 0);
    const ats = Math.abs(Number(metrics.ats_N) || 0);
    const itr = Math.abs(Number(metrics.itr_Nm) || 0);
    const ankEr = Math.abs(Number(metrics.ankleErTorque_Nm) || 0);
    const ankDf = Math.abs(Number(metrics.ankleDfMoment_Nm) || 0);

    // Combined TFC+VB lowers ACL failure load from 6.0 kN -> 3.7 kN (Meyer Ch. 6)
    const effTfcThresh = kam > 25 ? THRESHOLDS.tfcCombinedKN : THRESHOLDS.tfcKN;
    const kneeRatioInj = Math.max(
      tfc / effTfcThresh,
      kam / THRESHOLDS.kamNm,
      ats / THRESHOLDS.atsN,
      itr / THRESHOLDS.itrNm
    );
    const ankleRatioInj = Math.max(
      ankEr / THRESHOLDS.ankleErNm,
      ankDf / THRESHOLDS.ankleDfNm
    );

    // Contralateral limb receives proportional baseline load when double-leg GRF is active
    const oppGrf = injKey === 'l' ? poseSample.grfVecR : poseSample.grfVecL;
    const injGrf = injKey === 'l' ? poseSample.grfVecL : poseSample.grfVecR;
    const oppMag = oppGrf ? Math.hypot(oppGrf[0], oppGrf[1], oppGrf[2]) : 0;
    const injMag = injGrf ? Math.hypot(injGrf[0], injGrf[1], injGrf[2]) : 0;
    const oppScale = injMag > 50 ? Math.min(0.85, oppMag / injMag) : 0.25;

    this._applyStressToSphere(this._stressSpheres[`knee_${injKey}`], kneeRatioInj);
    this._applyStressToSphere(this._stressSpheres[`ankle_${injKey}`], ankleRatioInj);
    this._applyStressToSphere(this._stressSpheres[`knee_${oppKey}`], kneeRatioInj * oppScale);
    this._applyStressToSphere(this._stressSpheres[`ankle_${oppKey}`], ankleRatioInj * oppScale);

    // Gentle follow-cam tracking preserving user orbit angle
    if (poseSample.com) {
      const cx = poseSample.com[0] || 0;
      const cy = Math.max(0.45, (poseSample.com[1] || 0.9) * 0.85);
      const cz = poseSample.com[2] || 0;
      if (this._cameraPreset === 'follow' && this._hasPrevCom) {
        this._tmpDelta.set(cx - this._prevCom.x, cy - this._prevCom.y, cz - this._prevCom.z);
        this.camera.position.add(this._tmpDelta);
        this.controls.target.add(this._tmpDelta);
      }
      this._prevCom.set(cx, cy, cz);
      this._hasPrevCom = true;
    }
  }

  captureSnapshotDataUrl() {
    if (this._disposed || !this.renderer || !this.scene || !this.camera) return null;
    this.controls?.update();
    this.renderer.render(this.scene, this.camera);
    return this.renderer.domElement.toDataURL('image/png');
  }

  dispose() {
    if (this._disposed) return;
    this._disposed = true;

    if (this._rafId != null) {
      cancelAnimationFrame(this._rafId);
      this._rafId = null;
    }
    if (this._resizeObserver) {
      this._resizeObserver.disconnect();
      this._resizeObserver = null;
    }
    if (this.controls) {
      this.controls.dispose();
    }

    const disposedGeos = new Set();
    const disposedMats = new Set();
    const disposedTexs = new Set();

    this.scene.traverse((obj) => {
      if (obj.geometry && !disposedGeos.has(obj.geometry)) {
        disposedGeos.add(obj.geometry);
        obj.geometry.dispose();
      }
      const mats = Array.isArray(obj.material) ? obj.material : obj.material ? [obj.material] : [];
      for (const m of mats) {
        if (m.map && !disposedTexs.has(m.map)) {
          disposedTexs.add(m.map);
          m.map.dispose();
        }
        if (!disposedMats.has(m)) {
          disposedMats.add(m);
          m.dispose();
        }
      }
    });

    if (this.renderer) {
      this.renderer.dispose();
      if (this.renderer.domElement && this.renderer.domElement.parentNode === this.container) {
        this.container.removeChild(this.renderer.domElement);
      }
    }
  }
}
