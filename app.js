/**
 * @fileoverview Main Application Controller (`app.js`)
 *
 * Coordinates:
 *   - Tab 1: 3 NFL Celebration Demo Cases, Video Upload + ROI Target Lock,
 *            MediaPipe PoseLandmarker extraction, Slow-Mo Gravity Calibration,
 *            and Anatomical Morphology Risk Controls
 *   - Tab 2: Synchronized 2D Pose Overlay Canvas + 3D MuJoCo Biomechanical Twin
 *            (`Viewport3D`) + Playback/Scrubber + Manual IC Override + Chart.js Plots
 *   - Tab 3: Causal P2/P3 Verdict, Ranked K1-K5 & A1-A3 Cards, Button (2013)
 *            Stiffness Sweep Chart, Interactive 6-Zone PTOA/FEA SVG Map,
 *            OpenLESS 7-Item Screen, 3-Case Benchmark Table, CSV/JSON/PDF Exports
 *   - Tab 4: 2024-2026 Literature Synthesis & KaTeX Equations
 */

import {
  LANDMARK_NAMES,
  initPoseLandmarker,
  extractVideoPoses,
  computeBiomechanicalKinematics,
} from './pose-pipeline.js';

import {
  SURFACES,
  SHOE_STIFFNESS_PRESETS,
  computeStiffnessSweep,
  evaluateInjuryMechanisms,
} from './injury-engine.js';

import {
  SURFACE_PHYSICS,
  runPhysicsSimulation,
  computeAnalyticalFallback,
} from './physics-mujoco.js';

import { Viewport3D } from './viewer-3d.js';

// ============================================================================
// APPLICATION STATE
// ============================================================================

const state = {
  demosData: null,
  activeDemoId: 'tulloch',
  activeTitle: 'Stephen Tulloch (#55) — Sack Celebration Jump Landing',
  activeSubtitle: '',
  sourceType: 'precomputed', // 'precomputed' | 'live-demo' | 'upload'
  sourceFilename: 'tulloch_celebration.mp4',
  videoUrl: null,
  uploadedObjectUrl: null,
  targetNormPt: null, // { x, y } or null
  rawFrames: [],
  kinematics: null,
  physics: null,
  diagnosis: null,
  icIndexOverride: null,
  currentFrameIdx: 0,
  isPlaying: false,
  playbackSpeed: 0.25,
  simTimeSec: 0,
  rafId: null,
  lastTickTs: 0,
  viewport3d: null,
  charts: {
    kinematics: null,
    kinetics: null,
    buttonSweep: null,
  },
  benchmarks: {},
  isExtracting: false,
  hasRenderedMath: false,
  overlayMode: 'window', // 'window' | 'valid' | 'off'
  showRoiBox: false,
  cachedFrameTimes: [],
  cachedPoseTimesMs: [],
};

// Skeleton bone connections in 13-keypoint LANDMARK_NAMES order
// 0:nose, 1:l_sh, 2:r_sh, 3:l_hip, 4:r_hip, 5:l_knee, 6:r_knee,
// 7:l_ank, 8:r_ank, 9:l_heel, 10:r_heel, 11:l_toe, 12:r_toe
const BONES_TORSO = [
  [1, 2],
  [3, 4],
  [1, 3],
  [2, 4],
];
const BONES_LEFT = [
  [3, 5],
  [5, 7],
  [7, 9],
  [7, 11],
  [9, 11],
];
const BONES_RIGHT = [
  [4, 6],
  [6, 8],
  [8, 10],
  [8, 12],
  [10, 12],
];

// ============================================================================
// DOM HELPERS
// ============================================================================

const $ = (id) => document.getElementById(id);

function readConfigFromUI() {
  const massKg = parseFloat($('cfg-mass').value) || 85;
  const heightM = parseFloat($('cfg-height').value) || 1.80;
  const injuredSide = $('cfg-injured-side').value === 'right' ? 'right' : 'left';
  const surface = $('cfg-surface').value || 'fieldturf';
  const shoeStiff = parseFloat($('cfg-shoe-stiff').value) || 21.5;
  const cameraView = $('cfg-camera-view').value || 'oblique-sagittal';
  const slowMoFactor = parseFloat($('cfg-slowmo').value) || 1.0;
  const filterCutoffHz = parseFloat($('cfg-filter-cutoff').value) || 6.0;
  const sampleFps = Math.max(15, Math.min(120, parseInt($('cfg-sample-fps').value, 10) || 30));
  const modelVariant = $('cfg-model-variant').value || 'heavy';
  const useOneEuro = $('cfg-use-one-euro').checked;
  const useBoneConstraint = $('cfg-use-bone-constraint').checked;
  const preEvertedAnkle = $('cfg-pre-everted').checked;
  const directContact = $('cfg-direct-contact').checked;
  const ptsDeg = parseFloat($('cfg-pts').value) || 9.0;
  const mtdMm = parseFloat($('cfg-mtd').value) || 2.0;
  const aclCsaMm2 = parseFloat($('cfg-acl-csa').value) || 32.0;

  return {
    massKg,
    heightM,
    injuredSide,
    surface,
    shoeStiff,
    cameraView,
    slowMoFactor,
    filterCutoffHz,
    sampleFps,
    modelVariant,
    useOneEuro,
    useBoneConstraint,
    preEvertedAnkle,
    directContact,
    ptsDeg,
    mtdMm,
    aclCsaMm2,
    icIndexOverride: state.icIndexOverride,
  };
}

function applyAthleteToUI(athlete = {}) {
  if (Number.isFinite(athlete.massKg)) $('cfg-mass').value = athlete.massKg;
  if (Number.isFinite(athlete.heightM)) $('cfg-height').value = athlete.heightM;
  if (athlete.injuredSide) $('cfg-injured-side').value = athlete.injuredSide;
  if (athlete.surface && SURFACES[athlete.surface]) $('cfg-surface').value = athlete.surface;
  if (Number.isFinite(athlete.shoeStiff)) $('cfg-shoe-stiff').value = athlete.shoeStiff;
  if (athlete.cameraView) $('cfg-camera-view').value = athlete.cameraView;
  if (Number.isFinite(athlete.slowMoFactor)) $('cfg-slowmo').value = athlete.slowMoFactor;
  if (Number.isFinite(athlete.ptsDeg)) $('cfg-pts').value = athlete.ptsDeg;
  if (Number.isFinite(athlete.mtdMm)) $('cfg-mtd').value = athlete.mtdMm;
  if (Number.isFinite(athlete.aclCsaMm2)) $('cfg-acl-csa').value = athlete.aclCsaMm2;
  $('cfg-direct-contact').checked = Boolean(athlete.directContact);
  $('cfg-pre-everted').checked = Boolean(athlete.preEvertedAnkle);
  syncSliderLabels();
}

function syncSliderLabels() {
  $('val-filter-cutoff').textContent = `${parseFloat($('cfg-filter-cutoff').value).toFixed(1)} Hz`;
  $('val-slowmo').textContent = `${parseFloat($('cfg-slowmo').value).toFixed(2)}×`;
  const stiff = parseFloat($('cfg-shoe-stiff').value);
  $('val-shoe-stiff').textContent = `${stiff.toFixed(1)} N·m/deg`;
  $('val-pts').textContent = `${parseFloat($('cfg-pts').value).toFixed(1)}°`;
  $('val-mtd').textContent = `${parseFloat($('cfg-mtd').value).toFixed(1)} mm`;
  $('val-acl-csa').textContent = `${parseFloat($('cfg-acl-csa').value).toFixed(1)} mm²`;

  // Highlight active shoe preset pill
  document.querySelectorAll('.preset-pill').forEach((pill) => {
    const val = parseFloat(pill.dataset.stiff);
    pill.classList.toggle('active', Math.abs(val - stiff) < 0.8);
  });

  // Live preview of anatomical morphology multiplier
  const ptsDeg = parseFloat($('cfg-pts').value) || 9.0;
  const mtdMm = parseFloat($('cfg-mtd').value) || 2.0;
  const aclCsaMm2 = Math.max(10, parseFloat($('cfg-acl-csa').value) || 32.0);
  const marouane = Math.pow(1.75, (ptsDeg - 9.0) / 5.0);
  const mtdMult = Math.pow(3.0, 2.0 - mtdMm);
  const csaMult = 32.0 / aclCsaMm2;
  const comp = marouane * Math.pow(mtdMult, 0.35) * Math.pow(csaMult, 0.75);
  const tier =
    comp >= 1.8
      ? 'High Morphological Risk'
      : comp >= 1.25
      ? 'Elevated Morphological Risk'
      : comp >= 0.85
      ? 'Baseline Morphological Risk'
      : 'Protective Profile';

  const badge = $('anatomy-tier-badge');
  badge.textContent = `${tier} (${comp.toFixed(2)}×)`;
  badge.className = `pill-badge ${comp >= 1.8 ? 'pill-red' : comp >= 1.25 ? 'pill-amber' : 'pill-info'}`;

  $('anatomy-multiplier-summary').innerHTML =
    `Composite Morphology Multiplier: <strong>${comp.toFixed(2)}&times;</strong> &middot; ` +
    `PTS Force Scale: <strong>${marouane.toFixed(2)}&times;</strong> &middot; ` +
    `MTD Odds: <strong>${mtdMult.toFixed(2)}&times;</strong> &middot; ` +
    `CSA Strain Ratio: <strong>${csaMult.toFixed(2)}&times;</strong>`;
}

function setProgress(pct, text) {
  const bar = $('process-progress-bar');
  const label = $('process-status-text');
  if (bar) bar.style.width = `${Math.max(0, Math.min(100, pct))}%`;
  if (label && text) label.textContent = text;
}

// ============================================================================
// TAB NAVIGATION
// ============================================================================

function switchTab(tabId) {
  document.querySelectorAll('.tab-btn').forEach((btn) => {
    btn.classList.toggle('active', btn.dataset.tab === tabId);
  });
  document.querySelectorAll('.tab-panel').forEach((panel) => {
    panel.classList.toggle('active', panel.id === `tab-${tabId}`);
  });

  if (tabId === 'studio') {
    if (state.viewport3d) {
      requestAnimationFrame(() => {
        state.viewport3d.resize();
        renderStudioAtFrame(state.currentFrameIdx);
      });
    }
    if (state.charts.kinematics) state.charts.kinematics.resize();
    if (state.charts.kinetics) state.charts.kinetics.resize();
  } else if (tabId === 'diagnostics') {
    if (state.charts.buttonSweep) state.charts.buttonSweep.resize();
  } else if (tabId === 'literature') {
    renderLiteratureMath();
  }
}

function renderLiteratureMath() {
  if (state.hasRenderedMath || typeof window.renderMathInElement !== 'function') return;
  const litEl = $('tab-literature');
  if (!litEl) return;
  try {
    window.renderMathInElement(litEl, {
      delimiters: [
        { left: '$$', right: '$$', display: true },
        { left: '$', right: '$', display: false },
      ],
      throwOnError: false,
    });
    state.hasRenderedMath = true;
  } catch (err) {
    console.warn('[katex] Render warning:', err);
  }
}

// ============================================================================
// VIDEO LOADING & TARGET LOCK PREVIEW CANVAS
// ============================================================================

function drawTargetCrosshair(ctx, w, h, pt) {
  if (!pt) return;
  const px = pt.x * w;
  const py = pt.y * h;
  ctx.save();
  ctx.strokeStyle = '#38bdf8';
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(px, py, 20, 0, Math.PI * 2);
  ctx.stroke();

  ctx.beginPath();
  ctx.moveTo(px - 30, py);
  ctx.lineTo(px + 30, py);
  ctx.moveTo(px, py - 30);
  ctx.lineTo(px, py + 30);
  ctx.stroke();

  ctx.fillStyle = 'rgba(15, 23, 42, 0.82)';
  ctx.fillRect(px + 14, py - 24, 98, 20);
  ctx.fillStyle = '#38bdf8';
  ctx.font = '600 11px JetBrains Mono, monospace';
  ctx.fillText(`(${pt.x.toFixed(2)}, ${pt.y.toFixed(2)})`, px + 18, py - 10);
  ctx.restore();
}

function renderUploadPreviewCanvas() {
  const canvas = $('upload-preview-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const video = $('studio-video');
  const w = canvas.width;
  const h = canvas.height;

  ctx.fillStyle = '#0b1220';
  ctx.fillRect(0, 0, w, h);

  if (video && video.readyState >= 2 && video.videoWidth > 0) {
    // Letterbox-fit video into preview canvas
    const scale = Math.min(w / video.videoWidth, h / video.videoHeight);
    const dw = video.videoWidth * scale;
    const dh = video.videoHeight * scale;
    const dx = (w - dw) * 0.5;
    const dy = (h - dh) * 0.5;
    ctx.drawImage(video, dx, dy, dw, dh);
  } else {
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
    ctx.lineWidth = 1;
    for (let x = 0; x < w; x += 40) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
      ctx.stroke();
    }
    for (let y = 0; y < h; y += 40) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }
    ctx.fillStyle = '#94a3b8';
    ctx.font = '600 14px Inter, sans-serif';
    ctx.textAlign = 'center';
    ctx.fillText('Video preview loads automatically when a clip is selected', w / 2, h / 2);
    ctx.textAlign = 'left';
  }

  if (state.targetNormPt) {
    drawTargetCrosshair(ctx, w, h, state.targetNormPt);
  }
}

function updateTargetLockReadout() {
  const el = $('target-lock-readout');
  if (!el) return;
  if (state.targetNormPt) {
    el.textContent = `Target: (${state.targetNormPt.x.toFixed(2)}, ${state.targetNormPt.y.toFixed(2)})`;
    el.className = 'mono-pill pill-info';
  } else {
    el.textContent = 'Target: Auto Center';
    el.className = 'mono-pill';
  }
}

function setVideoSource(url, labelText) {
  const video = $('studio-video');
  if (!video) return Promise.resolve(false);
  state.videoUrl = url;

  return new Promise((resolve) => {
    let settled = false;
    const finish = (ok) => {
      if (settled) return;
      settled = true;
      video.removeEventListener('loadeddata', onReady);
      video.removeEventListener('error', onErr);
      if (ok && video.videoWidth > 0) {
        $('upload-file-meta').textContent =
          `${labelText} · ${video.videoWidth}×${video.videoHeight} · ${video.duration.toFixed(2)} s`;
        // Seek slightly into clip for preview if needed
        renderUploadPreviewCanvas();
        renderStudioAtFrame(state.currentFrameIdx);
      } else {
        $('upload-file-meta').textContent = `${labelText} (pose-only trajectory active)`;
      }
      resolve(ok);
    };

    const onReady = () => finish(true);
    const onErr = () => finish(false);

    video.addEventListener('loadeddata', onReady);
    video.addEventListener('error', onErr);
    video.src = url;
    video.load();
    setTimeout(() => finish(video.readyState >= 2), 4500);
  });
}

// ============================================================================
// DEMO CASES RENDERING & EXECUTION
// ============================================================================

function renderDemoCards() {
  const grid = $('demo-cards-grid');
  if (!grid || !state.demosData?.demos) return;

  const demos = Object.values(state.demosData.demos);
  grid.innerHTML = demos
    .map((d) => {
      const ath = d.athlete || {};
      const surf = SURFACES[ath.surface]?.label || ath.surface;
      const isActive = state.activeDemoId === d.id;
      return `
        <article class="demo-card ${isActive ? 'active-demo' : ''}" data-demo-card="${d.id}">
          <div class="demo-card-top">
            <h3>${d.title}</h3>
            <p>${d.subtitle}</p>
            <div class="demo-badges">
              <span class="mono-pill">${ath.injuredSide === 'left' ? 'Left' : 'Right'} Limb</span>
              <span class="mono-pill">${ath.cameraView || 'oblique-sagittal'}</span>
              <span class="mono-pill">${surf}</span>
              <span class="mono-pill">${d.frameCount} frames &middot; ${ath.slowMoFactor ?? 1}&times;</span>
            </div>
          </div>
          <div class="demo-card-actions">
            <button class="btn btn-sm btn-primary" data-demo-load="${d.id}" type="button">
              Load Precomputed Demo
            </button>
            <button class="btn btn-sm btn-secondary" data-demo-live="${d.id}" type="button">
              Re-Run Live MediaPipe
            </button>
          </div>
        </article>
      `;
    })
    .join('');

  grid.querySelectorAll('[data-demo-load]').forEach((btn) => {
    btn.addEventListener('click', () => loadPrecomputedDemo(btn.dataset.demoLoad, { switchToStudio: true }));
  });
  grid.querySelectorAll('[data-demo-live]').forEach((btn) => {
    btn.addEventListener('click', () => runLiveMediaPipeOnDemo(btn.dataset.demoLive));
  });
}

async function loadPrecomputedDemo(demoId, { switchToStudio = false } = {}) {
  const demo = state.demosData?.demos?.[demoId];
  if (!demo) return;

  stopPlayback();
  state.activeDemoId = demoId;
  state.activeTitle = demo.title;
  state.activeSubtitle = demo.subtitle;
  state.sourceType = 'precomputed';
  state.sourceFilename = (demo.videoPath || demoId).split('/').pop();
  state.rawFrames = demo.frames || [];
  state.icIndexOverride = Number.isInteger(demo.events?.icFrame) ? demo.events.icFrame : null;

  // Set default target point from IC frame centroid for visual preview
  const icFr = state.rawFrames[state.icIndexOverride ?? 0];
  if (icFr?.bbox) {
    state.targetNormPt = {
      x: 0.5 * (icFr.bbox[0] + icFr.bbox[2]),
      y: 0.5 * (icFr.bbox[1] + icFr.bbox[3]),
    };
  } else {
    state.targetNormPt = null;
  }
  updateTargetLockReadout();
  applyAthleteToUI(demo.athlete);
  renderDemoCards();

  setProgress(35, `Loaded ${demo.athlete?.name || demoId} precomputed landmarks (${state.rawFrames.length} frames)…`);

  // Kick off video loading in parallel (non-blocking)
  if (demo.videoPath) {
    setVideoSource(demo.videoPath, demo.athlete?.name || demoId);
  }

  await recomputePipeline({ jumpToIc: true });
  setProgress(100, `Ready: ${demo.title} (${state.physics?.engine || 'mujoco-wasm'}).`);

  if (switchToStudio) {
    switchTab('studio');
  }
}

async function runLiveMediaPipeOnDemo(demoId) {
  const demo = state.demosData?.demos?.[demoId];
  if (!demo) return;
  if (state.isExtracting) return;

  stopPlayback();
  state.activeDemoId = demoId;
  state.activeTitle = `${demo.title} (Live MediaPipe)`;
  state.activeSubtitle = demo.subtitle;
  state.sourceType = 'live-demo';
  state.sourceFilename = (demo.videoPath || demoId).split('/').pop();
  state.icIndexOverride = null; // Let auto-detector find IC on freshly extracted clip
  applyAthleteToUI(demo.athlete);
  renderDemoCards();

  // Seed target lock from first frame bbox if user has not set one manually
  const firstFr = demo.frames?.find((f) => f.bbox);
  if (!state.targetNormPt && firstFr?.bbox) {
    state.targetNormPt = {
      x: 0.5 * (firstFr.bbox[0] + firstFr.bbox[2]),
      y: 0.5 * (firstFr.bbox[1] + firstFr.bbox[3]),
    };
    updateTargetLockReadout();
  }

  setProgress(5, `Loading clip ${demo.videoPath} for live MediaPipe extraction…`);
  const loaded = await setVideoSource(demo.videoPath, demo.athlete?.name || demoId);
  if (!loaded) {
    setProgress(0, `Could not load video ${demo.videoPath} for live extraction.`);
    return;
  }

  await extractAndSimulateCurrentVideo({ switchToStudio: true });
}

async function extractAndSimulateCurrentVideo({ switchToStudio = true } = {}) {
  const video = $('studio-video');
  if (!video || !video.src || video.readyState < 1) {
    setProgress(0, 'Please upload a video or choose a demo clip first.');
    return;
  }
  if (state.isExtracting) return;

  state.isExtracting = true;
  $('btn-extract-run').disabled = true;
  stopPlayback();

  try {
    const cfg = readConfigFromUI();
    setProgress(8, `Initializing MediaPipe PoseLandmarker (${cfg.modelVariant})…`);
    await initPoseLandmarker(cfg.modelVariant);

    const frames = await extractVideoPoses(
      video,
      {
        targetNormPt: state.targetNormPt,
        sampleFps: cfg.sampleFps,
        modelVariant: cfg.modelVariant,
        filterCutoffHz: cfg.filterCutoffHz,
      },
      (info) => {
        const pct = 10 + Math.round(info.progress * 70);
        setProgress(
          pct,
          `MediaPipe Pose extraction: frame ${info.frameIndex + 1}/${info.totalFrames} (${info.detected ? 'locked' : 'searching'})`
        );
      }
    );

    if (!frames || frames.length === 0) {
      throw new Error('No frames extracted from video.');
    }

    state.rawFrames = frames;
    state.icIndexOverride = null;
    await recomputePipeline({ jumpToIc: true });
    setProgress(100, `Completed live MediaPipe + ${state.physics?.engine || 'physics'} (${frames.length} frames).`);
    if (switchToStudio) switchTab('studio');
  } catch (err) {
    console.error('[extractAndSimulateCurrentVideo]', err);
    setProgress(0, `Extraction failed: ${err.message}`);
  } finally {
    state.isExtracting = false;
    $('btn-extract-run').disabled = false;
  }
}

// ============================================================================
// KINEMATICS -> MUJOCO PHYSICS -> INJURY ENGINE PIPELINE
// ============================================================================

async function recomputePipeline({ jumpToIc = false } = {}) {
  if (!state.rawFrames || state.rawFrames.length === 0) return;

  const cfg = readConfigFromUI();
  setProgress(82, 'Computing ISB / Grood & Suntay kinematics…');

  const kinematics = computeBiomechanicalKinematics(state.rawFrames, {
    injuredSide: cfg.injuredSide,
    cameraView: cfg.cameraView,
    slowMoFactor: cfg.slowMoFactor,
    filterCutoffHz: cfg.filterCutoffHz,
    useOneEuro: cfg.useOneEuro,
    useBoneConstraint: cfg.useBoneConstraint,
    icIndexOverride: state.icIndexOverride,
  });

  state.kinematics = kinematics;
  updateGravityBanner(kinematics.gravityCheck);

  setProgress(90, 'Running 500 Hz MuJoCo WASM landing physics…');
  const physics = await runPhysicsSimulation(kinematics, {
    massKg: cfg.massKg,
    heightM: cfg.heightM,
    injuredSide: cfg.injuredSide,
    surface: cfg.surface,
    shoeStiff: cfg.shoeStiff,
    ptsDeg: cfg.ptsDeg,
    mtdMm: cfg.mtdMm,
    directContact: cfg.directContact,
  });

  state.physics = physics;
  state.cachedFrameTimes = kinematics.frames.map((f) => f.t);
  state.cachedPoseTimesMs = Array.isArray(physics.pose3d) ? physics.pose3d.map((s) => s.tRelIcMs) : [];

  setProgress(96, 'Scoring Meyer Lab K1–K5 / A1–A3 & 6-zone PTOA…');
  const diagnosis = evaluateInjuryMechanisms(kinematics, physics, cfg);
  state.diagnosis = diagnosis;

  // Update header badge
  const primary = diagnosis.primaryMechanism;
  $('header-active-case-badge').textContent = `${state.activeTitle.split('—')[0].trim()} · ${primary.code} (${primary.score})`;

  // Sync Studio & Diagnostics UI
  if (jumpToIc) {
    state.currentFrameIdx = Math.max(0, Math.min(kinematics.frames.length - 1, kinematics.events.icIdx));
  } else {
    state.currentFrameIdx = Math.max(0, Math.min(kinematics.frames.length - 1, state.currentFrameIdx));
  }
  state.simTimeSec = kinematics.frames[state.currentFrameIdx]?.t || 0;

  if (state.viewport3d) {
    state.viewport3d.setSurfaceTheme(cfg.surface);
    state.viewport3d.resetTrail();
  }
  $('three-surface-badge').textContent = SURFACES[cfg.surface]?.label || cfg.surface;

  updateKpiStrip();
  updateScrubberBounds();
  updateStudioCharts();
  renderStudioAtFrame(state.currentFrameIdx);
  renderDiagnosticsTab();
  renderBenchmarkTable();
}

function updateGravityBanner(gc) {
  const banner = $('gravity-warning-banner');
  const applyBtn = $('btn-apply-suggested-slowmo');
  if (!banner || !gc) return;

  if (gc.plausible) {
    banner.className = 'gravity-status ok';
    banner.textContent = `Gravity Check OK: ${gc.note}`;
    applyBtn.classList.add('hidden');
  } else {
    banner.className = 'gravity-status warn';
    banner.textContent = `Gravity Warning: ${gc.note}`;
    if (Number.isFinite(gc.suggestedSlowMoFactor)) {
      const clampedSug = Math.max(0.25, Math.min(1.0, gc.suggestedSlowMoFactor));
      applyBtn.dataset.suggested = clampedSug.toFixed(2);
      applyBtn.textContent = `Apply Suggested (${clampedSug.toFixed(2)}×)`;
      applyBtn.classList.remove('hidden');
    } else {
      applyBtn.classList.add('hidden');
    }
  }
}

// ============================================================================
// TAB 2: STUDIO RENDERING (KPIs, 2D OVERLAY, 3D VIEWPORT, PLAYBACK, CHARTS)
// ============================================================================

function signedFixed(val, digits = 1) {
  const n = Number(val) || 0;
  return `${n >= 0 ? '+' : ''}${n.toFixed(digits)}`;
}

function updateKpiStrip() {
  const d = state.diagnosis;
  const k = state.kinematics;
  const p = state.physics;
  if (!d || !k || !p) return;

  $('kpi-vgrf').textContent = `${d.kinetics.estVgrfBw.toFixed(2)} BW`;
  $('kpi-tfc').textContent = `${d.kinetics.estTfcKn.toFixed(2)} kN`;
  $('kpi-kam').textContent = `${d.kinetics.estKamNm.toFixed(1)} N·m`;
  $('kpi-ankle-er').textContent = `${d.kinetics.estAnkleTorqueNm.toFixed(1)} N·m`;
  $('kpi-ic-flex').textContent = `${k.summary.kneeFlexAtIc.toFixed(1)}°`;
  $('kpi-primary-mech').textContent = `${d.primaryMechanism.code}: ${d.primaryMechanism.name}`;
  const riskShort = d.landingRisk?.tier === 'LOW_RISK' ? 'LOW RISK' : d.landingRisk?.tier === 'MODERATE_RISK' ? 'MOD RISK' : 'HIGH RISK';
  $('kpi-primary-sub').textContent = `${riskShort} (${d.primaryMechanism.score}/100) · ΔValgus P2 ${signedFixed(k.summary.deltaValgusP2)}° / P3 ${signedFixed(k.summary.deltaValgusP3)}°`;

  const engBadge = $('physics-engine-badge');
  if (p.engine === 'mujoco-wasm') {
    engBadge.textContent = 'MuJoCo WASM Active';
    engBadge.className = 'engine-badge engine-wasm';
  } else {
    engBadge.textContent = 'Analytical Fallback';
    engBadge.className = 'engine-badge engine-fallback';
  }
}

function updateScrubberBounds() {
  const k = state.kinematics;
  if (!k) return;
  const n = k.frames.length;
  const scrubber = $('frame-scrubber');
  scrubber.min = 0;
  scrubber.max = Math.max(0, n - 1);
  scrubber.value = state.currentFrameIdx;

  const icPct = n > 1 ? (k.events.icIdx / (n - 1)) * 100 : 0;
  const colPct = n > 1 ? (k.events.collapseIdx / (n - 1)) * 100 : 0;
  $('marker-ic-pin').style.left = `${icPct.toFixed(1)}%`;
  $('marker-collapse-pin').style.left = `${colPct.toFixed(1)}%`;

  const winBand = $('scrubber-window-band');
  if (winBand && n > 1) {
    const wsPct = ((k.events.overlayStartIdx ?? 0) / (n - 1)) * 100;
    const wePct = ((k.events.overlayEndIdx ?? n - 1) / (n - 1)) * 100;
    winBand.style.left = `${wsPct.toFixed(1)}%`;
    winBand.style.width = `${Math.max(1.5, wePct - wsPct).toFixed(1)}%`;
  }

  $('ic-frame-readout').textContent =
    state.icIndexOverride != null ? `IC: #${k.events.icIdx} (Manual)` : `IC: #${k.events.icIdx} (Auto)`;
}

function findNearestIndex(sortedArr, targetVal) {
  if (!sortedArr || sortedArr.length === 0) return 0;
  let lo = 0;
  let hi = sortedArr.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (sortedArr[mid] < targetVal) lo = mid + 1;
    else hi = mid;
  }
  if (lo > 0 && Math.abs(sortedArr[lo - 1] - targetVal) < Math.abs(sortedArr[lo] - targetVal)) {
    return lo - 1;
  }
  return lo;
}

function classifyPhase(tRelIcMs) {
  if (tRelIcMs < -18) return { code: 'P0', label: 'P0 Pre-IC Flight', cls: 'phase-p0' };
  if (Math.abs(tRelIcMs) <= 18) return { code: 'P1', label: 'P1 Initial Contact (0 ms)', cls: 'phase-p1' };
  if (tRelIcMs <= 50) return { code: 'P2', label: 'P2 Causal Rupture (0–50 ms)', cls: 'phase-p2' };
  return { code: 'P3', label: 'P3 Post-Rupture / Collapse', cls: 'phase-p3' };
}

function interpolateVec3(a, b, alpha, fallback = [0, 0, 0]) {
  const va = a || b || fallback;
  const vb = b || a || fallback;
  return [
    va[0] + (vb[0] - va[0]) * alpha,
    va[1] + (vb[1] - va[1]) * alpha,
    va[2] + (vb[2] - va[2]) * alpha,
  ];
}

function nlerpQuat(qa, qb, alpha) {
  if (!qa && !qb) return [0, 0, 0, 1];
  const a = qa || qb;
  const b = qb || qa;
  const dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  const sign = dot < 0 ? -1 : 1;
  const x = a[0] + (b[0] * sign - a[0]) * alpha;
  const y = a[1] + (b[1] * sign - a[1]) * alpha;
  const z = a[2] + (b[2] * sign - a[2]) * alpha;
  const w = a[3] + (b[3] * sign - a[3]) * alpha;
  const invLen = 1 / Math.max(1e-8, Math.hypot(x, y, z, w));
  return [x * invLen, y * invLen, z * invLen, w * invLen];
}

function interpolatePose3d(pose3d, poseTimesMs, tQueryMs) {
  if (!Array.isArray(pose3d) || pose3d.length === 0) return null;
  if (pose3d.length === 1 || !poseTimesMs || poseTimesMs.length !== pose3d.length) return pose3d[0];
  if (tQueryMs <= poseTimesMs[0]) return pose3d[0];
  const last = pose3d.length - 1;
  if (tQueryMs >= poseTimesMs[last]) return pose3d[last];

  let lo = 0;
  let hi = last;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (poseTimesMs[mid] <= tQueryMs) lo = mid;
    else hi = mid;
  }
  const span = poseTimesMs[hi] - poseTimesMs[lo];
  const alpha = span > 1e-4 ? Math.max(0, Math.min(1, (tQueryMs - poseTimesMs[lo]) / span)) : 0;
  const p0 = pose3d[lo];
  const p1 = pose3d[hi];

  const bodies = {};
  const keys = Object.keys(p0.bodies || {});
  for (const name of keys) {
    const b0 = p0.bodies?.[name];
    const b1 = p1.bodies?.[name];
    if (!b0 && !b1) continue;
    bodies[name] = {
      pos: interpolateVec3(b0?.pos, b1?.pos, alpha),
      quat: nlerpQuat(b0?.quat, b1?.quat, alpha),
    };
  }

  return {
    tReal: p0.tReal + (p1.tReal - p0.tReal) * alpha,
    tRelIcMs: tQueryMs,
    bodies,
    grfVecL: interpolateVec3(p0.grfVecL, p1.grfVecL, alpha),
    grfVecR: interpolateVec3(p0.grfVecR, p1.grfVecR, alpha),
    com: interpolateVec3(p0.com, p1.com, alpha),
    cop: interpolateVec3(p0.cop, p1.cop, alpha),
    mode: alpha < 0.5 ? p0.mode : p1.mode,
  };
}

function formatOverlayStatus(fr, shouldDraw) {
  if (state.overlayMode === 'off') return 'Clean Video · Overlay Off';
  if (shouldDraw) return 'Overlay Active';
  const r = fr?.suppressReason;
  if (r === 'fallen') return 'Clean Video · Post-Fall';
  if (r === 'player_jump') return 'Clean Video · Tracking Guard';
  if (r === 'low_confidence') return 'Clean Video · Low Conf.';
  if (r === 'pre_jump') return 'Clean Video · Pre-Jump';
  if (r === 'post_window') return 'Clean Video · Post-Landing';
  return 'Clean Video';
}

function renderStudioAtFrame(frameIdx, continuousTRelMs = null) {
  const k = state.kinematics;
  const p = state.physics;
  if (!k || !k.frames.length) return;

  const idx = Math.max(0, Math.min(k.frames.length - 1, frameIdx));
  state.currentFrameIdx = idx;
  const fr = k.frames[idx];
  const raw = state.rawFrames[idx] || {};
  const tRelMs = k.tRelIcMs[idx];
  const tQueryMs = Number.isFinite(continuousTRelMs) ? continuousTRelMs : tRelMs;
  const phase = classifyPhase(tRelMs);

  // Scrubber & external telemetry chips (never occluding video pixels)
  $('frame-scrubber').value = idx;
  $('scrubber-frame-label').textContent = `Frame ${idx} / ${k.frames.length - 1}`;
  $('scrubber-time-label').textContent =
    `t = ${fr.tReal.toFixed(3)} s (${tRelMs >= 0 ? '+' : ''}${tRelMs.toFixed(0)} ms rel. IC)`;

  const phasePill = $('hud-phase-pill');
  phasePill.textContent = phase.label;
  phasePill.className = `phase-pill ${phase.cls}`;

  $('hud-knee-flex').textContent = `${fr.kneeFlexInj.toFixed(1)}°`;
  $('hud-knee-valgus').textContent = `${fr.kneeValgusInj.toFixed(1)}° (${fr.deltaValgusFromIc >= 0 ? '+' : ''}${fr.deltaValgusFromIc.toFixed(1)}°)`;
  $('hud-trunk').textContent = `${fr.trunkInclination >= 0 ? '+' : ''}${fr.trunkInclination.toFixed(1)}°`;
  $('hud-com-bos').textContent = fr.comBosNorm.toFixed(2);
  $('hud-t-rel').textContent = `${tRelMs >= 0 ? '+' : ''}${tRelMs.toFixed(0)} ms`;

  // Gate 2D overlay based on overlayMode, Analysis Window, and IC-anchored reliability guard
  const isReliable = fr.trackingReliable !== false;
  const inWin = fr.inAnalysisWindow !== false;
  const shouldDrawOverlay =
    state.overlayMode === 'off'
      ? false
      : state.overlayMode === 'valid'
      ? isReliable
      : isReliable && inWin;

  const overlayBadge = $('hud-overlay-status');
  if (overlayBadge) {
    overlayBadge.textContent = formatOverlayStatus(fr, shouldDrawOverlay);
  }

  // Render 2D Canvas Overlay (clean unobstructed video when suppressed)
  drawPoseOverlayCanvas(raw, fr, k.config.injuredSide, shouldDrawOverlay);

  // Update 3D Viewport across FULL video duration with quaternion/vector interpolation
  if (state.viewport3d && p && p.pose3d && p.pose3d.length > 0) {
    const poseTimesMs = state.cachedPoseTimesMs.length === p.pose3d.length
      ? state.cachedPoseTimesMs
      : p.pose3d.map((s) => s.tRelIcMs);
    const interpPose = interpolatePose3d(p.pose3d, poseTimesMs, tQueryMs);
    const [cwStart, cwEnd] = p.contactWindowMs || [-150, 450];
    const inContactWin = tQueryMs >= cwStart && tQueryMs <= cwEnd;
    const kinIdx = findNearestIndex(p.tRelIcMs, tQueryMs);

    state.viewport3d.updateFrame(interpPose, {
      injuredSide: k.config.injuredSide,
      tfCompression_kN: inContactWin ? p.tfCompression_kN[kinIdx] : 0,
      extKAM_Nm: inContactWin ? p.extKAM_Nm[kinIdx] : 0,
      ats_N: inContactWin ? p.ats_N[kinIdx] : 0,
      itr_Nm: inContactWin ? p.itr_Nm[kinIdx] : 0,
      ankleErTorque_Nm: inContactWin ? p.ankleErTorque_Nm[kinIdx] : 0,
      ankleDfMoment_Nm: inContactWin ? p.ankleDfMoment_Nm[kinIdx] : 0,
      copPos: interpPose?.cop || p.copPos[kinIdx],
    });

    const syncBadge = $('three-sync-badge');
    if (syncBadge) {
      const m = interpPose?.mode || 'kinematic';
      if (m === 'mujoco-contact') {
        syncBadge.textContent = '500 Hz MuJoCo Contact';
        syncBadge.className = 'mono-pill sync-badge-contact';
      } else if (m === 'post-fall-hold') {
        syncBadge.textContent = 'Post-Fall Hold';
        syncBadge.className = 'mono-pill sync-badge-hold';
      } else {
        syncBadge.textContent = 'Full-Clip Sync';
        syncBadge.className = 'mono-pill sync-badge-clean';
      }
    }
  }

  // Update Chart.js vertical cursor without full re-animation
  if (state.charts.kinematics) {
    state.charts.kinematics.options.plugins.phaseCursorPlugin.currentTimeMs = tRelMs;
    state.charts.kinematics.update('none');
  }
  if (state.charts.kinetics) {
    state.charts.kinetics.options.plugins.phaseCursorPlugin.currentTimeMs = tRelMs;
    state.charts.kinetics.update('none');
  }
}

function drawPoseOverlayCanvas(rawFrame, kinFrame, injuredSide, shouldDrawOverlay = true) {
  const canvas = $('pose-overlay-canvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const cw = canvas.width;
  const ch = canvas.height;
  const video = $('studio-video');

  ctx.fillStyle = '#0b1220';
  ctx.fillRect(0, 0, cw, ch);

  let ox = 0;
  let oy = 0;
  let dw = cw;
  let dh = ch;

  if (video && video.readyState >= 2 && video.videoWidth > 0) {
    const scale = Math.min(cw / video.videoWidth, ch / video.videoHeight);
    dw = video.videoWidth * scale;
    dh = video.videoHeight * scale;
    ox = (cw - dw) * 0.5;
    oy = (ch - dh) * 0.5;
    ctx.drawImage(video, ox, oy, dw, dh);
  } else {
    // Clean calibrated grid when video stream is unavailable
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
    ctx.lineWidth = 1;
    for (let x = 0; x < cw; x += 48) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, ch);
      ctx.stroke();
    }
    for (let y = 0; y < ch; y += 48) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(cw, y);
      ctx.stroke();
    }
  }

  if (!shouldDrawOverlay) return;

  const lm = rawFrame?.lm2d;
  if (!lm || lm.length < LANDMARK_NAMES.length) return;

  const toPx = (idx) => [ox + lm[idx][0] * dw, oy + lm[idx][1] * dh, lm[idx][2] ?? 1];

  // 1. Optional Tracked Athlete ROI Bounding Box (toggled off by default to keep video clear)
  if (state.showRoiBox && Array.isArray(rawFrame.bbox) && rawFrame.bbox.length === 4) {
    const [bx1, by1, bx2, by2] = rawFrame.bbox;
    ctx.save();
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.72)';
    ctx.lineWidth = 1.8;
    ctx.setLineDash([6, 4]);
    ctx.strokeRect(ox + bx1 * dw, oy + by1 * dh, (bx2 - bx1) * dw, (by2 - by1) * dh);
    ctx.restore();
  }

  // 2. COM_BOS floor projection line (Pelvis*0.6 + Shoulder*0.4 -> injured ankle/heel)
  const pLSh = toPx(1);
  const pRSh = toPx(2);
  const pLHip = toPx(3);
  const pRHip = toPx(4);
  const comX = 0.6 * 0.5 * (pLHip[0] + pRHip[0]) + 0.4 * 0.5 * (pLSh[0] + pRSh[0]);
  const comY = 0.6 * 0.5 * (pLHip[1] + pRHip[1]) + 0.4 * 0.5 * (pLSh[1] + pRSh[1]);
  const injAnkIdx = injuredSide === 'left' ? 7 : 8;
  const injHeelIdx = injuredSide === 'left' ? 9 : 10;
  const pAnk = toPx(injAnkIdx);
  const pHeel = toPx(injHeelIdx);
  const bosX = 0.5 * (pAnk[0] + pHeel[0]);
  const bosY = Math.max(pAnk[1], pHeel[1]);

  ctx.save();
  ctx.strokeStyle = '#f59e0b';
  ctx.lineWidth = 2.5;
  ctx.setLineDash([5, 4]);
  ctx.beginPath();
  ctx.moveTo(comX, comY);
  ctx.lineTo(comX, bosY);
  ctx.lineTo(bosX, bosY);
  ctx.stroke();
  ctx.fillStyle = '#f59e0b';
  ctx.beginPath();
  ctx.arc(comX, comY, 5.5, 0, Math.PI * 2);
  ctx.fill();
  ctx.restore();

  // 3. Draw Skeleton Bones
  const drawBoneSet = (bones, color, width) => {
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.lineCap = 'round';
    for (const [a, b] of bones) {
      const pa = toPx(a);
      const pb = toPx(b);
      if (pa[2] < 0.15 || pb[2] < 0.15) continue;
      ctx.globalAlpha = pa[2] < 0.4 || pb[2] < 0.4 ? 0.45 : 0.95;
      ctx.beginPath();
      ctx.moveTo(pa[0], pa[1]);
      ctx.lineTo(pb[0], pb[1]);
      ctx.stroke();
    }
    ctx.restore();
  };

  drawBoneSet(BONES_TORSO, '#e2e8f0', 3.0);
  // Head/nose tether
  const pNose = toPx(0);
  if (pNose[2] >= 0.25) {
    ctx.save();
    ctx.strokeStyle = '#cbd5e1';
    ctx.lineWidth = 2.5;
    ctx.beginPath();
    ctx.moveTo(0.5 * (pLSh[0] + pRSh[0]), 0.5 * (pLSh[1] + pRSh[1]));
    ctx.lineTo(pNose[0], pNose[1]);
    ctx.stroke();
    ctx.restore();
  }

  const leftColor = injuredSide === 'left' ? '#ef4444' : '#38bdf8';
  const rightColor = injuredSide === 'right' ? '#ef4444' : '#38bdf8';
  drawBoneSet(BONES_LEFT, leftColor, injuredSide === 'left' ? 4.2 : 3.2);
  drawBoneSet(BONES_RIGHT, rightColor, injuredSide === 'right' ? 4.2 : 3.2);

  // 4. Keypoint Nodes
  for (let i = 0; i < LANDMARK_NAMES.length; i++) {
    const pt = toPx(i);
    if (pt[2] < 0.15) continue;
    const isLeftNode = i === 1 || i === 3 || i === 5 || i === 7 || i === 9 || i === 11;
    const isRightNode = i === 2 || i === 4 || i === 6 || i === 8 || i === 10 || i === 12;
    let color = '#f8fafc';
    if (isLeftNode) color = injuredSide === 'left' ? '#fca5a5' : '#7dd3fc';
    if (isRightNode) color = injuredSide === 'right' ? '#fca5a5' : '#7dd3fc';

    ctx.beginPath();
    ctx.arc(pt[0], pt[1], i === 5 || i === 6 ? 5.5 : 4, 0, Math.PI * 2);
    ctx.fillStyle = color;
    ctx.fill();
    ctx.lineWidth = 1.5;
    ctx.strokeStyle = '#0f172a';
    ctx.stroke();
  }
}

// ============================================================================
// PLAYBACK ENGINE (CONTINUOUS VIDEO CLOCK + FULL-CLIP 3D SYNC)
// ============================================================================

function togglePlayback() {
  if (state.isPlaying) {
    stopPlayback();
  } else {
    startPlayback();
  }
}

function startPlayback() {
  if (!state.kinematics?.frames?.length) return;
  const k = state.kinematics;
  const n = k.frames.length;
  const frameTimes = state.cachedFrameTimes.length === n ? state.cachedFrameTimes : k.frames.map((f) => f.t);

  // Restart if at end
  if (state.currentFrameIdx >= n - 1) {
    state.currentFrameIdx = 0;
    state.simTimeSec = k.frames[0].t;
    if (state.viewport3d) state.viewport3d.resetTrail();
  }

  state.isPlaying = true;
  $('btn-play-pause').innerHTML = '&#10074;&#10074; Pause';
  state.lastTickTs = performance.now();

  const video = $('studio-video');
  const canUseVideoClock = video && video.readyState >= 2 && video.duration > 0;
  let videoPlayActive = false;
  if (canUseVideoClock) {
    try {
      video.currentTime = k.frames[state.currentFrameIdx].t;
      video.playbackRate = state.playbackSpeed;
      const playPromise = video.play();
      if (playPromise && typeof playPromise.then === 'function') {
        playPromise.then(() => { videoPlayActive = true; }).catch(() => { videoPlayActive = false; });
      } else {
        videoPlayActive = !video.paused;
      }
    } catch (_) {
      videoPlayActive = false;
    }
  }

  const slowMo = k.config.slowMoFactor || 1.0;
  const icRealSec = k.events.icTimeRealSec || 0;

  const stepLoop = (now) => {
    if (!state.isPlaying) return;
    const dtWall = Math.min(0.1, (now - state.lastTickTs) / 1000);
    state.lastTickTs = now;

    let nextIdx = state.currentFrameIdx;
    let continuousTRelMs = null;

    if (canUseVideoClock && videoPlayActive && !video.paused && !video.ended) {
      const vt = video.currentTime;
      state.simTimeSec = vt;
      nextIdx = findNearestIndex(frameTimes, vt);
      continuousTRelMs = (vt * slowMo - icRealSec) * 1000;
    } else {
      state.simTimeSec += dtWall * state.playbackSpeed;
      nextIdx = findNearestIndex(frameTimes, state.simTimeSec);
      continuousTRelMs = (state.simTimeSec * slowMo - icRealSec) * 1000;
    }

    renderStudioAtFrame(nextIdx, continuousTRelMs);

    if (nextIdx >= n - 1 || (canUseVideoClock && video.ended)) {
      stopPlayback();
      return;
    }
    state.rafId = requestAnimationFrame(stepLoop);
  };

  state.rafId = requestAnimationFrame(stepLoop);
}

function stopPlayback() {
  state.isPlaying = false;
  if (state.rafId != null) {
    cancelAnimationFrame(state.rafId);
    state.rafId = null;
  }
  const btn = $('btn-play-pause');
  if (btn) btn.innerHTML = '&#9654; Play';
  const video = $('studio-video');
  if (video && !video.paused) {
    try {
      video.pause();
    } catch (_) {
      // Ignore
    }
  }
}

function seekToFrame(idx) {
  if (!state.kinematics?.frames?.length) return;
  const clamped = Math.max(0, Math.min(state.kinematics.frames.length - 1, idx));
  state.currentFrameIdx = clamped;
  const targetTime = state.kinematics.frames[clamped].t;
  state.simTimeSec = targetTime;

  const video = $('studio-video');
  if (video && video.readyState >= 1) {
    const onSeeked = () => {
      video.removeEventListener('seeked', onSeeked);
      renderStudioAtFrame(clamped);
    };
    video.addEventListener('seeked', onSeeked);
    try {
      video.currentTime = targetTime;
    } catch (_) {
      video.removeEventListener('seeked', onSeeked);
    }
  }
  renderStudioAtFrame(clamped);
}

// ============================================================================
// CHART.JS SYNCHRONIZED TIME-SERIES & PHASE CURSOR PLUGIN
// ============================================================================

const phaseCursorPlugin = {
  id: 'phaseCursorPlugin',
  beforeDatasetsDraw(chart) {
    const opts = chart.options.plugins?.phaseCursorPlugin;
    if (!opts) return;
    const { ctx, chartArea, scales } = chart;
    const xScale = scales.x;
    if (!xScale || !chartArea) return;

    const p2Start = xScale.getPixelForValue(0);
    const p2End = xScale.getPixelForValue(opts.p2EndMs ?? 50);

    ctx.save();
    // P2 (0-50 ms) causal rupture window shading
    const left = Math.max(chartArea.left, Math.min(chartArea.right, p2Start));
    const right = Math.max(chartArea.left, Math.min(chartArea.right, p2End));
    if (right > left) {
      ctx.fillStyle = 'rgba(239, 68, 68, 0.11)';
      ctx.fillRect(left, chartArea.top, right - left, chartArea.bottom - chartArea.top);
      ctx.fillStyle = '#b91c1c';
      ctx.font = '700 10px JetBrains Mono, monospace';
      ctx.fillText('P2 (0–50ms)', left + 4, chartArea.top + 12);
    }
    ctx.restore();
  },
  afterDatasetsDraw(chart) {
    const opts = chart.options.plugins?.phaseCursorPlugin;
    if (!opts) return;
    const { ctx, chartArea, scales } = chart;
    const xScale = scales.x;
    if (!xScale || !chartArea) return;

    ctx.save();
    // Horizontal Meyer Lab threshold dashed lines
    if (Array.isArray(opts.thresholds)) {
      for (const th of opts.thresholds) {
        const yScale = scales[th.yAxisID || 'y'];
        if (!yScale) continue;
        const py = yScale.getPixelForValue(th.y);
        if (py < chartArea.top || py > chartArea.bottom) continue;
        ctx.strokeStyle = th.color || '#ef4444';
        ctx.lineWidth = 1.25;
        ctx.setLineDash([5, 4]);
        ctx.beginPath();
        ctx.moveTo(chartArea.left, py);
        ctx.lineTo(chartArea.right, py);
        ctx.stroke();

        ctx.fillStyle = th.color || '#ef4444';
        ctx.font = '600 10px JetBrains Mono, monospace';
        ctx.fillText(th.label, chartArea.right - ctx.measureText(th.label).width - 6, py - 4);
      }
    }

    // Current scrubbed vertical cursor line
    if (Number.isFinite(opts.currentTimeMs)) {
      const cx = xScale.getPixelForValue(opts.currentTimeMs);
      if (cx >= chartArea.left && cx <= chartArea.right) {
        ctx.setLineDash([]);
        ctx.strokeStyle = '#0284c7';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.moveTo(cx, chartArea.top);
        ctx.lineTo(cx, chartArea.bottom);
        ctx.stroke();
      }
    }
    ctx.restore();
  },
};

function updateStudioCharts() {
  const k = state.kinematics;
  const p = state.physics;
  if (!k || !p || typeof window.Chart !== 'function') return;

  const p2Ms = Math.max(30, k.events.p2WindowRealMs || 50);
  // Show a crisp landing window around IC ([-350 ms, +550 ms]) or full physics span
  const minX = Math.max(k.tRelIcMs[0], -350);
  const maxX = Math.min(k.tRelIcMs[k.tRelIcMs.length - 1], 550);

  const makePts = (xArr, yArr) =>
    xArr
      .map((x, i) => ({ x: Number(x.toFixed(1)), y: Number((yArr[i] ?? 0).toFixed(2)) }))
      .filter((pt) => pt.x >= minX - 20 && pt.x <= maxX + 20);

  const injDf = k.config.injuredSide === 'left' ? k.ankleDfL : k.ankleDfR;

  const kinDatasets = [
    {
      label: 'Knee Flexion (°)',
      data: makePts(k.tRelIcMs, k.kneeFlexInj),
      borderColor: '#2563eb',
      backgroundColor: 'rgba(37,99,235,0.1)',
      borderWidth: 2.2,
      pointRadius: 0,
      tension: 0.25,
    },
    {
      label: 'Knee Valgus (°)',
      data: makePts(k.tRelIcMs, k.kneeValgusInj),
      borderColor: '#dc2626',
      backgroundColor: 'rgba(220,38,38,0.1)',
      borderWidth: 2.2,
      pointRadius: 0,
      tension: 0.25,
    },
    {
      label: 'Trunk Inclination (+URL °)',
      data: makePts(k.tRelIcMs, k.trunkInclination),
      borderColor: '#059669',
      borderWidth: 1.8,
      pointRadius: 0,
      tension: 0.25,
    },
    {
      label: 'Ankle Dorsiflexion (°)',
      data: makePts(k.tRelIcMs, injDf),
      borderColor: '#d97706',
      borderDash: [4, 3],
      borderWidth: 1.8,
      pointRadius: 0,
      tension: 0.25,
    },
  ];

  const handleChartClick = (event, chart) => {
    const xScale = chart.scales.x;
    if (!xScale) return;
    const rect = chart.canvas.getBoundingClientRect();
    const clickX = event.native ? event.native.clientX - rect.left : event.x;
    const clickedMs = xScale.getValueForPixel(clickX);
    if (Number.isFinite(clickedMs)) {
      const idx = findNearestIndex(k.tRelIcMs, clickedMs);
      stopPlayback();
      seekToFrame(idx);
    }
  };

  if (state.charts.kinematics) state.charts.kinematics.destroy();
  state.charts.kinematics = new window.Chart($('chart-kinematics'), {
    type: 'line',
    plugins: [phaseCursorPlugin],
    data: { datasets: kinDatasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      interaction: { mode: 'nearest', intersect: false },
      onClick: (evt, _els, chart) => handleChartClick(evt, chart),
      scales: {
        x: {
          type: 'linear',
          min: minX,
          max: maxX,
          title: { display: true, text: 'Time Relative to IC (ms)', font: { size: 11, weight: '600' } },
        },
        y: {
          title: { display: true, text: 'Angle (°)', font: { size: 11, weight: '600' } },
        },
      },
      plugins: {
        legend: { position: 'top', labels: { boxWidth: 12, font: { size: 11 } } },
        phaseCursorPlugin: {
          currentTimeMs: k.tRelIcMs[state.currentFrameIdx] || 0,
          p2EndMs: p2Ms,
          thresholds: [
            { y: 0, label: '0° Extension/Neutral', color: '#64748b' },
            { y: 30, label: '30° Safe Flexion', color: '#059669' },
          ],
        },
      },
    },
  });

  // Kinetics Chart
  const kineticDatasets = [
    {
      label: 'TFC (kN)',
      yAxisID: 'yLeft',
      data: makePts(p.tRelIcMs, p.tfCompression_kN),
      borderColor: '#dc2626',
      borderWidth: 2.3,
      pointRadius: 0,
      tension: 0.22,
    },
    {
      label: 'vGRF (BW)',
      yAxisID: 'yLeft',
      data: makePts(p.tRelIcMs, p.vGRF_BW),
      borderColor: '#0284c7',
      borderWidth: 2.0,
      pointRadius: 0,
      tension: 0.22,
    },
    {
      label: 'Ext KAM (N·m)',
      yAxisID: 'yRight',
      data: makePts(p.tRelIcMs, p.extKAM_Nm),
      borderColor: '#9333ea',
      borderWidth: 1.9,
      pointRadius: 0,
      tension: 0.22,
    },
    {
      label: 'Ankle ER Torque (N·m)',
      yAxisID: 'yRight',
      data: makePts(p.tRelIcMs, p.ankleErTorque_Nm),
      borderColor: '#d97706',
      borderDash: [4, 3],
      borderWidth: 1.9,
      pointRadius: 0,
      tension: 0.22,
    },
  ];

  if (state.charts.kinetics) state.charts.kinetics.destroy();
  state.charts.kinetics = new window.Chart($('chart-kinetics'), {
    type: 'line',
    plugins: [phaseCursorPlugin],
    data: { datasets: kineticDatasets },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      interaction: { mode: 'nearest', intersect: false },
      onClick: (evt, _els, chart) => handleChartClick(evt, chart),
      scales: {
        x: {
          type: 'linear',
          min: minX,
          max: maxX,
          title: { display: true, text: 'Time Relative to IC (ms)', font: { size: 11, weight: '600' } },
        },
        yLeft: {
          type: 'linear',
          position: 'left',
          title: { display: true, text: 'TFC (kN) / vGRF (BW)', font: { size: 11, weight: '600' } },
        },
        yRight: {
          type: 'linear',
          position: 'right',
          grid: { drawOnChartArea: false },
          title: { display: true, text: 'Moment / Torque (N·m)', font: { size: 11, weight: '600' } },
        },
      },
      plugins: {
        legend: { position: 'top', labels: { boxWidth: 12, font: { size: 11 } } },
        phaseCursorPlugin: {
          currentTimeMs: k.tRelIcMs[state.currentFrameIdx] || 0,
          p2EndMs: p2Ms,
          thresholds: [
            { y: 3.7, yAxisID: 'yLeft', label: '3.7 kN Comb. TFC+VB', color: '#f59e0b' },
            { y: 6.0, yAxisID: 'yLeft', label: '6.0 kN Iso. TFC', color: '#dc2626' },
            { y: 25.25, yAxisID: 'yRight', label: '25.25 N·m Myer KAM', color: '#9333ea' },
            { y: 71.0, yAxisID: 'yRight', label: '71 N·m Ankle ER (50%)', color: '#b45309' },
          ],
        },
      },
    },
  });
}

// ============================================================================
// TAB 3: DIAGNOSTICS, BUTTON SWEEP, 6-ZONE PTOA SVG, OPENLESS, BENCHMARKS
// ============================================================================

function renderDiagnosticsTab() {
  const d = state.diagnosis;
  const k = state.kinematics;
  if (!d || !k) return;

  // 1. Causal Verdict Banner
  const k3Timing = d.knee.K3.valgusTimingPhase;
  const timingBadge = $('verdict-timing-badge');
  if (k3Timing === 'P2_CAUSAL_0_50MS') {
    timingBadge.textContent = `P2 Causal 0–50 ms (${signedFixed(k.summary.deltaValgusP2)}° Early Valgus)`;
    timingBadge.className = 'phase-pill phase-p2';
  } else if (k3Timing === 'P3_POST_RUPTURE_SECONDARY') {
    timingBadge.textContent = `P3 Post-Rupture Collapse (${signedFixed(k.summary.deltaValgusP2)}° P2 → ${signedFixed(k.summary.deltaValgusP3)}° P3)`;
    timingBadge.className = 'phase-pill phase-p3';
  } else {
    timingBadge.textContent = `Minimal Frontal Valgus (ΔP2 ${signedFixed(k.summary.deltaValgusP2)}°)`;
    timingBadge.className = 'phase-pill phase-p1';
  }

  const riskTag = d.landingRisk?.label ? ` [${d.landingRisk.label}]` : '';
  $('verdict-title').textContent = `Primary Verdict: ${d.primaryMechanism.code} — ${d.primaryMechanism.name} (${d.primaryMechanism.score}/100)${riskTag}`;
  $('verdict-summary').textContent = d.landingRisk?.protectiveAbsorption
    ? d.landingRisk.summary
    : d.primaryMechanism.rationales[0] || d.landingRisk?.summary || '';
  $('verdict-gravity-text').textContent = k.gravityCheck.note;

  // 2. Ranked Knee & Ankle Mechanism Cards
  const renderMechCards = (containerId, list) => {
    const sorted = [...list].sort((a, b) => b.score - a.score);
    $(containerId).innerHTML = sorted
      .map((m, idx) => {
        const barColor = m.score >= 70 ? '#dc2626' : m.score >= 45 ? '#d97706' : '#059669';
        return `
          <div class="mech-item ${idx === 0 && m.score > 0 ? 'mech-top' : ''}">
            <div class="mech-head">
              <div class="mech-title">
                <span class="mech-code">${m.code}</span>${m.name}
              </div>
              <div class="mech-score" style="color:${barColor}">${m.score} / 100</div>
            </div>
            <div class="score-bar-track">
              <div class="score-bar-fill" style="width:${m.score}%; background:${barColor}"></div>
            </div>
            <ul class="mech-reasons">
              ${m.rationales.map((r) => `<li>${r}</li>`).join('')}
            </ul>
          </div>
        `;
      })
      .join('');
  };

  renderMechCards('knee-mechanisms-list', Object.values(d.knee));
  renderMechCards('ankle-mechanisms-list', Object.values(d.ankle));

  // 3. Button, Wei, Meyer & Haut (2013) Stiffness Sweep Chart
  renderButtonSweepChart(d, k);

  // 4. 6-Zone Tibial Plateau PTOA Contact Pressure & FEA Tresca SVG
  renderPtoaPlateauMap(d.ptoa, d.params.injuredSide);

  // 5. OpenLESS 7-Item Table
  renderOpenLessTable(d.openLess);
}

function renderButtonSweepChart(d, k) {
  if (typeof window.Chart !== 'function') return;
  const sum = k.summary || {};
  const tiDorsi = Math.max(-15, Math.min(25, sum.ankleDfAtIc ?? -10));
  const tiRotObs = Math.max(
    Math.max(0, sum.maxFootExtRotExcursion ?? 12),
    Math.max(0, Math.abs(sum.footExtRotAtIc ?? 10) - 22)
  );
  const tiRot = Math.max(12, Math.min(45, tiRotObs));
  const tiEver = d.params.preEvertedAnkle ? Math.max(15, sum.maxEversionPost ?? 18) : (sum.maxEversionPost ?? 4);
  const sweep = computeStiffnessSweep(tiDorsi, tiRot, tiEver);
  const curStiff = d.params.stiffNmDeg;

  $('button-current-badge').textContent = `${curStiff.toFixed(1)} N·m/deg`;
  const btn = d.kinetics.buttonTransfer;
  $('button-transfer-readout').innerHTML =
    `At <strong>${curStiff.toFixed(1)} N&middot;m/deg</strong> (TI<sub>rot</sub>=${tiRot.toFixed(1)}&deg;, TI<sub>ever</sub>=${tiEver.toFixed(1)}&deg;): ` +
    `<strong>AJ<sub>rot</sub> = ${btn.ajRot.toFixed(2)}&deg;</strong> &middot; ` +
    `<strong>AJ<sub>ever</sub> = ${btn.ajEver.toFixed(2)}&deg;</strong> &middot; ` +
    `<strong>AJ<sub>dorsi</sub> = ${btn.ajDorsi.toFixed(2)}&deg;</strong> &rarr; ` +
    `${curStiff < 28 ? '<em>A1 Isolated ATiFL Window (eversion permitted)</em>' : curStiff >= 35 ? '<em>A2 Complex ATiFL+ADL / Fibular Fx Risk (eversion suppressed)</em>' : '<em>Transition Zone (A1 &harr; A2)</em>'}`;

  const markerPlugin = {
    id: 'stiffnessMarkerPlugin',
    afterDatasetsDraw(chart) {
      const { ctx, chartArea, scales } = chart;
      const xScale = scales.x;
      if (!xScale || !chartArea) return;
      const px = xScale.getPixelForValue(curStiff);
      if (px < chartArea.left || px > chartArea.right) return;
      ctx.save();
      ctx.strokeStyle = '#0f172a';
      ctx.lineWidth = 2;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(px, chartArea.top);
      ctx.lineTo(px, chartArea.bottom);
      ctx.stroke();

      ctx.fillStyle = '#0f172a';
      ctx.font = '700 10px JetBrains Mono, monospace';
      const label = `Current ${curStiff.toFixed(1)}`;
      const lx = Math.min(chartArea.right - 80, px + 4);
      ctx.fillText(label, lx, chartArea.top + 12);
      ctx.restore();
    },
  };

  if (state.charts.buttonSweep) state.charts.buttonSweep.destroy();
  state.charts.buttonSweep = new window.Chart($('chart-button-sweep'), {
    type: 'line',
    plugins: [markerPlugin],
    data: {
      datasets: [
        {
          label: 'AJ_rot (Internal Talocrural ER, °)',
          yAxisID: 'yDeg',
          data: sweep.points.map((pt) => ({ x: pt.stiffNmDeg, y: Number(pt.ajRot.toFixed(2)) })),
          borderColor: '#dc2626',
          borderWidth: 2.2,
          pointRadius: 2,
          tension: 0.2,
        },
        {
          label: 'AJ_ever (Talocrural Eversion, °)',
          yAxisID: 'yDeg',
          data: sweep.points.map((pt) => ({ x: pt.stiffNmDeg, y: Number(pt.ajEver.toFixed(2)) })),
          borderColor: '#0284c7',
          borderWidth: 2.2,
          pointRadius: 2,
          tension: 0.2,
        },
        {
          label: 'A1 ATiFL Risk Index',
          yAxisID: 'yRisk',
          data: sweep.points.map((pt) => ({ x: pt.stiffNmDeg, y: Number(pt.atflRiskIndex.toFixed(1)) })),
          borderColor: '#059669',
          borderDash: [5, 3],
          borderWidth: 1.8,
          pointRadius: 0,
          tension: 0.2,
        },
        {
          label: 'A2 Complex ADL Risk Index',
          yAxisID: 'yRisk',
          data: sweep.points.map((pt) => ({ x: pt.stiffNmDeg, y: Number(pt.adlRiskIndex.toFixed(1)) })),
          borderColor: '#d97706',
          borderDash: [5, 3],
          borderWidth: 1.8,
          pointRadius: 0,
          tension: 0.2,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      scales: {
        x: {
          type: 'linear',
          min: 10,
          max: 55,
          title: { display: true, text: 'Shoe / Tape Rotational Stiffness (N·m/deg)', font: { size: 11, weight: '600' } },
        },
        yDeg: {
          type: 'linear',
          position: 'left',
          title: { display: true, text: 'Talocrural Motion (°)', font: { size: 11, weight: '600' } },
        },
        yRisk: {
          type: 'linear',
          position: 'right',
          min: 0,
          max: 100,
          grid: { drawOnChartArea: false },
          title: { display: true, text: 'Risk Index (0–100)', font: { size: 11, weight: '600' } },
        },
      },
      plugins: {
        legend: { position: 'top', labels: { boxWidth: 12, font: { size: 10.5 } } },
      },
    },
  });
}

function pressureToColor(mpa) {
  if (mpa >= 30) return '#dc2626'; // Severe microcrack >= 30 MPa
  if (mpa >= 25) return '#f59e0b'; // Chondrocyte death >= 25 MPa
  if (mpa >= 18) return '#38bdf8'; // Moderate load
  return '#10b981'; // Low / safe
}

function renderPtoaPlateauMap(ptoa, injuredSide) {
  const isLeft = injuredSide === 'left';
  $('ptoa-side-label').textContent = isLeft ? 'Left' : 'Right';

  const alertsEl = $('ptoa-alert-badges');
  alertsEl.innerHTML = `
    <span class="pill-badge ${ptoa.exceeds25MpaCount > 0 ? 'pill-amber' : 'pill-emerald'}">
      &ge;25 MPa Zones: ${ptoa.exceeds25MpaCount}/6
    </span>
    <span class="pill-badge ${ptoa.exceeds30MpaCount > 0 ? 'pill-red' : 'pill-emerald'}">
      &ge;30 MPa Severe: ${ptoa.exceeds30MpaCount}/6
    </span>
  `;

  // In top-down axial view (Anterior at top, Posterior at bottom):
  // Left knee: Medial is Right-side of SVG (or anatomical standard: view from superior -> Medial is Right for Left knee, Left for Right knee).
  const z = ptoa.zones;
  const leftColZones = isLeft
    ? [
        { key: 'latAnt', label: 'Lat Ant', data: z.latAnt },
        { key: 'latCent', label: 'Lat Cent', data: z.latCent },
        { key: 'latPost', label: 'Lat Post', data: z.latPost },
      ]
    : [
        { key: 'medAnt', label: 'Med Ant', data: z.medAnt },
        { key: 'medCent', label: 'Med Cent', data: z.medCent },
        { key: 'medPost', label: 'Med Post', data: z.medPost },
      ];
  const rightColZones = isLeft
    ? [
        { key: 'medAnt', label: 'Med Ant', data: z.medAnt },
        { key: 'medCent', label: 'Med Cent', data: z.medCent },
        { key: 'medPost', label: 'Med Post', data: z.medPost },
      ]
    : [
        { key: 'latAnt', label: 'Lat Ant', data: z.latAnt },
        { key: 'latCent', label: 'Lat Cent', data: z.latCent },
        { key: 'latPost', label: 'Lat Post', data: z.latPost },
      ];

  const leftTitle = isLeft ? 'LATERAL' : 'MEDIAL';
  const rightTitle = isLeft ? 'MEDIAL' : 'LATERAL';

  const drawCol = (items, xBase) =>
    items
      .map((item, rowIdx) => {
        const yBase = 56 + rowIdx * 68;
        const fill = pressureToColor(item.data.pressureMpa);
        return `
          <g>
            <rect x="${xBase}" y="${yBase}" width="142" height="58" rx="12" fill="${fill}" fill-opacity="0.26" stroke="${fill}" stroke-width="2.2" />
            <text x="${xBase + 71}" y="${yBase + 21}" text-anchor="middle" fill="#cbd5e1" font-size="11" font-weight="600" font-family="Inter, sans-serif">${item.label}</text>
            <text x="${xBase + 71}" y="${yBase + 43}" text-anchor="middle" fill="#ffffff" font-size="16" font-weight="700" font-family="JetBrains Mono, monospace">${item.data.pressureMpa.toFixed(1)} MPa</text>
          </g>
        `;
      })
      .join('');

  $('ptoa-plateau-svg').innerHTML = `
    <text x="210" y="20" text-anchor="middle" fill="#94a3b8" font-size="11" font-weight="700" font-family="JetBrains Mono, monospace">ANTERIOR (Tibial Tubercle)</text>
    <text x="115" y="42" text-anchor="middle" fill="#7dd3fc" font-size="11" font-weight="700">${leftTitle}</text>
    <text x="305" y="42" text-anchor="middle" fill="#7dd3fc" font-size="11" font-weight="700">${rightTitle}</text>
    <!-- Tibial plateau silhouette -->
    <ellipse cx="115" cy="156" rx="84" ry="112" fill="none" stroke="#334155" stroke-width="2" stroke-dasharray="4 3" />
    <ellipse cx="305" cy="156" rx="84" ry="112" fill="none" stroke="#334155" stroke-width="2" stroke-dasharray="4 3" />
    <!-- Intercondylar eminence -->
    <rect x="202" y="96" width="16" height="120" rx="8" fill="#1e293b" stroke="#475569" stroke-width="1.5" />
    ${drawCol(leftColZones, 44)}
    ${drawCol(rightColZones, 234)}
    <text x="210" y="286" text-anchor="middle" fill="#94a3b8" font-size="11" font-weight="700" font-family="JetBrains Mono, monospace">POSTERIOR (PCL Facet)</text>
  `;

  const zoneOrder = [
    ['medAnt', 'Medial Anterior'],
    ['medCent', 'Medial Central'],
    ['medPost', 'Medial Posterior'],
    ['latAnt', 'Lateral Anterior'],
    ['latCent', 'Lateral Central'],
    ['latPost', 'Lateral Posterior'],
  ];

  $('ptoa-zone-details').innerHTML = zoneOrder
    .map(([key, name]) => {
      const dZone = z[key];
      return `
        <div class="ptoa-zone-row">
          <div>
            <strong>${name}</strong>: <span class="mono">${dZone.pressureMpa.toFixed(1)} MPa</span>
          </div>
          <div class="tresca-badges">
            <span class="tresca-tag ${dZone.exceedsAcTresca ? 'fail' : ''}" title="Articular Cartilage Tresca limit 5.5 MPa">AC ${dZone.acTrescaMpa}</span>
            <span class="tresca-tag ${dZone.exceedsTbTresca ? 'fail' : ''}" title="Trabecular Bone Tresca limit 15.0 MPa">TB ${dZone.tbTrescaMpa}</span>
            <span class="tresca-tag ${dZone.exceedsSbTresca ? 'fail' : ''}" title="Subchondral Bone Tresca limit">SB ${dZone.sbTrescaMpa}</span>
          </div>
        </div>
      `;
    })
    .join('');

  $('ptoa-mri-match').innerHTML = `<strong>Predicted MRI Bone Bruise &amp; Cartilage Pattern:</strong> ${ptoa.mriBoneBruiseMatch}`;
}

function renderOpenLessTable(openLess) {
  const badge = $('openless-summary-badge');
  badge.textContent = `${openLess.errorCount} / ${openLess.totalItems} Errors · ${openLess.overallRisk}`;
  badge.className = `pill-badge ${
    openLess.errorCount >= 5 ? 'pill-red' : openLess.errorCount >= 3 ? 'pill-amber' : 'pill-emerald'
  }`;

  $('openless-tbody').innerHTML = openLess.items
    .map((item) => {
      const valStr = typeof item.value === 'number' ? `${item.value}${item.unit}` : item.value;
      return `
        <tr>
          <td><strong>${item.label}</strong></td>
          <td class="mono">${valStr}</td>
          <td class="mono">${item.threshold}</td>
          <td>
            <span class="pill-badge ${item.error ? 'pill-red' : 'pill-emerald'}">
              ${item.error ? 'ERROR (1)' : 'PASS (0)'}
            </span>
          </td>
          <td>${item.note}</td>
        </tr>
      `;
    })
    .join('');
}

function precomputeBenchmarkSuite() {
  if (!state.demosData?.demos) return;
  for (const [id, demo] of Object.entries(state.demosData.demos)) {
    const ath = demo.athlete || {};
    const kin = computeBiomechanicalKinematics(demo.frames, {
      injuredSide: ath.injuredSide || 'left',
      cameraView: ath.cameraView || 'oblique-sagittal',
      slowMoFactor: ath.slowMoFactor ?? 1.0,
      filterCutoffHz: 6.0,
      useOneEuro: true,
      useBoneConstraint: true,
      icIndexOverride: Number.isInteger(demo.events?.icFrame) ? demo.events.icFrame : null,
    });
    const phys = computeAnalyticalFallback(kin, ath);
    const diag = evaluateInjuryMechanisms(kin, phys, ath);
    state.benchmarks[id] = { demo, kin, phys, diag };
  }
}

function renderBenchmarkTable() {
  const tbody = $('benchmark-tbody');
  if (!tbody || !state.demosData?.demos) return;

  const rows = Object.entries(state.demosData.demos).map(([id, demo]) => {
    const isCurrent = state.activeDemoId === id && state.sourceType === 'precomputed';
    const b = isCurrent && state.kinematics && state.diagnosis
      ? { demo, kin: state.kinematics, diag: state.diagnosis }
      : state.benchmarks[id];
    if (!b) return '';

    const s = b.kin.summary;
    const d = b.diag;
    const topKnee = Object.values(d.knee).sort((a, b2) => b2.score - a.score)[0];
    const topAnkle = Object.values(d.ankle).sort((a, b2) => b2.score - a.score)[0];

    return `
      <tr class="${isCurrent ? 'active-row' : ''}" data-bench-id="${id}">
        <td><strong>${demo.athlete?.name || id}</strong><br /><small>${demo.athlete?.injuredSide === 'left' ? 'Left' : 'Right'}</small></td>
        <td class="mono">${s.kneeFlexAtIc.toFixed(1)}&deg;</td>
        <td class="mono">${signedFixed(s.deltaValgusP2)}&deg; / ${signedFixed(s.deltaValgusP3)}&deg;</td>
        <td class="mono">${s.trunkInclinationAtIc >= 0 ? '+' : ''}${s.trunkInclinationAtIc.toFixed(1)}&deg; (${s.trunkInclinationAtIc > 0 ? 'URL' : 'LFL'})</td>
        <td>${s.heelStrikeAtIc ? 'Heel/Flat' : 'Toe-First'}</td>
        <td class="mono">${d.kinetics.estVgrfBw.toFixed(2)} BW</td>
        <td class="mono">${d.kinetics.estTfcKn.toFixed(2)} kN</td>
        <td class="mono">${d.kinetics.estKamNm.toFixed(1)} N&middot;m</td>
        <td><span class="mech-code">${topKnee.code}</span> ${topKnee.score}</td>
        <td><span class="mech-code">${topAnkle.code}</span> ${topAnkle.score}</td>
        <td><button class="btn btn-xs btn-primary" type="button">Load</button></td>
      </tr>
    `;
  });

  tbody.innerHTML = rows.join('');
  tbody.querySelectorAll('tr[data-bench-id]').forEach((tr) => {
    tr.addEventListener('click', () => loadPrecomputedDemo(tr.dataset.benchId, { switchToStudio: true }));
  });
}

// ============================================================================
// EXPORTS (CSV, JSON, PDF REPORT)
// ============================================================================

function triggerDownload(filename, content, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function exportCsv() {
  const k = state.kinematics;
  const p = state.physics;
  if (!k || !p) return;

  const headers = [
    'frame',
    't_video_s',
    't_real_s',
    't_rel_ic_ms',
    'knee_flex_inj_deg',
    'knee_valgus_inj_deg',
    'delta_valgus_ic_deg',
    'hip_flex_inj_deg',
    'ankle_df_inj_deg',
    'trunk_inclination_deg',
    'lateral_trunk_lean_deg',
    'com_bos_norm',
    'mujoco_vgrf_bw',
    'mujoco_tfc_kn',
    'mujoco_ext_kam_nm',
    'mujoco_ats_n',
    'mujoco_itr_nm',
    'mujoco_ankle_er_nm',
  ];

  const lines = [headers.join(',')];
  for (let i = 0; i < k.frames.length; i++) {
    const fr = k.frames[i];
    const tRelMs = k.tRelIcMs[i];
    const pIdx = findNearestIndex(p.tRelIcMs, tRelMs);
    lines.push(
      [
        fr.f,
        fr.t.toFixed(4),
        fr.tReal.toFixed(4),
        tRelMs.toFixed(1),
        fr.kneeFlexInj.toFixed(2),
        fr.kneeValgusInj.toFixed(2),
        fr.deltaValgusFromIc.toFixed(2),
        fr.hipFlexInj.toFixed(2),
        fr.ankleDfInj.toFixed(2),
        fr.trunkInclination.toFixed(2),
        fr.lateralTrunkLean.toFixed(2),
        fr.comBosNorm.toFixed(3),
        p.vGRF_BW[pIdx] ?? '',
        p.tfCompression_kN[pIdx] ?? '',
        p.extKAM_Nm[pIdx] ?? '',
        p.ats_N[pIdx] ?? '',
        p.itr_Nm[pIdx] ?? '',
        p.ankleErTorque_Nm[pIdx] ?? '',
      ].join(',')
    );
  }

  const stem = getExportFileStem();
  triggerDownload(`${stem}_kinematics_kinetics.csv`, lines.join('\n'), 'text/csv;charset=utf-8;');
}

function getExportFileStem() {
  const rawName = state.sourceFilename || state.activeDemoId || 'biomechanics_analysis';
  const noExt = String(rawName).replace(/\.[^/.]+$/, '');
  const clean = noExt.replace(/[^a-z0-9_-]+/gi, '_').replace(/^_+|_+$/g, '');
  return clean || 'biomechanics_analysis';
}

function pdfSafe(str) {
  return String(str ?? '')
    .replace(/→/g, '->')
    .replace(/←/g, '<-')
    .replace(/[–—]/g, '-')
    .replace(/≥/g, '>=')
    .replace(/≤/g, '<=')
    .replace(/Δ/g, 'd')
    .replace(/±/g, '+/-')
    .replace(/×/g, 'x')
    .replace(/·/g, '-')
    .replace(/[^\x20-\x7E\xB0\xB2]/g, ' ');
}

function captureChartOnWhite(canvasId) {
  const src = $(canvasId);
  if (!src || src.width < 10 || src.height < 10) return null;
  const off = document.createElement('canvas');
  off.width = src.width;
  off.height = src.height;
  const ctx = off.getContext('2d');
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, off.width, off.height);
  ctx.drawImage(src, 0, 0);
  return off.toDataURL('image/png');
}

async function seekVideoAndCapturePair(frameIdx) {
  const k = state.kinematics;
  const fr = k.frames[frameIdx];
  const video = $('studio-video');
  if (video && video.readyState >= 1 && Number.isFinite(fr?.t)) {
    const diff = Math.abs((video.currentTime || 0) - fr.t);
    if (diff > 0.008) {
      await new Promise((resolve) => {
        let done = false;
        const finish = () => {
          if (done) return;
          done = true;
          video.removeEventListener('seeked', finish);
          resolve();
        };
        video.addEventListener('seeked', finish, { once: true });
        try {
          video.currentTime = fr.t;
        } catch (_) {
          finish();
        }
        setTimeout(finish, 350);
      });
    }
  }
  renderStudioAtFrame(frameIdx);
  await new Promise((resolve) => requestAnimationFrame(() => resolve()));

  const canvas2d = $('pose-overlay-canvas');
  const img2d = canvas2d ? canvas2d.toDataURL('image/jpeg', 0.9) : null;
  let img3d = null;
  try {
    img3d = state.viewport3d?.captureSnapshotDataUrl?.() || null;
  } catch (_) {
    img3d = null;
  }
  const tRelMs = k.tRelIcMs[frameIdx] ?? 0;
  return {
    frameIdx,
    tReal: fr.tReal,
    tRelMs,
    kneeFlexInj: fr.kneeFlexInj,
    kneeValgusInj: fr.kneeValgusInj,
    trunkInclination: fr.trunkInclination,
    img2d,
    img3d,
  };
}

function exportJson() {
  if (!state.kinematics || !state.diagnosis || !state.physics) return;
  const payload = {
    exportedAt: new Date().toISOString(),
    sourceFilename: state.sourceFilename,
    caseTitle: state.activeTitle,
    solverEngine: state.physics.engine,
    config: state.kinematics.config,
    events: state.kinematics.events,
    gravityCheck: state.kinematics.gravityCheck,
    summary: state.kinematics.summary,
    diagnosis: state.diagnosis,
    physicsSeries: {
      tRelIcMs: state.physics.tRelIcMs,
      vGRF_BW: state.physics.vGRF_BW,
      tfCompression_kN: state.physics.tfCompression_kN,
      extKAM_Nm: state.physics.extKAM_Nm,
      ats_N: state.physics.ats_N,
      itr_Nm: state.physics.itr_Nm,
      ankleErTorque_Nm: state.physics.ankleErTorque_Nm,
    },
  };
  const stem = getExportFileStem();
  triggerDownload(`${stem}_analysis.json`, JSON.stringify(payload, null, 2), 'application/json');
}

async function exportPdfReport() {
  if (!window.jspdf?.jsPDF || !state.diagnosis || !state.kinematics || !state.physics) return;
  const btn = $('btn-export-pdf');
  const prevBtnText = btn?.textContent || 'Export PDF Report';
  if (btn) {
    btn.disabled = true;
    btn.textContent = 'Exporting PDF…';
  }

  const savedFrameIdx = state.currentFrameIdx;
  const wasPlaying = state.isPlaying;
  if (wasPlaying) stopPlayback();

  try {
    const { jsPDF } = window.jspdf;
    const doc = new jsPDF({ unit: 'mm', format: 'a4' });
    const d = state.diagnosis;
    const k = state.kinematics;
    const s = k.summary;
    const stem = getExportFileStem();
    const n = k.frames.length;
    const fs = k.config.fsVideo || 30;

    // Ensure Chart.js canvases are freshly rendered before screenshot capture
    updateStudioCharts();
    renderDiagnosticsTab();

    // Capture 3 key frames (Pre-IC Approach, P1 Initial Contact, Peak Flexion / Collapse)
    const preIdx = Math.max(0, k.events.icIdx - Math.max(3, Math.round(0.16 * fs)));
    const icIdx = k.events.icIdx;
    const postIdx =
      Math.abs(k.events.collapseIdx - icIdx) >= 2
        ? k.events.collapseIdx
        : k.events.peakFlexIdx ?? Math.min(n - 1, icIdx + Math.round(0.20 * fs));
    const keySpec = [
      { label: 'P0 Pre-IC Approach', idx: preIdx },
      { label: 'P1 Initial Contact (0 ms)', idx: icIdx },
      { label: 'P2/P3 Peak Flexion / Collapse', idx: postIdx },
    ];
    const keyCaptures = [];
    for (const ks of keySpec) {
      const cap = await seekVideoAndCapturePair(ks.idx);
      keyCaptures.push({ ...cap, label: ks.label });
    }

    // -----------------------------------------------------------------------
    // PAGE 1: Executive Verdict, Subject Configuration & Ranked Mechanisms
    // -----------------------------------------------------------------------
    doc.setFillColor(15, 23, 42);
    doc.rect(0, 0, 210, 29, 'F');
    doc.setTextColor(255, 255, 255);
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(13.5);
    doc.text('Single-Camera Pose & MuJoCo Injury Biomechanics Report', 14, 11.5);
    doc.setFont('helvetica', 'normal');
    doc.setFontSize(9);
    doc.text(pdfSafe('Lawrence Technological University - Experimental Biomechanics Laboratory (LTU EBL)'), 14, 18);
    doc.text(
      pdfSafe(`File: ${state.sourceFilename || stem} | Case: ${state.activeTitle} | Solver: ${state.physics.engine}`),
      14,
      24
    );

    let y = 36;
    doc.setTextColor(15, 23, 42);
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(11);
    doc.text(
      pdfSafe(`Landing Assessment: ${d.landingRisk?.label || d.primaryMechanism.name}`),
      14,
      y
    );
    y += 5.2;
    doc.setFontSize(10);
    doc.text(
      pdfSafe(`Top Ranked Mechanism: ${d.primaryMechanism.code} - ${d.primaryMechanism.name} (${d.primaryMechanism.score}/100)`),
      14,
      y
    );
    y += 5;
    doc.setFont('helvetica', 'normal');
    doc.setFontSize(8.8);
    const verdictLines = doc.splitTextToSize(
      pdfSafe(`${d.landingRisk?.summary || ''} | Timing: ${d.knee.K3.valgusTimingPhase} | ${k.gravityCheck.note}`),
      182
    );
    doc.text(verdictLines, 14, y);
    y += verdictLines.length * 4.2 + 3.5;

    // Subject & Parameters
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(10.2);
    doc.text('1. Subject, Surface & Morphology Configuration', 14, y);
    y += 4.8;
    doc.setFont('helvetica', 'normal');
    doc.setFontSize(8.8);
    doc.text(
      pdfSafe(
        `Mass: ${d.params.massKg} kg | Height: ${d.params.heightM} m | Side: ${d.params.injuredSide.toUpperCase()} (${s.isBilateralLanding ? 'Bilateral' : 'Single-Leg'}) | Surface: ${d.params.surface.label}`
      ),
      14,
      y
    );
    y += 4.3;
    doc.text(
      pdfSafe(
        `Footwear/Constraint: ${d.params.stiffNmDeg} N*m/deg | PTS: ${d.anatomy.ptsDeg}° | MTD: ${d.anatomy.mtdMm} mm | ACL CSA: ${d.anatomy.aclCsaMm2} mm² (${d.anatomy.compositeMultiplier.toFixed(2)}x)`
      ),
      14,
      y
    );
    y += 6.2;

    // Key Kinematics & Kinetics
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(10.2);
    doc.text('2. Quantitative Kinematics & MuJoCo Kinetics', 14, y);
    y += 4.8;
    doc.setFont('helvetica', 'normal');
    doc.setFontSize(8.8);
    doc.text(
      pdfSafe(
        `IC Flex: ${s.kneeFlexAtIc.toFixed(1)}° -> Max Flex: ${s.maxKneeFlexPost.toFixed(1)}° (ROM d${s.kneeFlexDispTotal.toFixed(1)}°) | Valgus IC: ${s.kneeValgusAtIc.toFixed(1)}° | dP2: ${signedFixed(s.deltaValgusP2)}° | dP3: ${signedFixed(s.deltaValgusP3)}°`
      ),
      14,
      y
    );
    y += 4.3;
    doc.text(
      pdfSafe(
        `Trunk IC: ${s.trunkInclinationAtIc.toFixed(1)}° (${s.trunkInclinationAtIc > 0 ? 'URL' : 'LFL'}) | Strike: ${s.heelStrikeAtIc ? 'Heel/Flatfoot' : 'Toe-First'} | COM_BOS/L_fem: ${s.comBosNormAtIc.toFixed(2)}`
      ),
      14,
      y
    );
    y += 4.3;
    doc.text(
      pdfSafe(
        `Peak vGRF: ${d.kinetics.estVgrfBw.toFixed(2)} BW | TFC: ${d.kinetics.estTfcKn.toFixed(2)} kN | Ext KAM: ${d.kinetics.estKamNm.toFixed(1)} N*m | ITR: ${d.kinetics.estItrNm.toFixed(1)} N*m | Ankle ER: ${d.kinetics.estAnkleTorqueNm.toFixed(1)} N*m`
      ),
      14,
      y
    );
    y += 6.2;

    // Ranked Mechanisms
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(10.2);
    doc.text('3. Ranked Knee (K1-K5) & Ankle (A1-A3) Mechanisms', 14, y);
    y += 4.8;
    doc.setFontSize(8.4);
    for (const m of d.rankedMechanisms) {
      if (y > 266) {
        doc.addPage();
        y = 18;
      }
      doc.setFont('helvetica', 'bold');
      doc.text(pdfSafe(`${m.code} (${m.score}/100) - ${m.name}`), 14, y);
      y += 3.8;
      doc.setFont('helvetica', 'normal');
      if (m.rationales[0]) {
        const rLines = doc.splitTextToSize(pdfSafe(`* ${m.rationales[0]}`), 178);
        doc.text(rLines, 17, y);
        y += rLines.length * 3.7 + 1.4;
      }
    }
    y += 3.5;

    if (y > 246) {
      doc.addPage();
      y = 18;
    }
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(10.2);
    doc.text('4. 6-Zone Tibial Plateau PTOA Risk & OpenLESS Screening', 14, y);
    y += 4.8;
    doc.setFont('helvetica', 'normal');
    doc.setFontSize(8.4);
    const zEntries = Object.entries(d.ptoa.zones)
      .map(([kZ, vZ]) => `${kZ}: ${vZ.pressureMpa} MPa`)
      .join(' | ');
    doc.text(pdfSafe(zEntries), 14, y);
    y += 4.3;
    const mriLines = doc.splitTextToSize(pdfSafe(`MRI Bone Bruise Match: ${d.ptoa.mriBoneBruiseMatch}`), 182);
    doc.text(mriLines, 14, y);
    y += mriLines.length * 3.8 + 2.5;
    doc.text(
      pdfSafe(`OpenLESS 7-Item Score: ${d.openLess.errorCount} / ${d.openLess.totalItems} Errors (${d.openLess.overallRisk})`),
      14,
      y
    );

    // -----------------------------------------------------------------------
    // PAGE 2: Synchronized Key Video Frames & 3D MuJoCo Biomechanical Twin
    // -----------------------------------------------------------------------
    doc.addPage();
    doc.setFillColor(15, 23, 42);
    doc.rect(0, 0, 210, 20, 'F');
    doc.setTextColor(255, 255, 255);
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(12);
    doc.text(pdfSafe(`Key Biomechanical Video Frames & 3D MuJoCo Twin - ${stem}`), 14, 13);

    let yP2 = 26;
    doc.setTextColor(15, 23, 42);
    for (const cap of keyCaptures) {
      doc.setFont('helvetica', 'bold');
      doc.setFontSize(9.8);
      doc.text(
        pdfSafe(
          `${cap.label} | Frame #${cap.frameIdx} (t = ${cap.tReal.toFixed(3)} s, ${cap.tRelMs >= 0 ? '+' : ''}${cap.tRelMs.toFixed(0)} ms rel. IC)`
        ),
        14,
        yP2
      );
      doc.setFont('helvetica', 'normal');
      doc.setFontSize(8.4);
      doc.text(
        pdfSafe(
          `Knee Flex: ${cap.kneeFlexInj.toFixed(1)}° | Knee Valgus: ${cap.kneeValgusInj.toFixed(1)}° | Trunk: ${cap.trunkInclination.toFixed(1)}°`
        ),
        14,
        yP2 + 4.3
      );

      const imgTop = yP2 + 6.5;
      if (cap.img2d) {
        doc.addImage(cap.img2d, 'JPEG', 14, imgTop, 88, 52);
      }
      if (cap.img3d) {
        doc.addImage(cap.img3d, 'PNG', 108, imgTop, 88, 52);
      }
      doc.setFontSize(7.6);
      doc.setTextColor(71, 85, 105);
      doc.text('2D Monocular Pose Frame', 14, imgTop + 55.5);
      doc.text('Synchronized 3D MuJoCo Biomechanical Twin', 108, imgTop + 55.5);
      doc.setTextColor(15, 23, 42);

      yP2 += 82;
    }

    // -----------------------------------------------------------------------
    // PAGE 3: Time-Series Kinematics, MuJoCo Kinetics & Stiffness Sweep Graphs
    // -----------------------------------------------------------------------
    doc.addPage();
    doc.setFillColor(15, 23, 42);
    doc.rect(0, 0, 210, 20, 'F');
    doc.setTextColor(255, 255, 255);
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(12);
    doc.text(pdfSafe(`Synchronized Biomechanical Curves & Parametric Transfer - ${stem}`), 14, 13);

    const chartSpecs = [
      { id: 'chart-kinematics', title: 'A. Joint Kinematics Time-Series (ISB / Grood & Suntay)', h: 66 },
      { id: 'chart-kinetics', title: 'B. MuJoCo 500 Hz Joint Kinetics & Meyer Lab Thresholds', h: 66 },
      { id: 'chart-button-sweep', title: 'C. Button et al. (2013) Footwear Stiffness Transfer Curve', h: 62 },
    ];

    let yP3 = 27;
    doc.setTextColor(15, 23, 42);
    for (const cs of chartSpecs) {
      doc.setFont('helvetica', 'bold');
      doc.setFontSize(9.5);
      doc.text(pdfSafe(cs.title), 14, yP3);
      const dataUrl = captureChartOnWhite(cs.id);
      if (dataUrl) {
        doc.addImage(dataUrl, 'PNG', 14, yP3 + 2.5, 182, cs.h);
      }
      yP3 += cs.h + 12;
    }

    doc.save(`LTU_EBL_Report_${stem}.pdf`);
  } finally {
    seekToFrame(savedFrameIdx);
    if (btn) {
      btn.disabled = false;
      btn.textContent = prevBtnText;
    }
  }
}

// ============================================================================
// INITIALIZATION & EVENT WIRING
// ============================================================================

function refreshDiagnosisImmediate() {
  if (!state.kinematics || !state.physics || state.isExtracting) return;
  const cfg = readConfigFromUI();
  const diagnosis = evaluateInjuryMechanisms(state.kinematics, state.physics, cfg);
  state.diagnosis = diagnosis;
  const primary = diagnosis.primaryMechanism;
  $('header-active-case-badge').textContent = `${state.activeTitle.split('—')[0].trim()} · ${primary.code} (${primary.score})`;
  updateKpiStrip();
  renderDiagnosticsTab();
  renderBenchmarkTable();
}

function populateShoePresetPills() {
  const container = $('shoe-preset-pills');
  if (!container) return;
  container.innerHTML = Object.values(SHOE_STIFFNESS_PRESETS)
    .map(
      (pr) =>
        `<button class="preset-pill" data-stiff="${pr.stiffNmDeg}" type="button" title="${pr.label}">${pr.label}</button>`
    )
    .join('');

  container.querySelectorAll('.preset-pill').forEach((btn) => {
    btn.addEventListener('click', () => {
      $('cfg-shoe-stiff').value = btn.dataset.stiff;
      syncSliderLabels();
      recomputePipeline({ jumpToIc: false });
    });
  });
}

function wireEvents() {
  // Tab switches
  document.querySelectorAll('.tab-btn').forEach((btn) => {
    btn.addEventListener('click', () => switchTab(btn.dataset.tab));
  });

  // Config sliders & live readouts (instant diagnosis preview on input, full MuJoCo recompute on change)
  ['cfg-filter-cutoff', 'cfg-slowmo'].forEach((id) => {
    $(id)?.addEventListener('input', syncSliderLabels);
    $(id)?.addEventListener('change', () => recomputePipeline({ jumpToIc: false }));
  });
  ['cfg-shoe-stiff', 'cfg-pts', 'cfg-mtd', 'cfg-acl-csa'].forEach((id) => {
    $(id)?.addEventListener('input', () => {
      syncSliderLabels();
      refreshDiagnosisImmediate();
    });
    $(id)?.addEventListener('change', () => recomputePipeline({ jumpToIc: false }));
  });
  ['cfg-surface', 'cfg-injured-side', 'cfg-camera-view', 'cfg-pre-everted', 'cfg-direct-contact'].forEach((id) => {
    $(id)?.addEventListener('change', () => recomputePipeline({ jumpToIc: false }));
  });

  // Apply suggested slow-mo button
  $('btn-apply-suggested-slowmo')?.addEventListener('click', () => {
    const sug = parseFloat($('btn-apply-suggested-slowmo').dataset.suggested);
    if (Number.isFinite(sug)) {
      $('cfg-slowmo').value = sug;
      syncSliderLabels();
      recomputePipeline({ jumpToIc: false });
    }
  });

  // Video Dropzone + File Input
  const dropzone = $('video-dropzone');
  const fileInput = $('video-upload-input');
  const handleFile = async (file) => {
    if (!file) return;
    stopPlayback();
    if (state.uploadedObjectUrl) URL.revokeObjectURL(state.uploadedObjectUrl);
    state.uploadedObjectUrl = URL.createObjectURL(file);
    state.activeDemoId = 'upload';
    state.activeTitle = `Uploaded Video — ${file.name}`;
    state.activeSubtitle = 'User-uploaded monocular clip';
    state.sourceType = 'upload';
    state.sourceFilename = file.name;
    state.targetNormPt = null;
    state.icIndexOverride = null;
    updateTargetLockReadout();
    renderDemoCards();

    setProgress(5, `Loaded "${file.name}". Click the athlete on the preview if needed, then press Extract Pose & Run Physics.`);
    await setVideoSource(state.uploadedObjectUrl, file.name);
  };

  dropzone?.addEventListener('click', () => fileInput?.click());
  dropzone?.addEventListener('keydown', (e) => {
    if (e.key === 'Enter' || e.key === ' ') {
      e.preventDefault();
      fileInput?.click();
    }
  });
  dropzone?.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropzone.classList.add('dragover');
  });
  dropzone?.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
  dropzone?.addEventListener('drop', (e) => {
    e.preventDefault();
    dropzone.classList.remove('dragover');
    const file = e.dataTransfer?.files?.[0];
    if (file) handleFile(file);
  });
  fileInput?.addEventListener('change', (e) => {
    const file = e.target?.files?.[0];
    if (file) handleFile(file);
  });

  // Click preview canvas to lock targetNormPt
  $('upload-preview-canvas')?.addEventListener('click', (e) => {
    const canvas = $('upload-preview-canvas');
    const rect = canvas.getBoundingClientRect();
    const x = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const y = Math.max(0, Math.min(1, (e.clientY - rect.top) / rect.height));
    state.targetNormPt = { x, y };
    updateTargetLockReadout();
    renderUploadPreviewCanvas();
  });

  $('btn-clear-lock')?.addEventListener('click', () => {
    state.targetNormPt = null;
    updateTargetLockReadout();
    renderUploadPreviewCanvas();
  });

  // Main pipeline actions
  $('btn-extract-run')?.addEventListener('click', () => extractAndSimulateCurrentVideo({ switchToStudio: true }));
  $('btn-recompute-params')?.addEventListener('click', () => recomputePipeline({ jumpToIc: false }));

  // Studio playback controls
  $('btn-play-pause')?.addEventListener('click', togglePlayback);
  $('btn-step-prev')?.addEventListener('click', () => {
    stopPlayback();
    seekToFrame(state.currentFrameIdx - 1);
  });
  $('btn-step-next')?.addEventListener('click', () => {
    stopPlayback();
    seekToFrame(state.currentFrameIdx + 1);
  });

  document.querySelectorAll('.btn-speed').forEach((btn) => {
    btn.addEventListener('click', () => {
      state.playbackSpeed = parseFloat(btn.dataset.speed) || 0.25;
      document.querySelectorAll('.btn-speed').forEach((b) => b.classList.toggle('active', b === btn));
      const video = $('studio-video');
      if (video && state.isPlaying) {
        try {
          video.playbackRate = state.playbackSpeed;
        } catch (_) {
          // Ignore
        }
      }
    });
  });

  $('frame-scrubber')?.addEventListener('input', (e) => {
    stopPlayback();
    seekToFrame(parseInt(e.target.value, 10) || 0);
  });

  // Manual IC Frame Override & Jump IC
  $('btn-jump-ic')?.addEventListener('click', () => {
    if (!state.kinematics) return;
    stopPlayback();
    seekToFrame(state.kinematics.events.icIdx);
  });
  $('btn-ic-minus')?.addEventListener('click', () => {
    if (!state.kinematics) return;
    const cur = state.icIndexOverride ?? state.kinematics.events.icIdx;
    state.icIndexOverride = Math.max(0, cur - 1);
    recomputePipeline({ jumpToIc: false });
  });
  $('btn-ic-plus')?.addEventListener('click', () => {
    if (!state.kinematics) return;
    const cur = state.icIndexOverride ?? state.kinematics.events.icIdx;
    state.icIndexOverride = Math.min(state.kinematics.frames.length - 1, cur + 1);
    recomputePipeline({ jumpToIc: false });
  });
  $('btn-ic-auto')?.addEventListener('click', () => {
    state.icIndexOverride = null;
    recomputePipeline({ jumpToIc: false });
  });

  // 2D Pose Overlay mode & ROI toggle
  $('pose-overlay-mode')?.addEventListener('change', (e) => {
    state.overlayMode = e.target.value || 'window';
    renderStudioAtFrame(state.currentFrameIdx);
  });
  $('ov-roi-box')?.addEventListener('change', (e) => {
    state.showRoiBox = Boolean(e.target.checked);
    renderStudioAtFrame(state.currentFrameIdx);
  });

  // Keyboard shortcuts for Studio (Space = Play/Pause, Left/Right = Step +-1, I = Jump IC)
  window.addEventListener('keydown', (e) => {
    const studioActive = $('tab-studio')?.classList.contains('active');
    if (!studioActive) return;
    const tag = document.activeElement?.tagName;
    if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA' || tag === 'BUTTON') return;
    if (e.code === 'Space') {
      e.preventDefault();
      togglePlayback();
    } else if (e.code === 'ArrowLeft') {
      e.preventDefault();
      stopPlayback();
      seekToFrame(state.currentFrameIdx - 1);
    } else if (e.code === 'ArrowRight') {
      e.preventDefault();
      stopPlayback();
      seekToFrame(state.currentFrameIdx + 1);
    } else if (e.code === 'KeyI') {
      e.preventDefault();
      if (state.kinematics) {
        stopPlayback();
        seekToFrame(state.kinematics.events.icIdx);
      }
    }
  });

  // 3D Viewport camera presets & overlay toggles
  document.querySelectorAll('.btn-preset').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.btn-preset').forEach((b) => b.classList.toggle('active', b === btn));
      state.viewport3d?.setCameraPreset(btn.dataset.preset);
    });
  });

  const sync3dOverlays = () => {
    state.viewport3d?.setOverlayVisibility({
      grf: $('ov-grf').checked,
      bos: $('ov-bos').checked,
      trail: $('ov-trail').checked,
      stress: $('ov-stress').checked,
    });
    renderStudioAtFrame(state.currentFrameIdx);
  };
  ['ov-grf', 'ov-bos', 'ov-trail', 'ov-stress'].forEach((id) => $(id)?.addEventListener('change', sync3dOverlays));
  $('btn-reset-trail')?.addEventListener('click', () => state.viewport3d?.resetTrail());

  // Exports
  $('btn-export-csv')?.addEventListener('click', exportCsv);
  $('btn-export-json')?.addEventListener('click', exportJson);
  $('btn-export-pdf')?.addEventListener('click', exportPdfReport);
}

async function bootstrap() {
  populateShoePresetPills();
  syncSliderLabels();
  wireEvents();

  // Initialize Three.js 3D viewport safely
  try {
    state.viewport3d = new Viewport3D($('three-viewport'));
  } catch (err) {
    console.warn('[Viewport3D] Init warning:', err);
  }

  // Load precomputed celebration benchmarks
  try {
    const resp = await fetch('data/demo_celebrations.json');
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    state.demosData = await resp.json();
    precomputeBenchmarkSuite();
    renderDemoCards();
    await loadPrecomputedDemo('tulloch', { switchToStudio: false });
  } catch (err) {
    console.error('[bootstrap] Failed loading demo_celebrations.json:', err);
    setProgress(0, `Demo load error: ${err.message}`);
  }

  // Render KaTeX formulas once deferred scripts finish
  if (document.readyState === 'complete') {
    renderLiteratureMath();
  } else {
    window.addEventListener('load', renderLiteratureMath, { once: true });
  }
}

bootstrap();
