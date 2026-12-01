/**
 * @fileoverview Monocular 2D/3D Biomechanical Pose Pipeline (`pose-pipeline.js`)
 *
 * Implements MediaPipe PoseLandmarker (`@mediapipe/tasks-vision@0.10.14`) video
 * extraction with persistent ROI tracking, visibility gating, One-Euro + zero-phase
 * 4th-order Butterworth filtering, median segment-length invariance projection,
 * and Unified ISB / Grood & Suntay coordinate transformations per `MASTER_SPECS.md`.
 *
 * Zero external dependencies aside from ES CDN import of `@mediapipe/tasks-vision`.
 */

const MEDIAPIPE_ESM_URL = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/+esm';
const MEDIAPIPE_WASM_URL = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm';

/**
 * MediaPipe Pose 33-keypoint subset indices required for lower-extremity & trunk biomechanics
 * (exceeds COCO-17 by including heel and foot_index for ankle DF/PF, heel strike, and foot rotation).
 */
export const SELECTED_MP_INDICES = [0, 11, 12, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32];

/**
 * Human-readable names corresponding 1:1 to `SELECTED_MP_INDICES`.
 */
export const LANDMARK_NAMES = [
  'nose',
  'l_shoulder',
  'r_shoulder',
  'l_hip',
  'r_hip',
  'l_knee',
  'r_knee',
  'l_ankle',
  'r_ankle',
  'l_heel',
  'r_heel',
  'l_foot_index',
  'r_foot_index',
];

const LM_IDX = Object.freeze(
  LANDMARK_NAMES.reduce((acc, name, idx) => {
    acc[name] = idx;
    return acc;
  }, /** @type {Record<string, number>} */ ({}))
);

const RAD_TO_DEG = 180 / Math.PI;
const GRAVITY_MPS2 = 9.80665;
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

/** @type {Map<string, Promise<any>>} */
const landmarkerPromiseCache = new Map();

/** Monotonically increasing timestamp base across detectForVideo runs in the same session. */
let globalVideoTimestampCursorMs = 0;

/**
 * Adaptive 1-Euro Filter (Casiez et al., 2012) for low-latency jitter suppression
 * while preserving rapid deceleration transients around Initial Contact (P1–P2).
 */
export class OneEuroFilter {
  /**
   * @param {number} [freq=30] Nominal sampling frequency (Hz).
   * @param {number} [minCutoff=1.2] Minimum cutoff frequency (Hz) at low speed.
   * @param {number} [beta=0.05] Speed coefficient governing cutoff increase during fast motion.
   * @param {number} [dCutoff=1.0] Cutoff frequency (Hz) for derivative low-pass filter.
   */
  constructor(freq = 30, minCutoff = 1.2, beta = 0.05, dCutoff = 1.0) {
    this.freq = freq > 0 ? freq : 30;
    this.minCutoff = minCutoff > 0 ? minCutoff : 1.2;
    this.beta = beta >= 0 ? beta : 0.05;
    this.dCutoff = dCutoff > 0 ? dCutoff : 1.0;
    this.tPrev = null;
    this.xPrev = null;
    this.dxPrev = 0;
  }

  /**
   * Compute exponential smoothing factor alpha from cutoff frequency and sample interval.
   * @param {number} cutoff
   * @param {number} dt
   * @returns {number}
   */
  _alpha(cutoff, dt) {
    const tau = 1.0 / (2.0 * Math.PI * Math.max(1e-6, cutoff));
    return 1.0 / (1.0 + tau / Math.max(1e-6, dt));
  }

  /**
   * Filter a single scalar sample `x` at timestamp `tSec` (seconds).
   * @param {number} x
   * @param {number} tSec
   * @returns {number}
   */
  filter(x, tSec) {
    if (!Number.isFinite(x)) {
      return this.xPrev !== null ? this.xPrev : x;
    }
    if (this.tPrev === null || this.xPrev === null) {
      this.tPrev = Number.isFinite(tSec) ? tSec : 0;
      this.xPrev = x;
      this.dxPrev = 0;
      return x;
    }

    const rawDt = Number.isFinite(tSec) ? tSec - this.tPrev : 0;
    const dt = rawDt > 1e-6 ? rawDt : 1.0 / this.freq;
    const dx = (x - this.xPrev) / dt;
    const aD = this._alpha(this.dCutoff, dt);
    const edx = aD * dx + (1.0 - aD) * this.dxPrev;
    const cutoff = this.minCutoff + this.beta * Math.abs(edx);
    const aX = this._alpha(cutoff, dt);
    const xHat = aX * x + (1.0 - aX) * this.xPrev;

    this.tPrev = Number.isFinite(tSec) ? tSec : this.tPrev + dt;
    this.xPrev = xHat;
    this.dxPrev = edx;
    return xHat;
  }
}

/**
 * Apply a 2nd-order Butterworth IIR filter forward and backward (4th-order zero-phase)
 * with odd-symmetry reflection padding to eliminate boundary transients.
 *
 * @param {number[]} arr Input signal array.
 * @param {number} fs Sampling frequency (Hz).
 * @param {number} [fc=6.0] Low-pass cutoff frequency (Hz).
 * @returns {number[]} Zero-phase filtered signal of the same length.
 */
export function butterworthZeroPhase(arr, fs, fc = 6.0) {
  if (!Array.isArray(arr) || arr.length === 0) return [];
  const n = arr.length;
  if (n < 4 || !Number.isFinite(fs) || fs <= 0 || !Number.isFinite(fc) || fc <= 0) {
    return arr.slice();
  }

  // Clamp cutoff safely below Nyquist frequency
  const fcClamped = Math.min(fc, 0.45 * fs);
  if (fcClamped <= 0) return arr.slice();

  // Fill any residual non-finite samples locally so IIR never diverges
  const clean = new Array(n);
  let lastValid = arr.find((v) => Number.isFinite(v));
  if (lastValid === undefined) return arr.slice();
  for (let i = 0; i < n; i++) {
    if (Number.isFinite(arr[i])) {
      clean[i] = arr[i];
      lastValid = arr[i];
    } else {
      clean[i] = lastValid;
    }
  }

  // Bilinear transform coefficients for 2nd-order Butterworth low-pass
  const ita = 1.0 / Math.tan((Math.PI * fcClamped) / fs);
  const q = Math.SQRT2;
  const c = 1.0 + q * ita + ita * ita;
  const b0 = 1.0 / c;
  const b1 = 2.0 * b0;
  const b2 = b0;
  const a1 = (2.0 * (1.0 - ita * ita)) / c;
  const a2 = (1.0 - q * ita + ita * ita) / c;

  // Reflection padding (odd-symmetric point reflection around endpoints)
  const padLen = Math.min(n - 1, Math.max(6, Math.round((3 * fs) / fcClamped)));
  const totalLen = n + 2 * padLen;
  const padded = new Array(totalLen);

  for (let i = 0; i < padLen; i++) {
    padded[i] = 2 * clean[0] - clean[padLen - i];
  }
  for (let i = 0; i < n; i++) {
    padded[padLen + i] = clean[i];
  }
  for (let i = 0; i < padLen; i++) {
    padded[padLen + n + i] = 2 * clean[n - 1] - clean[n - 2 - i];
  }

  const runIir = (input) => {
    const m = input.length;
    const out = new Array(m);
    let x1 = input[0];
    let x2 = input[0];
    let y1 = input[0];
    let y2 = input[0];
    for (let i = 0; i < m; i++) {
      const x0 = input[i];
      const y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
      out[i] = y0;
      x2 = x1;
      x1 = x0;
      y2 = y1;
      y1 = y0;
    }
    return out;
  };

  // Forward pass -> reverse -> backward pass -> reverse -> unpad
  const fwd = runIir(padded);
  fwd.reverse();
  const bwd = runIir(fwd);
  bwd.reverse();

  return bwd.slice(padLen, padLen + n);
}

/**
 * Initialize and cache a MediaPipe `PoseLandmarker` instance configured for VIDEO mode.
 * Attempts `GPU` delegate first and automatically falls back to `CPU`.
 *
 * @param {'lite'|'full'|'heavy'} [variant='heavy'] Model variant.
 * @returns {Promise<any>} Cached `PoseLandmarker` instance.
 */
export async function initPoseLandmarker(variant = 'heavy') {
  const safeVariant = ['lite', 'full', 'heavy'].includes(variant) ? variant : 'heavy';
  if (landmarkerPromiseCache.has(safeVariant)) {
    return landmarkerPromiseCache.get(safeVariant);
  }

  const loaderPromise = (async () => {
    const visionModule = await import(MEDIAPIPE_ESM_URL);
    const { PoseLandmarker, FilesetResolver } = visionModule;
    const filesetResolver = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM_URL);
    const modelAssetPath = `https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_${safeVariant}/float16/1/pose_landmarker_${safeVariant}.task`;

    const baseOptions = {
      modelAssetPath,
    };

    try {
      return await PoseLandmarker.createFromOptions(filesetResolver, {
        baseOptions: { ...baseOptions, delegate: 'GPU' },
        runningMode: 'VIDEO',
        numPoses: 4,
        minPoseDetectionConfidence: 0.4,
        minPosePresenceConfidence: 0.4,
        minTrackingConfidence: 0.4,
      });
    } catch (_gpuErr) {
      return await PoseLandmarker.createFromOptions(filesetResolver, {
        baseOptions: { ...baseOptions, delegate: 'CPU' },
        runningMode: 'VIDEO',
        numPoses: 4,
        minPoseDetectionConfidence: 0.4,
        minPosePresenceConfidence: 0.4,
        minTrackingConfidence: 0.4,
      });
    }
  })();

  landmarkerPromiseCache.set(safeVariant, loaderPromise);
  try {
    return await loaderPromise;
  } catch (err) {
    landmarkerPromiseCache.delete(safeVariant);
    throw err;
  }
}

/**
 * Wait for a video element to finish seeking to `targetTimeSec`.
 * @param {HTMLVideoElement} videoEl
 * @param {number} targetTimeSec
 * @returns {Promise<void>}
 */
function seekVideoFrame(videoEl, targetTimeSec) {
  return new Promise((resolve, reject) => {
    const clampedTime = Math.max(0, Math.min(targetTimeSec, Math.max(0, (videoEl.duration || 0) - 0.001)));
    if (Math.abs(videoEl.currentTime - clampedTime) < 1e-4 && videoEl.readyState >= 2) {
      resolve();
      return;
    }

    let settled = false;
    const cleanup = () => {
      videoEl.removeEventListener('seeked', onSeeked);
      videoEl.removeEventListener('error', onError);
      clearTimeout(timerId);
    };
    const onSeeked = () => {
      if (settled) return;
      settled = true;
      cleanup();
      resolve();
    };
    const onError = () => {
      if (settled) return;
      settled = true;
      cleanup();
      reject(new Error(`Video seek failed at t=${clampedTime.toFixed(3)}s`));
    };
    const timerId = setTimeout(() => {
      if (settled) return;
      settled = true;
      cleanup();
      resolve();
    }, 3000);

    videoEl.addEventListener('seeked', onSeeked, { once: true });
    videoEl.addEventListener('error', onError, { once: true });
    videoEl.currentTime = clampedTime;
  });
}

/**
 * Ensure video metadata is loaded so `duration`, `videoWidth`, and `videoHeight` are readable.
 * @param {HTMLVideoElement} videoEl
 * @returns {Promise<void>}
 */
function ensureVideoMetadata(videoEl) {
  if (videoEl.readyState >= 1 && Number.isFinite(videoEl.duration) && videoEl.videoWidth > 0) {
    return Promise.resolve();
  }
  return new Promise((resolve, reject) => {
    const onMeta = () => {
      cleanup();
      resolve();
    };
    const onErr = () => {
      cleanup();
      reject(new Error('Failed to load video metadata'));
    };
    const cleanup = () => {
      videoEl.removeEventListener('loadedmetadata', onMeta);
      videoEl.removeEventListener('error', onErr);
    };
    videoEl.addEventListener('loadedmetadata', onMeta, { once: true });
    videoEl.addEventListener('error', onErr, { once: true });
  });
}

/**
 * Compute centroid and normalized bounding box of a detected MediaPipe pose.
 * @param {Array<{x: number, y: number, z?: number, visibility?: number}>} poseLandmarks
 * @param {[number, number, number, number]} [roi=[0,0,1,1]] Full-frame normalized `[x1, y1, x2, y2]` of the crop.
 * @returns {{ centroid: {x: number, y: number}, bbox: [number, number, number, number], lm2d: number[][] }}
 */
function mapPoseToFullFrame(poseLandmarks, roi = [0, 0, 1, 1]) {
  const [rx1, ry1, rx2, ry2] = roi;
  const rw = rx2 - rx1;
  const rh = ry2 - ry1;

  let minX = 1;
  let minY = 1;
  let maxX = 0;
  let maxY = 0;
  let sumX = 0;
  let sumY = 0;
  let count = 0;

  const lm2d = SELECTED_MP_INDICES.map((mpIdx) => {
    const pt = poseLandmarks[mpIdx] || { x: 0, y: 0, visibility: 0 };
    const fx = Math.max(0, Math.min(1, rx1 + pt.x * rw));
    const fy = Math.max(0, Math.min(1, ry1 + pt.y * rh));
    const vis = Number.isFinite(pt.visibility) ? pt.visibility : 1.0;

    if (vis >= 0.25) {
      if (fx < minX) minX = fx;
      if (fy < minY) minY = fy;
      if (fx > maxX) maxX = fx;
      if (fy > maxY) maxY = fy;
      sumX += fx;
      sumY += fy;
      count++;
    }
    return [fx, fy, vis];
  });

  // Fallback centroid from hips/shoulders if visibility was universally low
  if (count === 0) {
    for (const row of lm2d) {
      sumX += row[0];
      sumY += row[1];
      if (row[0] < minX) minX = row[0];
      if (row[1] < minY) minY = row[1];
      if (row[0] > maxX) maxX = row[0];
      if (row[1] > maxY) maxY = row[1];
    }
    count = lm2d.length;
  }

  return {
    centroid: { x: sumX / count, y: sumY / count },
    bbox: [minX, minY, maxX, maxY],
    lm2d,
  };
}

/**
 * Extract 13-keypoint 2D & 3D poses deterministically across a video element.
 *
 * When `options.targetNormPt` is supplied, maintains a smoothed padded crop ROI centered
 * on the tracked athlete across frames, falling back to full-frame detection if lost.
 * When `options.targetNormPt` is `null`, evaluates the full frame and selects the pose
 * closest to image center `(0.5, 0.5)`.
 *
 * Always resets `videoEl.currentTime = 0` upon completion or failure.
 *
 * @param {HTMLVideoElement} videoEl
 * @param {Object} [options]
 * @param {{x: number, y: number}|null} [options.targetNormPt=null]
 * @param {number} [options.sampleFps=30]
 * @param {'lite'|'full'|'heavy'} [options.modelVariant='heavy']
 * @param {number} [options.filterCutoffHz=6.0]
 * @param {number} [options.smoothBeta=0.05]
 * @param {(info: {frameIndex: number, totalFrames: number, t: number, progress: number, detected: boolean, bbox: number[]|null}) => void} [onProgress]
 * @returns {Promise<Array<{f: number, t: number, bbox: [number, number, number, number]|null, lm2d: number[][]|null, lm3d: number[][]|null}>>}
 */
export async function extractVideoPoses(videoEl, options = {}, onProgress = null) {
  await ensureVideoMetadata(videoEl);

  const opts = {
    targetNormPt: null,
    sampleFps: 30,
    modelVariant: 'heavy',
    filterCutoffHz: 6.0,
    smoothBeta: 0.05,
    ...options,
  };

  const landmarker = await initPoseLandmarker(opts.modelVariant);
  const vw = videoEl.videoWidth || 640;
  const vh = videoEl.videoHeight || 360;
  const duration = Number.isFinite(videoEl.duration) && videoEl.duration > 0 ? videoEl.duration : 0.1;
  const sampleFps = opts.sampleFps > 0 ? opts.sampleFps : 30;
  const totalFrames = Math.max(1, Math.floor(duration * sampleFps));

  const fullCanvas = document.createElement('canvas');
  fullCanvas.width = vw;
  fullCanvas.height = vh;
  const fullCtx = fullCanvas.getContext('2d', { willReadFrequently: false });

  const cropCanvas = document.createElement('canvas');
  const cropCtx = cropCanvas.getContext('2d', { willReadFrequently: false });

  // Persistent target tracking state (when targetNormPt is provided)
  let trackedPt = opts.targetNormPt ? { x: opts.targetNormPt.x, y: opts.targetNormPt.y } : null;
  /** @type {[number, number, number, number]|null} */
  let smoothedRoi = trackedPt
    ? [
        Math.max(0, trackedPt.x - 0.28),
        Math.max(0, trackedPt.y - 0.38),
        Math.min(1, trackedPt.x + 0.28),
        Math.min(1, trackedPt.y + 0.38),
      ]
    : null;

  const frames = [];

  const selectBestPose = (result, roi, refPt) => {
    const list = result?.landmarks || [];
    if (list.length === 0) return null;

    let bestIdx = 0;
    let bestDist = Infinity;
    let bestMapped = null;

    for (let k = 0; k < list.length; k++) {
      const mapped = mapPoseToFullFrame(list[k], roi);
      const dx = mapped.centroid.x - refPt.x;
      const dy = mapped.centroid.y - refPt.y;
      const dist = dx * dx + dy * dy;
      if (dist < bestDist) {
        bestDist = dist;
        bestIdx = k;
        bestMapped = mapped;
      }
    }

    const worldList = result?.worldLandmarks?.[bestIdx] || null;
    const lm3d = worldList
      ? SELECTED_MP_INDICES.map((mpIdx) => {
          const w = worldList[mpIdx] || { x: 0, y: 0, z: 0, visibility: 0 };
          return [w.x, w.y, w.z, Number.isFinite(w.visibility) ? w.visibility : 1.0];
        })
      : null;

    return {
      ...bestMapped,
      lm3d,
    };
  };

  const detectFullFrame = (tsMs, refPt) => {
    fullCtx.drawImage(videoEl, 0, 0, vw, vh);
    const res = landmarker.detectForVideo(fullCanvas, tsMs);
    return selectBestPose(res, [0, 0, 1, 1], refPt);
  };

  const detectCropFrame = (tsMs, roi, refPt) => {
    const [rx1, ry1, rx2, ry2] = roi;
    const sx = Math.max(0, Math.floor(rx1 * vw));
    const sy = Math.max(0, Math.floor(ry1 * vh));
    const sw = Math.max(32, Math.min(vw - sx, Math.ceil((rx2 - rx1) * vw)));
    const sh = Math.max(32, Math.min(vh - sy, Math.ceil((ry2 - ry1) * vh)));

    const actualRoi = [sx / vw, sy / vh, (sx + sw) / vw, (sy + sh) / vh];
    // Upscale tiny crops to at least 256px on the shorter side while preserving aspect ratio
    const minDim = Math.min(sw, sh);
    const scale = minDim < 256 ? 256 / minDim : 1;
    const cw = Math.round(sw * scale);
    const ch = Math.round(sh * scale);

    if (cropCanvas.width !== cw || cropCanvas.height !== ch) {
      cropCanvas.width = cw;
      cropCanvas.height = ch;
    }
    cropCtx.drawImage(videoEl, sx, sy, sw, sh, 0, 0, cw, ch);
    const res = landmarker.detectForVideo(cropCanvas, tsMs);
    return selectBestPose(res, actualRoi, refPt);
  };

  const computePaddedRoi = (bbox) => {
    const bw = Math.max(0.08, bbox[2] - bbox[0]);
    const bh = Math.max(0.14, bbox[3] - bbox[1]);
    const padX = Math.max(0.10, bw * 0.50);
    const padY = Math.max(0.12, bh * 0.35);
    return [
      Math.max(0, bbox[0] - padX),
      Math.max(0, bbox[1] - padY),
      Math.min(1, bbox[2] + padX),
      Math.min(1, bbox[3] + padY),
    ];
  };

  const nextMonotonicTimestampMs = (tSec) => {
    const rawMs = Math.round(tSec * 1000);
    const nextMs = Math.max(globalVideoTimestampCursorMs + 1, rawMs);
    globalVideoTimestampCursorMs = nextMs;
    return nextMs;
  };

  try {
    for (let i = 0; i < totalFrames; i++) {
      const t = i / sampleFps;
      await seekVideoFrame(videoEl, t);

      let chosen = null;
      if (!trackedPt) {
        const tsMs = nextMonotonicTimestampMs(t);
        chosen = detectFullFrame(tsMs, { x: 0.5, y: 0.5 });
      } else {
        // Use padded ROI crop; fall back to full frame if crop loses the target athlete
        if (smoothedRoi) {
          const tsCrop = nextMonotonicTimestampMs(t);
          chosen = detectCropFrame(tsCrop, smoothedRoi, trackedPt);
          // Reject implausible jump > 0.35 normalized distance if crop grabbed a bystander
          if (chosen) {
            const d = Math.hypot(chosen.centroid.x - trackedPt.x, chosen.centroid.y - trackedPt.y);
            if (d > 0.38) chosen = null;
          }
        }
        if (!chosen) {
          const tsFull = nextMonotonicTimestampMs(t);
          chosen = detectFullFrame(tsFull, trackedPt);
        }

        if (chosen) {
          // Smoothly update tracked centroid and padded ROI box [x1, y1, x2, y2]
          trackedPt = {
            x: 0.55 * chosen.centroid.x + 0.45 * trackedPt.x,
            y: 0.55 * chosen.centroid.y + 0.45 * trackedPt.y,
          };
          const targetRoi = computePaddedRoi(chosen.bbox);
          if (!smoothedRoi) {
            smoothedRoi = targetRoi;
          } else {
            const alpha = 0.35;
            smoothedRoi = [
              alpha * targetRoi[0] + (1 - alpha) * smoothedRoi[0],
              alpha * targetRoi[1] + (1 - alpha) * smoothedRoi[1],
              alpha * targetRoi[2] + (1 - alpha) * smoothedRoi[2],
              alpha * targetRoi[3] + (1 - alpha) * smoothedRoi[3],
            ];
          }
        }
      }

      const frameRecord = {
        f: i,
        t,
        bbox: chosen ? chosen.bbox : null,
        lm2d: chosen ? chosen.lm2d : null,
        lm3d: chosen ? chosen.lm3d : null,
      };
      frames.push(frameRecord);

      if (typeof onProgress === 'function') {
        onProgress({
          frameIndex: i,
          totalFrames,
          t,
          progress: (i + 1) / totalFrames,
          detected: Boolean(chosen),
          bbox: frameRecord.bbox,
        });
      }
    }
  } finally {
    try {
      videoEl.currentTime = 0;
    } catch (_ignore) {
      // Ignore if element was detached
    }
  }

  return frames;
}

// ---------------------------------------------------------------------------
// Vector & Anatomical Coordinate Helpers
// ---------------------------------------------------------------------------

function sub3(a, b) {
  return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

function add3(a, b) {
  return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

function scale3(v, s) {
  return [v[0] * s, v[1] * s, v[2] * s];
}

function dot3(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

function cross3(a, b) {
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function norm3(v) {
  return Math.hypot(v[0], v[1], v[2]);
}

function normalize3(v, fallback = [0, 1, 0]) {
  const n = norm3(v);
  return n > 1e-8 ? [v[0] / n, v[1] / n, v[2] / n] : fallback.slice();
}

function mid3(a, b) {
  return [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, (a[2] + b[2]) * 0.5];
}

function median(values) {
  const valid = values.filter((v) => Number.isFinite(v)).sort((a, b) => a - b);
  if (valid.length === 0) return NaN;
  const m = Math.floor(valid.length / 2);
  return valid.length % 2 === 1 ? valid[m] : 0.5 * (valid[m - 1] + valid[m]);
}

/**
 * Signed angle from 2D vector `u` to `v` in degrees (`-180..180`).
 * Positive when counter-clockwise from `u` to `v`.
 * @param {[number, number]} u
 * @param {[number, number]} v
 * @returns {number}
 */
function signedAngle2dDeg(u, v) {
  const cross = u[0] * v[1] - u[1] * v[0];
  const dot = u[0] * v[0] + u[1] * v[1];
  return Math.atan2(cross, dot) * RAD_TO_DEG;
}

/**
 * Linearly interpolate `NaN` gaps in a scalar time series, clamping endpoints.
 * @param {number[]} arr
 * @returns {number[]}
 */
function interpolateMissingSeries(arr) {
  const n = arr.length;
  const out = arr.slice();
  const validIndices = [];
  for (let i = 0; i < n; i++) {
    if (Number.isFinite(out[i])) validIndices.push(i);
  }
  if (validIndices.length === 0) {
    return new Array(n).fill(0);
  }
  const first = validIndices[0];
  for (let i = 0; i < first; i++) out[i] = out[first];

  const last = validIndices[validIndices.length - 1];
  for (let i = last + 1; i < n; i++) out[i] = out[last];

  for (let k = 0; k < validIndices.length - 1; k++) {
    const i0 = validIndices[k];
    const i1 = validIndices[k + 1];
    if (i1 - i0 <= 1) continue;
    const v0 = out[i0];
    const v1 = out[i1];
    const span = i1 - i0;
    for (let j = i0 + 1; j < i1; j++) {
      out[j] = v0 + ((j - i0) / span) * (v1 - v0);
    }
  }
  return out;
}

/**
 * Enforce hierarchical median segment-length invariance on filtered 3D skeletons,
 * and spike-clamped segment consistency on 2D skeletons.
 *
 * @param {number[][][]} lm3dFrames [frame][13][3]
 * @param {number[][][]} lm2dFrames [frame][13][2]
 */
function applyBoneLengthConstraints(lm3dFrames, lm2dFrames) {
  const n = lm3dFrames.length;
  if (n === 0) return;

  const chains = [
    ['l_hip', 'l_knee', 'l_ankle', 'l_heel', 'l_foot_index'],
    ['r_hip', 'r_knee', 'r_ankle', 'r_heel', 'r_foot_index'],
    ['l_hip', 'l_shoulder'],
    ['r_hip', 'r_shoulder'],
  ];

  // Also enforce ankle -> foot_index via heel->foot_index or direct ankle->foot_index
  const medianLen3d = new Map();
  const medianLen2d = new Map();

  for (const chain of chains) {
    for (let c = 0; c < chain.length - 1; c++) {
      const pName = chain[c];
      const chName = chain[c + 1];
      const pIdx = LM_IDX[pName];
      const cIdx = LM_IDX[chName];
      const key = `${pName}->${chName}`;

      const d3 = [];
      const d2 = [];
      for (let i = 0; i < n; i++) {
        d3.push(norm3(sub3(lm3dFrames[i][cIdx], lm3dFrames[i][pIdx])));
        d2.push(
          Math.hypot(
            lm2dFrames[i][cIdx][0] - lm2dFrames[i][pIdx][0],
            lm2dFrames[i][cIdx][1] - lm2dFrames[i][pIdx][1]
          )
        );
      }
      medianLen3d.set(key, median(d3));
      medianLen2d.set(key, median(d2));
    }
  }

  for (let i = 0; i < n; i++) {
    for (const chain of chains) {
      // Snapshot original parent->child directions before mutating positions down the chain
      const dirs3 = [];
      const dirs2 = [];
      const rawL2 = [];
      for (let c = 0; c < chain.length - 1; c++) {
        const pIdx = LM_IDX[chain[c]];
        const cIdx = LM_IDX[chain[c + 1]];
        dirs3.push(normalize3(sub3(lm3dFrames[i][cIdx], lm3dFrames[i][pIdx]), [0, 1, 0]));
        const dx = lm2dFrames[i][cIdx][0] - lm2dFrames[i][pIdx][0];
        const dy = lm2dFrames[i][cIdx][1] - lm2dFrames[i][pIdx][1];
        const l2 = Math.hypot(dx, dy);
        rawL2.push(l2);
        dirs2.push(l2 > 1e-7 ? [dx / l2, dy / l2] : [0, 1]);
      }

      for (let c = 0; c < chain.length - 1; c++) {
        const pName = chain[c];
        const chName = chain[c + 1];
        const pIdx = LM_IDX[pName];
        const cIdx = LM_IDX[chName];
        const key = `${pName}->${chName}`;

        const target3 = medianLen3d.get(key);
        if (Number.isFinite(target3) && target3 > 1e-5) {
          lm3dFrames[i][cIdx] = add3(lm3dFrames[i][pIdx], scale3(dirs3[c], target3));
        }

        // In 2D, foreshortening can legitimately shorten projected bones, so clamp extreme >30% spikes
        const target2 = medianLen2d.get(key);
        if (Number.isFinite(target2) && target2 > 1e-5) {
          const clamped2 = Math.max(0.70 * target2, Math.min(1.30 * target2, rawL2[c]));
          lm2dFrames[i][cIdx] = [
            lm2dFrames[i][pIdx][0] + dirs2[c][0] * clamped2,
            lm2dFrames[i][pIdx][1] + dirs2[c][1] * clamped2,
          ];
        }
      }
    }
  }
}

/**
 * Compute biomechanical joint kinematics and phase events per `MASTER_SPECS.md`
 * ISB / OpenSim / Grood & Suntay Coordinate Standard:
 *  - Knee Flexion: `+` flexion, `-` hyperextension (`0°` = full extension)
 *  - Knee Valgus: `+` valgus/abduction, `-` varus/adduction
 *  - Hip Flexion: `+` flexion
 *  - Trunk Inclination: `+` posterior/upright (`URL`), `-` forward lean (`LFL`)
 *  - Ankle Dorsiflexion: `+` dorsiflexion, `-` plantarflexion (`0°` = 90° neutral shank-foot)
 *  - Foot External Rotation (`TI_rot`): `+` external foot rotation relative to shank
 *  - Foot Eversion (`TI_ever`): `+` eversion, `-` inversion
 *
 * @param {Array<{f: number, t: number, bbox?: number[]|null, lm2d: number[][]|null, lm3d: number[][]|null}>} frames
 * @param {Object} [config]
 * @param {'left'|'right'} [config.injuredSide='right']
 * @param {'sagittal'|'oblique-sagittal'|'oblique-frontal'|'frontal'} [config.cameraView='oblique-sagittal']
 * @param {number} [config.slowMoFactor=1.0] Slow-motion factor (`1.0` = real time, `4.0` = 4× slow-mo).
 * @param {number} [config.filterCutoffHz=6.0] Zero-phase Butterworth cutoff frequency (Hz).
 * @param {boolean} [config.useOneEuro=true]
 * @param {boolean} [config.useBoneConstraint=true]
 * @param {number|null} [config.icIndexOverride=null]
 */
export function computeBiomechanicalKinematics(frames, config = {}) {
  const cfg = {
    injuredSide: 'right',
    cameraView: 'oblique-sagittal',
    slowMoFactor: 1.0,
    filterCutoffHz: 6.0,
    useOneEuro: true,
    useBoneConstraint: true,
    icIndexOverride: null,
    ...config,
  };

  if (!Array.isArray(frames) || frames.length === 0) {
    throw new Error('computeBiomechanicalKinematics requires a non-empty frames array.');
  }

  const n = frames.length;
  const times = frames.map((fr, idx) => (Number.isFinite(fr.t) ? fr.t : idx / 30));
  const dtSamples = [];
  for (let i = 1; i < n; i++) {
    const dt = times[i] - times[i - 1];
    if (dt > 1e-5) dtSamples.push(dt);
  }
  const dtVideo = dtSamples.length > 0 ? median(dtSamples) : 1 / 30;
  const fsVideo = 1.0 / dtVideo;
  const slowMoFactor = cfg.slowMoFactor > 0 ? cfg.slowMoFactor : 1.0;
  // slowMoFactor = playback speed multiplier (e.g. 0.50 = half-speed slow motion -> real dt = 0.50 * dtVideo)
  const dtReal = dtVideo * slowMoFactor;

  // Visibility gating (vis < 0.40 -> NaN -> linear interpolation)
  const raw2d = Array.from({ length: LANDMARK_NAMES.length }, () => [
    new Array(n).fill(NaN),
    new Array(n).fill(NaN),
  ]);
  const raw3d = Array.from({ length: LANDMARK_NAMES.length }, () => [
    new Array(n).fill(NaN),
    new Array(n).fill(NaN),
    new Array(n).fill(NaN),
  ]);
  const visSeries = Array.from({ length: LANDMARK_NAMES.length }, () => new Array(n).fill(0));

  for (let i = 0; i < n; i++) {
    const fr = frames[i];
    for (let j = 0; j < LANDMARK_NAMES.length; j++) {
      const p2 = fr.lm2d?.[j];
      const p3 = fr.lm3d?.[j];
      const vis2 = p2 ? p2[2] : 0;
      const vis3 = p3 ? p3[3] : vis2;
      visSeries[j][i] = vis2;

      if (p2 && vis2 >= 0.40 && Number.isFinite(p2[0]) && Number.isFinite(p2[1])) {
        raw2d[j][0][i] = p2[0];
        raw2d[j][1][i] = p2[1];
      }
      if (p3 && vis3 >= 0.40 && Number.isFinite(p3[0]) && Number.isFinite(p3[1]) && Number.isFinite(p3[2])) {
        raw3d[j][0][i] = p3[0];
        raw3d[j][1][i] = p3[1];
        raw3d[j][2][i] = p3[2];
      }
    }
  }

  const filterSeries = (series) => {
    let s = interpolateMissingSeries(series);
    if (cfg.useOneEuro) {
      const euro = new OneEuroFilter(fsVideo, 1.2, 0.05, 1.0);
      s = s.map((val, idx) => euro.filter(val, times[idx]));
    }
    return butterworthZeroPhase(s, fsVideo, cfg.filterCutoffHz ?? 6.0);
  };

  // Filtered landmark arrays indexed as [frame][landmark][coord]
  const lm2dFilt = Array.from({ length: n }, () => Array.from({ length: LANDMARK_NAMES.length }, () => [0, 0]));
  const lm3dFilt = Array.from({ length: n }, () => Array.from({ length: LANDMARK_NAMES.length }, () => [0, 0, 0]));

  for (let j = 0; j < LANDMARK_NAMES.length; j++) {
    const x2 = filterSeries(raw2d[j][0]);
    const y2 = filterSeries(raw2d[j][1]);
    const x3 = filterSeries(raw3d[j][0]);
    const y3 = filterSeries(raw3d[j][1]);
    const z3 = filterSeries(raw3d[j][2]);
    for (let i = 0; i < n; i++) {
      lm2dFilt[i][j] = [x2[i], y2[i]];
      lm3dFilt[i][j] = [x3[i], y3[i], z3[i]];
    }
  }

  if (cfg.useBoneConstraint) {
    applyBoneLengthConstraints(lm3dFilt, lm2dFilt);
  }

  // Camera view weights + stable reference anatomical axes to avoid sagittal-into-valgus depth bleed
  const isSagittalDom = cfg.cameraView === 'sagittal' || cfg.cameraView === 'oblique-sagittal';
  const viewWeights = {
    sagittal: { sag2d: 0.85, sag3d: 0.15, front2d: 0.0, front3d: 1.0 },
    'oblique-sagittal': { sag2d: 0.65, sag3d: 0.35, front2d: 0.15, front3d: 0.85 },
    'oblique-frontal': { sag2d: 0.20, sag3d: 0.80, front2d: 0.55, front3d: 0.45 },
    frontal: { sag2d: 0.05, sag3d: 0.95, front2d: 0.75, front3d: 0.25 },
  }[cfg.cameraView] || { sag2d: 0.65, sag3d: 0.35, front2d: 0.15, front3d: 0.85 };

  // Identify upright frames (shoulders above pelvis & ankles below pelvis in Y-down image coords)
  // so gymnastics somersault / inverted flight frames never poison static anatomical axes.
  const isUprightFrame = new Array(n).fill(false);
  const uprightIndices = [];
  for (let i = 0; i < n; i++) {
    const p2 = lm2dFilt[i];
    const pelvisY = 0.5 * (p2[LM_IDX.l_hip][1] + p2[LM_IDX.r_hip][1]);
    const shoulderY = 0.5 * (p2[LM_IDX.l_shoulder][1] + p2[LM_IDX.r_shoulder][1]);
    const maxAnkY = Math.max(p2[LM_IDX.l_ankle][1], p2[LM_IDX.r_ankle][1]);
    if (pelvisY - shoulderY > 0.04 && maxAnkY > pelvisY) {
      isUprightFrame[i] = true;
      uprightIndices.push(i);
    }
  }
  const refIndices = uprightIndices.length >= 4 ? uprightIndices : Array.from({ length: n }, (_, k) => k);

  // Global 2D facing direction (+1 facing right, -1 facing left) & anatomical axes over upright frames
  const footDx2d = [];
  const noseDx2d = [];
  const hipLatDiff2d = [];
  const torsoZ3dSamples = [];
  for (const i of refIndices) {
    const p2 = lm2dFilt[i];
    const p3 = lm3dFilt[i];
    footDx2d.push(
      0.5 * (p2[LM_IDX.l_foot_index][0] - p2[LM_IDX.l_heel][0] + (p2[LM_IDX.r_foot_index][0] - p2[LM_IDX.r_heel][0]))
    );
    const shMidX = 0.5 * (p2[LM_IDX.l_shoulder][0] + p2[LM_IDX.r_shoulder][0]);
    noseDx2d.push(p2[LM_IDX.nose][0] - shMidX);
    hipLatDiff2d.push(p2[LM_IDX.r_hip][0] - p2[LM_IDX.l_hip][0]);
    const hVec = sub3(p3[LM_IDX.r_hip], p3[LM_IDX.l_hip]);
    const sVec = sub3(p3[LM_IDX.r_shoulder], p3[LM_IDX.l_shoulder]);
    torsoZ3dSamples.push([0.5 * (hVec[0] + sVec[0]), 0.0, 0.5 * (hVec[2] + sVec[2])]);
  }
  const medFootDx = median(footDx2d);
  const medNoseDx = median(noseDx2d);
  const facingSign = Math.abs(medFootDx) > 0.008 ? Math.sign(medFootDx) : (Math.sign(medNoseDx) || 1);

  // Median 3D lateral pelvis/trunk direction flattened onto horizontal plane, regularized by camera azimuth
  const medTorsoZ3 = normalize3(
    [
      median(torsoZ3dSamples.map((v) => v[0])),
      0,
      median(torsoZ3dSamples.map((v) => v[2])),
    ],
    [isSagittalDom ? 0 : -1, 0, isSagittalDom ? -facingSign : 0]
  );
  const camSagZPrior = [0, 0, -facingSign]; // In MediaPipe 3D: +X right, -Y up -> cross((0,-1,0), (0,0,-facingSign)) = (+facingSign, 0, 0)
  const zRightStatic = isSagittalDom
    ? normalize3(
        add3(
          scale3(medTorsoZ3, cfg.cameraView === 'sagittal' ? 0.25 : 0.45),
          scale3(camSagZPrior, cfg.cameraView === 'sagittal' ? 0.75 : 0.55)
        ),
        camSagZPrior
      )
    : medTorsoZ3;

  // Image X direction that corresponds to lateral for Right vs Left hip (works anterior & posterior)
  const medRHipMinusLHip = median(hipLatDiff2d);
  const imgRightHipLatSign = Math.abs(medRHipMinusLHip) > 0.005 ? Math.sign(medRHipMinusLHip) : -1;
  const imgLeftHipLatSign = -imgRightHipLatSign;

  // Compute median 3D and 2D femur lengths for COM_BOS normalization
  const femur3dArr = [];
  const femur2dArr = [];
  const injHipIdx = cfg.injuredSide === 'left' ? LM_IDX.l_hip : LM_IDX.r_hip;
  const injKneeIdx = cfg.injuredSide === 'left' ? LM_IDX.l_knee : LM_IDX.r_knee;
  for (const i of refIndices) {
    femur3dArr.push(norm3(sub3(lm3dFilt[i][injKneeIdx], lm3dFilt[i][injHipIdx])));
    femur2dArr.push(
      Math.hypot(
        lm2dFilt[i][injKneeIdx][0] - lm2dFilt[i][injHipIdx][0],
        lm2dFilt[i][injKneeIdx][1] - lm2dFilt[i][injHipIdx][1]
      )
    );
  }
  const medFemur3d = Math.max(0.15, median(femur3dArr) || 0.42);
  const medFemur2d = Math.max(0.03, median(femur2dArr) || 0.15);

  const perFrame = [];

  for (let i = 0; i < n; i++) {
    const p2 = lm2dFilt[i];
    const p3 = lm3dFilt[i];

    // 3D Pelvis/Torso Anatomical Frame (+X_ant Forward, +Y_sup Upward, +Z_right Rightward)
    const pelvisMid3 = mid3(p3[LM_IDX.l_hip], p3[LM_IDX.r_hip]);
    const shoulderMid3 = mid3(p3[LM_IDX.l_shoulder], p3[LM_IDX.r_shoulder]);
    const ySup = normalize3(sub3(shoulderMid3, pelvisMid3), [0, -1, 0]);
    const hipRight3 = normalize3(sub3(p3[LM_IDX.r_hip], p3[LM_IDX.l_hip]), zRightStatic);
    const zRightRaw = normalize3(
      add3(scale3(hipRight3, 0.30), scale3(zRightStatic, 0.70)),
      zRightStatic
    );
    let xAnt = normalize3(cross3(ySup, zRightRaw), [facingSign, 0, 0]);
    const zRight = normalize3(cross3(xAnt, ySup), zRightRaw);
    xAnt = normalize3(cross3(ySup, zRight), xAnt);

    // 2D Sagittal Frame (+X_G = facingSign * x_img, +Y_G = -y_img)
    const toSag2 = (pt) => [facingSign * pt[0], -pt[1]];

    const pelvisMid2 = [
      0.5 * (p2[LM_IDX.l_hip][0] + p2[LM_IDX.r_hip][0]),
      0.5 * (p2[LM_IDX.l_hip][1] + p2[LM_IDX.r_hip][1]),
    ];
    const shoulderMid2 = [
      0.5 * (p2[LM_IDX.l_shoulder][0] + p2[LM_IDX.r_shoulder][0]),
      0.5 * (p2[LM_IDX.l_shoulder][1] + p2[LM_IDX.r_shoulder][1]),
    ];

    const trunkUp3 = sub3(shoulderMid3, pelvisMid3);
    const trunkUp2Sag = [
      toSag2(shoulderMid2)[0] - toSag2(pelvisMid2)[0],
      toSag2(shoulderMid2)[1] - toSag2(pelvisMid2)[1],
    ];
    const trunkUp3Sag = [dot3(trunkUp3, xAnt), dot3(trunkUp3, ySup)];

    // Trunk Inclination: + posterior/upright (URL), - forward lean (LFL)
    const trunkInc2 = Math.atan2(-trunkUp2Sag[0], trunkUp2Sag[1]) * RAD_TO_DEG;
    const trunkInc3 = Math.atan2(-trunkUp3Sag[0], trunkUp3Sag[1]) * RAD_TO_DEG;
    const trunkInclination = viewWeights.sag2d * trunkInc2 + viewWeights.sag3d * trunkInc3;

    // Lateral Trunk Lean (+ toward injured side)
    const injLatSign = cfg.injuredSide === 'right' ? 1 : -1;
    const injImgLatSign = cfg.injuredSide === 'right' ? imgRightHipLatSign : imgLeftHipLatSign;
    const trunkLat3 = Math.atan2(dot3(trunkUp3, scale3(zRight, injLatSign)), dot3(trunkUp3, ySup)) * RAD_TO_DEG;
    const trunkLat2 =
      Math.atan2(injImgLatSign * (shoulderMid2[0] - pelvisMid2[0]), -(shoulderMid2[1] - pelvisMid2[1])) * RAD_TO_DEG;
    const lateralTrunkLean = viewWeights.front2d * trunkLat2 + viewWeights.front3d * trunkLat3;

    // Helper for side-specific joint kinematics
    const computeLeg = (side) => {
      const isRight = side === 'right';
      const hipIdx = isRight ? LM_IDX.r_hip : LM_IDX.l_hip;
      const kneeIdx = isRight ? LM_IDX.r_knee : LM_IDX.l_knee;
      const ankleIdx = isRight ? LM_IDX.r_ankle : LM_IDX.l_ankle;
      const heelIdx = isRight ? LM_IDX.r_heel : LM_IDX.l_heel;
      const toeIdx = isRight ? LM_IDX.r_foot_index : LM_IDX.l_foot_index;
      const latSign = isRight ? 1 : -1;
      const imgLatSign = isRight ? imgRightHipLatSign : imgLeftHipLatSign;

      const thigh3 = sub3(p3[kneeIdx], p3[hipIdx]);
      const shank3 = sub3(p3[ankleIdx], p3[kneeIdx]);
      const sole3 = normalize3(sub3(p3[toeIdx], p3[heelIdx]), xAnt);
      const ankleToe3 = normalize3(sub3(p3[toeIdx], p3[ankleIdx]), xAnt);

      // 3D Sagittal projections onto (X_ant, Y_sup)
      const thigh3Sag = [dot3(thigh3, xAnt), dot3(thigh3, ySup)];
      const shank3Sag = [dot3(shank3, xAnt), dot3(shank3, ySup)];
      const trunkDown3Sag = [-trunkUp3Sag[0], -trunkUp3Sag[1]];

      // 2D Sagittal projections onto (X_G, Y_G)
      const hip2Sag = toSag2(p2[hipIdx]);
      const knee2Sag = toSag2(p2[kneeIdx]);
      const ankle2Sag = toSag2(p2[ankleIdx]);
      const heel2Sag = toSag2(p2[heelIdx]);
      const toe2Sag = toSag2(p2[toeIdx]);

      const thigh2Sag = [knee2Sag[0] - hip2Sag[0], knee2Sag[1] - hip2Sag[1]];
      const shank2Sag = [ankle2Sag[0] - knee2Sag[0], ankle2Sag[1] - knee2Sag[1]];
      const trunkDown2Sag = [-trunkUp2Sag[0], -trunkUp2Sag[1]];

      // Knee Flexion (+ flexion, - hyperextension): use 3D geometric vector angle to prevent -165 deg
      // frontal wraparound during deep squats while preserving genuine sagittal hyperextension (< 0 deg).
      const uThigh3 = normalize3(thigh3, [0, -1, 0]);
      const uShank3 = normalize3(shank3, [0, -1, 0]);
      const geomFlex3 = Math.acos(clamp(dot3(uThigh3, uShank3), -1, 1)) * RAD_TO_DEG;
      const thigh3SagLen = Math.hypot(thigh3Sag[0], thigh3Sag[1]);
      const shank3SagLen = Math.hypot(shank3Sag[0], shank3Sag[1]);
      const sagSigned3 = -signedAngle2dDeg(thigh3Sag, shank3Sag);
      const isValidHyperExt3 =
        geomFlex3 <= 38 && sagSigned3 < -3 && thigh3SagLen > 0.12 && shank3SagLen > 0.12;
      const kneeFlex3 = isValidHyperExt3 ? -geomFlex3 : geomFlex3;
      const kneeFlex2 = clamp(-signedAngle2dDeg(thigh2Sag, shank2Sag), -38, 155);
      const sagFlexBlend = viewWeights.sag2d * kneeFlex2 + viewWeights.sag3d * kneeFlex3;
      const kneeFlex = clamp(
        isSagittalDom ? sagFlexBlend : 0.20 * kneeFlex2 + 0.80 * kneeFlex3,
        -38,
        155
      );

      // Hip Flexion (+ flexion)
      const hipFlex3 = signedAngle2dDeg(trunkDown3Sag, thigh3Sag);
      const hipFlex2 = signedAngle2dDeg(trunkDown2Sag, thigh2Sag);
      const hipFlex = viewWeights.sag2d * hipFlex2 + viewWeights.sag3d * hipFlex3;

      // Knee Valgus (+ valgus/abduction, - varus/adduction)
      // Gimbal-lock-free limb-axis coronal projection: project knee deviation perpendicular to Hip->Ankle axis onto lateral normal
      const zLat = scale3(zRight, latSign);
      const ha3 = sub3(p3[ankleIdx], p3[hipIdx]);
      const ha3Len = Math.max(0.10, norm3(ha3));
      const uHa3 = scale3(ha3, 1 / ha3Len);
      const nLat3 = normalize3(sub3(zLat, scale3(uHa3, dot3(zLat, uHa3))), zLat);
      // Vector from hip->knee projected along medial direction (-nLat3): positive = knee shifts medially = Valgus
      const medOffset3 = -dot3(thigh3, nLat3);
      const valgus3Raw = 2 * Math.atan2(medOffset3, 0.5 * ha3Len) * RAD_TO_DEG;
      const valgus3 = clamp(valgus3Raw, -38, 38);

      const ha2 = [p2[ankleIdx][0] - p2[hipIdx][0], p2[ankleIdx][1] - p2[hipIdx][1]];
      const ha2Len = Math.max(0.03, Math.hypot(ha2[0], ha2[1]));
      const uHa2 = [ha2[0] / ha2Len, ha2[1] / ha2Len];
      // Coronal lateral vector in image space is [imgLatSign, 0]; project perpendicular to uHa2
      const latProj2Raw = [imgLatSign - imgLatSign * uHa2[0] * uHa2[0], -imgLatSign * uHa2[0] * uHa2[1]];
      const latProj2Norm = Math.max(1e-6, Math.hypot(latProj2Raw[0], latProj2Raw[1]));
      const nLat2 = [latProj2Raw[0] / latProj2Norm, latProj2Raw[1] / latProj2Norm];
      const thigh2Vec = [p2[kneeIdx][0] - p2[hipIdx][0], p2[kneeIdx][1] - p2[hipIdx][1]];
      const medOffset2 = -(thigh2Vec[0] * nLat2[0] + thigh2Vec[1] * nLat2[1]);
      const valgus2 = clamp(2 * Math.atan2(medOffset2, 0.5 * ha2Len) * RAD_TO_DEG, -38, 38);

      const kneeValgus = viewWeights.front2d * valgus2 + viewWeights.front3d * valgus3;

      // Ankle Dorsiflexion (+ DF, - PF relative to 90 deg neutral shank-foot)
      const shankUp3Sag = [-shank3Sag[0], -shank3Sag[1]];
      const sole3Sag = [dot3(sole3, xAnt), dot3(sole3, ySup)];
      const ankleToe3Sag = [dot3(ankleToe3, xAnt), dot3(ankleToe3, ySup)];
      const df3Sole = 90 + signedAngle2dDeg(shankUp3Sag, sole3Sag);
      const df3Toe = 90 + signedAngle2dDeg(shankUp3Sag, ankleToe3Sag) + 22;

      const shankUp2Sag = [-shank2Sag[0], -shank2Sag[1]];
      const sole2Sag = [toe2Sag[0] - heel2Sag[0], toe2Sag[1] - heel2Sag[1]];
      const ankleToe2Sag = [toe2Sag[0] - ankle2Sag[0], toe2Sag[1] - ankle2Sag[1]];
      const df2Sole = 90 + signedAngle2dDeg(shankUp2Sag, sole2Sag);
      const df2Toe = 90 + signedAngle2dDeg(shankUp2Sag, ankleToe2Sag) + 22;

      const heelVis = visSeries[heelIdx][i];
      const soleBlendW = heelVis >= 0.45 ? 0.78 : 0.45;
      const df3 = soleBlendW * df3Sole + (1 - soleBlendW) * df3Toe;
      const df2 = soleBlendW * df2Sole + (1 - soleBlendW) * df2Toe;
      const ankleDf = viewWeights.sag2d * df2 + viewWeights.sag3d * df3;

      // Shank-aligned frame for TI_rot (external foot rot) and TI_ever (hindfoot eversion)
      const yShankUp = normalize3(scale3(shank3, -1), ySup);
      const zRightShank = normalize3(cross3(xAnt, yShankUp), zRight);
      const xShankAnt = normalize3(cross3(yShankUp, zRightShank), xAnt);
      const zShankLat = scale3(zRightShank, latSign);

      // External foot rotation (TI_rot, + external) with depth-swap attenuation & physiological clamp
      const footFwd = dot3(sole3, xShankAnt);
      const footLat = dot3(sole3, zShankLat);
      const rawFootErDeg = Math.atan2(footLat, footFwd) * RAD_TO_DEG;
      const apSanity = clamp((footFwd + 0.25) / 0.40, 0, 1);
      const distalConfScale = !isSagittalDom && visSeries[toeIdx][i] < 0.65 ? 0.65 : 1.0;
      const footExternalRotEstDeg = clamp(rawFootErDeg * apSanity * distalConfScale, -55, 65);

      // Hindfoot eversion proxy (TI_ever, + eversion / calcaneus lateral rel. talus/ankle, - inversion)
      const heelRelAnkle3 = sub3(p3[heelIdx], p3[ankleIdx]);
      const eversion3 =
        Math.atan2(
          dot3(heelRelAnkle3, zShankLat),
          Math.max(1e-4, Math.hypot(dot3(heelRelAnkle3, xShankAnt), -dot3(heelRelAnkle3, yShankUp)))
        ) * RAD_TO_DEG;
      const heelRelAnkle2Lat = imgLatSign * (p2[heelIdx][0] - p2[ankleIdx][0]);
      const heelRelAnkle2Down = Math.max(0.01, p2[heelIdx][1] - p2[ankleIdx][1]);
      const eversion2 = Math.atan2(heelRelAnkle2Lat, heelRelAnkle2Down) * RAD_TO_DEG;
      const footEversionEstDeg = clamp(
        viewWeights.front2d * eversion2 + viewWeights.front3d * eversion3,
        -50,
        40
      );

      return {
        kneeFlex,
        kneeValgus,
        hipFlex,
        ankleDf,
        footExternalRotEstDeg,
        footEversionEstDeg,
      };
    };

    const left = computeLeg('left');
    const right = computeLeg('right');
    const inj = cfg.injuredSide === 'left' ? left : right;

    // COM_BOS / L_femur (whole-body COM weighted pelvis + trunk, BOS = injured ankle/heel)
    const com3 = add3(scale3(pelvisMid3, 0.60), scale3(shoulderMid3, 0.40));
    const injAnkleIdx = cfg.injuredSide === 'left' ? LM_IDX.l_ankle : LM_IDX.r_ankle;
    const injHeelIdx = cfg.injuredSide === 'left' ? LM_IDX.l_heel : LM_IDX.r_heel;
    const injToeIdx = cfg.injuredSide === 'left' ? LM_IDX.l_foot_index : LM_IDX.r_foot_index;
    const bos3 = mid3(p3[injAnkleIdx], p3[injHeelIdx]);
    const comDiff3 = sub3(com3, bos3);
    const dHoriz3 = Math.hypot(dot3(comDiff3, xAnt), dot3(comDiff3, zRight));
    const comBos3d = dHoriz3 / medFemur3d;

    const com2X = 0.60 * pelvisMid2[0] + 0.40 * shoulderMid2[0];
    const bos2X = 0.5 * (p2[injAnkleIdx][0] + p2[injHeelIdx][0]);
    const comBos2d = Math.abs(com2X - bos2X) / medFemur2d;
    const comBosNorm = 0.80 * comBos3d + 0.20 * comBos2d;

    perFrame.push({
      f: frames[i].f ?? i,
      t: times[i],
      tReal: times[i] * slowMoFactor,
      kneeFlexL: left.kneeFlex,
      kneeFlexR: right.kneeFlex,
      kneeFlexInj: inj.kneeFlex,
      kneeValgusL: left.kneeValgus,
      kneeValgusR: right.kneeValgus,
      kneeValgusInj: inj.kneeValgus,
      deltaValgusFromIc: 0, // Populated once icIdx is determined
      hipFlexL: left.hipFlex,
      hipFlexR: right.hipFlex,
      hipFlexInj: inj.hipFlex,
      trunkInclination,
      lateralTrunkLean,
      ankleDfL: left.ankleDf,
      ankleDfR: right.ankleDf,
      ankleDfInj: inj.ankleDf,
      footExternalRotEstDeg: inj.footExternalRotEstDeg,
      footEversionEstDeg: inj.footEversionEstDeg,
      comBosNorm,
      _distalVis: Math.min(visSeries[injAnkleIdx][i], visSeries[injHeelIdx][i], visSeries[injToeIdx][i]),
      _coreVis:
        (visSeries[1][i] +
          visSeries[2][i] +
          visSeries[3][i] +
          visSeries[4][i] +
          visSeries[5][i] +
          visSeries[6][i] +
          visSeries[7][i] +
          visSeries[8][i]) /
        8,
      _hipMinVis: Math.min(visSeries[3][i], visSeries[4][i]),
      _hasRawLm: Array.isArray(frames[i]?.lm2d) && frames[i].lm2d.length >= LANDMARK_NAMES.length,
      _pelvisX2: pelvisMid2[0],
      _pelvisY2: pelvisMid2[1],
      _torsoDy2: pelvisMid2[1] - shoulderMid2[1],
      _minFootY2: Math.max(p2[LM_IDX.l_ankle][1], p2[LM_IDX.r_ankle][1]),
      _pelvisUp2: -pelvisMid2[1],
      _ankleUp2: -p2[injAnkleIdx][1],
      _heelY2: p2[injHeelIdx][1],
      _toeY2: p2[injToeIdx][1],
      _ankleY2: p2[injAnkleIdx][1],
      _kneeY2: p2[injKneeIdx][1],
    });
  }

  // -------------------------------------------------------------------------
  // Event Auto-Detection: Apex, IC (P1), P2 End (50 ms), Peak Valgus, Collapse
  // -------------------------------------------------------------------------
  const ankleUp = perFrame.map((r) => r._ankleUp2);
  const pelvisUp = perFrame.map((r) => r._pelvisUp2);
  const minAnkleUp = Math.min(...ankleUp);
  const maxAnkleUp = Math.max(...ankleUp);
  const ankleRange = Math.max(1e-4, maxAnkleUp - minAnkleUp);

  // Vertical velocity & upward deceleration of injured ankle
  const vyAnkle = new Array(n).fill(0);
  const ayAnkle = new Array(n).fill(0);
  for (let i = 1; i < n; i++) {
    vyAnkle[i] = (ankleUp[i] - ankleUp[i - 1]) / dtReal;
  }
  for (let i = 1; i < n - 1; i++) {
    ayAnkle[i] = (vyAnkle[i + 1] - vyAnkle[i - 1]) / (2 * dtReal);
  }

  // Detect FIRST aerial somersault cluster (inverted torso >= 3 frames followed by sustained >= 3 upright recovery)
  // so post-landing celebration flips/occlusions never shift auto-IC past the actual landing.
  let invertedCount = 0;
  let lastInvertedIdx = -1;
  let uprightRunAfterFlip = 0;
  const flipSearchLimit = Math.max(1, Math.floor(n * 0.85));
  for (let i = 0; i < flipSearchLimit; i++) {
    if (perFrame[i]._torsoDy2 < -0.04) {
      if (invertedCount >= 3 && uprightRunAfterFlip >= 3) break;
      invertedCount++;
      lastInvertedIdx = i;
      uprightRunAfterFlip = 0;
    } else if (invertedCount >= 3 && isUprightFrame[i]) {
      uprightRunAfterFlip++;
    } else if (invertedCount < 3) {
      uprightRunAfterFlip = 0;
    }
  }
  const firstUprightAfterFlip =
    invertedCount >= 3 ? perFrame.findIndex((_, idx) => idx > lastInvertedIdx && isUprightFrame[idx]) : -1;
  const hasSomersault = invertedCount >= 3 && firstUprightAfterFlip > 0;

  // Locate highest airborne/prep point (apexIdx)
  let apexIdx = 0;
  let bestApexScore = -Infinity;
  const apexSearchStart = hasSomersault ? Math.max(0, lastInvertedIdx) : 0;
  const apexSearchEnd = hasSomersault
    ? Math.min(n - 1, firstUprightAfterFlip + Math.max(2, Math.round(0.25 * fsVideo)))
    : Math.max(1, Math.floor(n * 0.85));
  for (let i = apexSearchStart; i <= apexSearchEnd; i++) {
    const score = 0.6 * pelvisUp[i] + 0.4 * ankleUp[i];
    if (score > bestApexScore) {
      bestApexScore = score;
      apexIdx = i;
    }
  }

  let icIdx = 0;
  if (Number.isInteger(cfg.icIndexOverride) && cfg.icIndexOverride >= 0 && cfg.icIndexOverride < n) {
    icIdx = cfg.icIndexOverride;
    // Re-anchor apexIdx within ~0.95s preceding IC (avoids catching pre-jump standing height)
    const apexWinStart = Math.max(0, icIdx - Math.round(0.95 * fsVideo));
    let preApex = apexWinStart;
    let preMax = -Infinity;
    for (let i = apexWinStart; i <= icIdx; i++) {
      const score = 0.6 * pelvisUp[i] + 0.4 * ankleUp[i];
      if (score > preMax) {
        preMax = score;
        preApex = i;
      }
    }
    apexIdx = preApex;
  } else {
    // Auto-detect IC following apex (or immediately after somersault recovery):
    // maximum upward braking acceleration near floor baseline on an upright posture.
    const searchStart = hasSomersault
      ? firstUprightAfterFlip
      : Math.min(n - 1, apexIdx + 1);
    const searchEnd = hasSomersault
      ? Math.min(n - 1, firstUprightAfterFlip + Math.max(4, Math.round(1.0 * fsVideo)))
      : ankleRange > 0.04
      ? Math.min(n - 1, apexIdx + Math.max(4, Math.round(1.0 * fsVideo)))
      : n - 1;
    // Lock onto initial floor touchdown (within ~80 ms of first reaching floor baseline)
    let tdCap = searchEnd;
    if (ankleRange > 0.04) {
      for (let i = searchStart; i <= searchEnd; i++) {
        const fp = 1 - Math.min(1, (ankleUp[i] - minAnkleUp) / ankleRange);
        if (fp >= 0.72 && isUprightFrame[i]) {
          tdCap = Math.min(searchEnd, i + Math.max(1, Math.round(0.08 * fsVideo)));
          break;
        }
      }
    }
    let bestIcScore = -Infinity;
    for (let i = searchStart; i <= tdCap; i++) {
      const floorProximity = 1 - Math.min(1, (ankleUp[i] - minAnkleUp) / ankleRange);
      const decelScore = Math.max(0, ayAnkle[i]);
      const descendingBonus = vyAnkle[Math.max(0, i - 1)] < 0 ? 1.35 : 0.55;
      const uprightWeight = isUprightFrame[i] ? 1.0 : hasSomersault ? 0.05 : 0.15;
      const combined = floorProximity * floorProximity * (0.25 + decelScore) * descendingBonus * uprightWeight;
      if (combined > bestIcScore) {
        bestIcScore = combined;
        icIdx = i;
      }
    }
    if (n <= 2) icIdx = 0;
  }

  // Real 50 ms causal window accounting for slowMoFactor
  const p2EndIdx = Math.min(n - 1, icIdx + Math.ceil(0.050 / dtReal));

  // Populate deltaValgusFromIc across the sequence
  const valgusAtIc = perFrame[icIdx].kneeValgusInj;
  const extRotAtIc = perFrame[icIdx].footExternalRotEstDeg;
  const everAtIc = perFrame[icIdx].footEversionEstDeg;
  for (let i = 0; i < n; i++) {
    perFrame[i].deltaValgusFromIc = perFrame[i].kneeValgusInj - valgusAtIc;
    perFrame[i].deltaExtRotFromIc = perFrame[i].footExternalRotEstDeg - extRotAtIc;
    perFrame[i].deltaEversionFromIc = perFrame[i].footEversionEstDeg - everAtIc;
  }

  // Peak Valgus & Secondary Collapse post-IC
  const postSearchEnd = Math.min(n - 1, icIdx + Math.ceil(0.450 / dtReal));
  let peakValgusIdx = icIdx;
  let maxValgus = -Infinity;
  let collapseIdx = icIdx;
  let maxCollapseScore = -Infinity;

  for (let i = icIdx; i <= postSearchEnd; i++) {
    const fr = perFrame[i];
    if (fr.kneeValgusInj > maxValgus) {
      maxValgus = fr.kneeValgusInj;
      peakValgusIdx = i;
    }
    const collapseScore =
      Math.abs(fr.deltaValgusFromIc) +
      Math.max(0, -fr.kneeFlexInj) * 1.5 +
      Math.max(0, -fr.footEversionEstDeg) * 0.8 +
      Math.max(0, fr.footExternalRotEstDeg - extRotAtIc) * 0.7;
    if (collapseScore > maxCollapseScore) {
      maxCollapseScore = collapseScore;
      collapseIdx = i;
    }
  }

  // Heel strike at IC: y_heel >= y_toe - tol in image Y-down coords
  const shankLen2dIc = Math.max(
    0.04,
    Math.abs(perFrame[icIdx]._ankleY2 - perFrame[icIdx]._kneeY2)
  );
  const heelTol = Math.max(0.008, 0.06 * shankLen2dIc);
  const heelStrikeAtIc = perFrame[icIdx]._heelY2 >= perFrame[icIdx]._toeY2 - heelTol;

  // Gravity Check: airborne flight duration vs plausible jump height h = (1/8) * g * (s * t_air)^2
  const flightThreshold = minAnkleUp + 0.35 * ankleRange;
  const takeoffSearchFloor = Math.max(0, apexIdx - Math.round(0.75 * fsVideo));
  let takeoffIdx = apexIdx;
  let minAnklePre = Infinity;
  for (let i = apexIdx; i >= takeoffSearchFloor; i--) {
    if (ankleUp[i] < minAnklePre) {
      minAnklePre = ankleUp[i];
      takeoffIdx = i;
    }
    if (ankleUp[i] <= flightThreshold && i < apexIdx - 1) {
      takeoffIdx = i;
      break;
    }
  }
  const hasAirbornePhase = ankleRange > 0.04 && ankleUp[apexIdx] > flightThreshold && icIdx > takeoffIdx;
  const tAirVideo = hasAirbornePhase ? Math.max(0, times[icIdx] - times[takeoffIdx]) : 0;
  const tAirReal = tAirVideo * slowMoFactor;
  const jumpHeightM = 0.125 * GRAVITY_MPS2 * tAirReal * tAirReal;
  const plausible = !hasAirbornePhase || (jumpHeightM >= 0.03 && jumpHeightM <= 1.25);
  const suggestedSlowMoFactor =
    hasAirbornePhase && tAirVideo > 0.05 && (jumpHeightM > 1.25 || jumpHeightM < 0.03)
      ? Number((Math.sqrt((8 * 0.35) / GRAVITY_MPS2) / tAirVideo).toFixed(2))
      : null;

  const gravityCheck = {
    hasAirbornePhase,
    takeoffIdx,
    tAirVideo,
    tAirReal,
    slowMoFactor,
    jumpHeightM,
    plausible,
    suggestedSlowMoFactor,
    note: !hasAirbornePhase
      ? 'No clear airborne flight phase detected (cutting/planted pivot maneuver).'
      : plausible
      ? `Flight time ${tAirReal.toFixed(3)} s implies plausible ${jumpHeightM.toFixed(2)} m jump height.`
      : `Flight time ${tAirReal.toFixed(3)} s implies implausible ${jumpHeightM.toFixed(2)} m jump height — verify slowMoFactor (suggested ~${suggestedSlowMoFactor}x).`,
  };

  // -------------------------------------------------------------------------
  // IC-Anchored Tracking Reliability Guard, Analysis Window & Jump Elevation
  // -------------------------------------------------------------------------
  const icTorsoH = Math.max(0.06, perFrame[icIdx]._torsoDy2);
  const icFloorY = perFrame[icIdx]._minFootY2;
  const trackingReliable = new Array(n).fill(true);
  const suppressReason = new Array(n).fill(null);

  const isFramePoseSane = (idx, refIdx, allowFallCheck) => {
    const fr = perFrame[idx];
    if (!fr._hasRawLm || fr._coreVis < 0.50 || fr._hipMinVis < 0.35) {
      return 'low_confidence';
    }
    const refFr = perFrame[refIdx];
    const stepGap = Math.max(1, Math.min(3, Math.abs(idx - refIdx)));
    const pelvisJump = Math.hypot(fr._pelvisX2 - refFr._pelvisX2, fr._pelvisY2 - refFr._pelvisY2);
    if (pelvisJump > 0.085 * stepGap) {
      return 'player_jump';
    }
    if (allowFallCheck) {
      const postIcReal = (times[idx] - times[icIdx]) * slowMoFactor;
      if (postIcReal > 0.12) {
        if (fr._torsoDy2 < 0.42 * icTorsoH || fr._pelvisY2 > icFloorY - 0.30 * icTorsoH) {
          return 'fallen';
        }
      }
    }
    return null;
  };

  // Anchor at IC (keep IC reliable unless completely missing)
  if (!perFrame[icIdx]._hasRawLm && perFrame[icIdx]._coreVis < 0.35) {
    trackingReliable[icIdx] = false;
    suppressReason[icIdx] = 'low_confidence';
  }

  // Backward pass from IC -> 0 (guards pre-jump player swaps & missing detections)
  let lastValidBack = icIdx;
  for (let i = icIdx - 1; i >= 0; i--) {
    const reason = isFramePoseSane(i, lastValidBack, false);
    if (reason) {
      trackingReliable[i] = false;
      suppressReason[i] = reason;
    } else {
      lastValidBack = i;
    }
  }

  // Forward pass from IC -> n - 1 (latches post-fall collapse & player swaps)
  let lastValidFwd = icIdx;
  let fallenAfterIc = false;
  let fallenStartIdx = null;
  for (let i = icIdx + 1; i < n; i++) {
    if (fallenAfterIc) {
      trackingReliable[i] = false;
      suppressReason[i] = 'fallen';
      continue;
    }
    const reason = isFramePoseSane(i, lastValidFwd, true);
    if (reason === 'fallen') {
      fallenAfterIc = true;
      fallenStartIdx = i;
      trackingReliable[i] = false;
      suppressReason[i] = 'fallen';
    } else if (reason) {
      trackingReliable[i] = false;
      suppressReason[i] = reason;
    } else {
      lastValidFwd = i;
    }
  }

  // Active Analysis Window centered on jump takeoff -> apex -> IC -> collapse
  const overlayStartIdx = Math.max(
    0,
    Math.min(takeoffIdx, apexIdx - Math.round(0.25 * fsVideo), icIdx - Math.round(0.75 * fsVideo))
  );
  const rawOverlayEnd = Math.min(
    n - 1,
    Math.max(collapseIdx + Math.round(0.25 * fsVideo), icIdx + Math.round(0.55 * fsVideo))
  );
  const overlayEndIdx =
    fallenStartIdx != null ? Math.min(rawOverlayEnd, Math.max(icIdx + 2, fallenStartIdx - 1)) : rawOverlayEnd;

  const inAnalysisWindow = new Array(n).fill(false);
  for (let i = 0; i < n; i++) {
    inAnalysisWindow[i] = i >= overlayStartIdx && i <= overlayEndIdx;
    if (trackingReliable[i] && !inAnalysisWindow[i]) {
      suppressReason[i] = i < overlayStartIdx ? 'pre_jump' : 'post_window';
    }
  }

  // Calibrated vertical foot lift above IC floor plane (m) across entire video
  const metersPerNormY = 0.44 / Math.max(0.06, medFemur2d);
  const rawLiftArr = new Array(n).fill(0);
  let holdLift = 0;
  for (let i = 0; i < n; i++) {
    if (trackingReliable[i]) {
      const lift = clamp((icFloorY - perFrame[i]._minFootY2) * metersPerNormY, 0, 0.90);
      rawLiftArr[i] = lift;
      holdLift = lift;
    } else {
      holdLift *= 0.85;
      rawLiftArr[i] = holdLift;
    }
  }
  const ankleLiftM = new Array(n).fill(0);
  for (let i = 0; i < n; i++) {
    const im1 = Math.max(0, i - 1);
    const ip1 = Math.min(n - 1, i + 1);
    ankleLiftM[i] = Number((0.25 * rawLiftArr[im1] + 0.50 * rawLiftArr[i] + 0.25 * rawLiftArr[ip1]).toFixed(4));
  }

  // Strip private scratch fields and attach window/reliability metadata
  const cleanFrames = perFrame.map((fr, idx) => {
    const {
      _distalVis,
      _coreVis,
      _hipMinVis,
      _hasRawLm,
      _pelvisX2,
      _pelvisY2,
      _torsoDy2,
      _minFootY2,
      _pelvisUp2,
      _ankleUp2,
      _heelY2,
      _toeY2,
      _ankleY2,
      _kneeY2,
      ...rest
    } = fr;
    return {
      ...rest,
      inAnalysisWindow: inAnalysisWindow[idx],
      trackingReliable: trackingReliable[idx],
      suppressReason: suppressReason[idx],
      ankleLiftM: ankleLiftM[idx],
    };
  });

  // Bilateral vs single-leg stance detection at IC (ankle Y offset relative to femur length)
  const ankYDiffIc = Math.abs(lm2dFilt[icIdx][LM_IDX.l_ankle][1] - lm2dFilt[icIdx][LM_IDX.r_ankle][1]);
  const isBilateralLanding = ankYDiffIc < 0.24 * medFemur2d;

  // Compute P1, P2, P3 kinematic summary metrics (extend flexion ROM search to 0.65 s for deep squat absorption)
  const p2Slice = cleanFrames.slice(icIdx, p2EndIdx + 1);
  const p3Slice = cleanFrames.slice(Math.min(n - 1, p2EndIdx + 1), postSearchEnd + 1);
  const allPostSlice = cleanFrames.slice(icIdx, postSearchEnd + 1);
  const flexSearchEnd = Math.min(n - 1, icIdx + Math.ceil(0.65 / dtReal));
  const flexPostAll = cleanFrames.slice(icIdx, flexSearchEnd + 1);
  const reliableFlexSlice = flexPostAll.filter((f) => f.trackingReliable !== false);
  const flexSlice = reliableFlexSlice.length >= 2 ? reliableFlexSlice : flexPostAll;
  let peakFlexIdx = icIdx;
  let bestFlex = -Infinity;
  for (let i = icIdx; i <= flexSearchEnd; i++) {
    if (cleanFrames[i].trackingReliable !== false && cleanFrames[i].kneeFlexInj > bestFlex) {
      bestFlex = cleanFrames[i].kneeFlexInj;
      peakFlexIdx = i;
    }
  }

  const maxOf = (arr, fn) => (arr.length ? Math.max(...arr.map(fn)) : 0);
  const minOf = (arr, fn) => (arr.length ? Math.min(...arr.map(fn)) : 0);

  // Peak inversion angular velocity (deg/s) & distal excursion gated by valid distal visibility (>=0.42)
  let peakInversionVelDegS = 0;
  for (let i = Math.max(1, icIdx); i <= postSearchEnd; i++) {
    if (perFrame[i]._distalVis >= 0.42 && perFrame[i - 1]._distalVis >= 0.42) {
      const invVel = -(cleanFrames[i].footEversionEstDeg - cleanFrames[i - 1].footEversionEstDeg) / dtReal;
      if (invVel > peakInversionVelDegS) peakInversionVelDegS = invVel;
    }
  }
  const visPostFrames = allPostSlice.filter((_, k) => perFrame[icIdx + k]._distalVis >= 0.42);
  const footPostFrames = visPostFrames.length >= 2 ? visPostFrames : [cleanFrames[icIdx]];

  const icRealSec = cleanFrames[icIdx].tReal;
  const isLeftInj = cfg.injuredSide === 'left';

  return {
    config: { ...cfg, slowMoFactor, dtVideo, dtReal, fsVideo },
    frames: cleanFrames,
    // Flat time-series channels consumed directly by physics-mujoco.js & Chart.js
    tRealSec: cleanFrames.map((f) => f.tReal),
    tRelIcMs: cleanFrames.map((f) => (f.tReal - icRealSec) * 1000),
    kneeFlexL: cleanFrames.map((f) => f.kneeFlexL),
    kneeFlexR: cleanFrames.map((f) => f.kneeFlexR),
    kneeFlexInj: cleanFrames.map((f) => f.kneeFlexInj),
    kneeValgusL: cleanFrames.map((f) => f.kneeValgusL),
    kneeValgusR: cleanFrames.map((f) => f.kneeValgusR),
    kneeValgusInj: cleanFrames.map((f) => f.kneeValgusInj),
    hipFlexL: cleanFrames.map((f) => f.hipFlexL),
    hipFlexR: cleanFrames.map((f) => f.hipFlexR),
    ankleDfL: cleanFrames.map((f) => f.ankleDfL),
    ankleDfR: cleanFrames.map((f) => f.ankleDfR),
    trunkInclination: cleanFrames.map((f) => f.trunkInclination),
    lateralTrunkLean: cleanFrames.map((f) => f.lateralTrunkLean),
    ankleInvL: cleanFrames.map((f) => (isLeftInj ? -f.footEversionEstDeg : 0)),
    ankleInvR: cleanFrames.map((f) => (!isLeftInj ? -f.footEversionEstDeg : 0)),
    ankleRotL: cleanFrames.map((f) => (isLeftInj ? -f.footExternalRotEstDeg : 0)),
    ankleRotR: cleanFrames.map((f) => (!isLeftInj ? -f.footExternalRotEstDeg : 0)),
    trackingReliable,
    inAnalysisWindow,
    ankleLiftM,
    events: {
      apexIdx,
      icIdx,
      p2EndIdx,
      collapseIdx,
      peakValgusIdx,
      peakFlexIdx,
      takeoffIdx,
      overlayStartIdx,
      overlayEndIdx,
      fallenStartIdx,
      heelStrikeAtIc,
      isBilateralLanding,
      icTimeSec: cleanFrames[icIdx].t,
      icTimeRealSec: cleanFrames[icIdx].tReal,
      p2WindowRealMs: (cleanFrames[p2EndIdx].tReal - cleanFrames[icIdx].tReal) * 1000,
    },
    gravityCheck,
    summary: {
      kneeFlexAtIc: cleanFrames[icIdx].kneeFlexInj,
      minKneeFlexPost: minOf(allPostSlice, (f) => f.kneeFlexInj),
      maxKneeFlexPost: maxOf(flexSlice, (f) => f.kneeFlexInj),
      kneeFlexDispP2: maxOf(p2Slice, (f) => f.kneeFlexInj) - cleanFrames[icIdx].kneeFlexInj,
      kneeFlexDispTotal: maxOf(flexSlice, (f) => f.kneeFlexInj) - cleanFrames[icIdx].kneeFlexInj,
      kneeValgusAtIc: cleanFrames[icIdx].kneeValgusInj,
      maxValgusP2: maxOf(p2Slice, (f) => f.kneeValgusInj),
      deltaValgusP2: maxOf(p2Slice, (f) => f.deltaValgusFromIc),
      maxValgusP3: maxOf(p3Slice.length ? p3Slice : p2Slice, (f) => f.kneeValgusInj),
      deltaValgusP3: maxOf(p3Slice.length ? p3Slice : p2Slice, (f) => f.deltaValgusFromIc),
      peakValgusOverall: maxOf(allPostSlice, (f) => f.kneeValgusInj),
      trunkInclinationAtIc: cleanFrames[icIdx].trunkInclination,
      lateralTrunkLeanAtIc: cleanFrames[icIdx].lateralTrunkLean,
      ankleDfAtIc: cleanFrames[icIdx].ankleDfInj,
      comBosNormAtIc: cleanFrames[icIdx].comBosNorm,
      footExtRotAtIc: cleanFrames[icIdx].footExternalRotEstDeg,
      maxFootExtRotExcursion: maxOf(footPostFrames, (f) => f.deltaExtRotFromIc),
      footEversionAtIc: cleanFrames[icIdx].footEversionEstDeg,
      maxEversionPost: maxOf(footPostFrames, (f) => f.footEversionEstDeg),
      maxInversionPost: maxOf(footPostFrames, (f) => -f.footEversionEstDeg),
      peakInversionVelDegS,
      heelStrikeAtIc,
      isBilateralLanding,
    },
  };
}
