"""
Precompute monocular 2D/3D biomechanical pose trajectories for the 3 NFL ACL/knee
celebration-landing demo videos using YOLOv8n seeded person tracking + MediaPipe
PoseLandmarker (heavy) on 35% padded athlete crops.

Outputs:
  - MonoPoseInjuryBiomechanics/data/demo_celebrations.json
  - <scratch>/verify_3demos_pose.png (3x4 visual verification grid)

Model weights (.pt / .task) are stored strictly outside MonoPoseInjuryBiomechanics/
in the scratch/cache directory.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
from ultralytics import YOLO

SELECTED_MP_INDICES = [0, 11, 12, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32]
LANDMARK_NAMES = [
    "nose",
    "l_shoulder",
    "r_shoulder",
    "l_hip",
    "r_hip",
    "l_knee",
    "r_knee",
    "l_ankle",
    "r_ankle",
    "l_heel",
    "r_heel",
    "l_foot_index",
    "r_foot_index",
]

POSE_CONNECTIONS = [
    (1, 2),   # l_shoulder - r_shoulder
    (1, 3),   # l_shoulder - l_hip
    (2, 4),   # r_shoulder - r_hip
    (3, 4),   # l_hip - r_hip
    (0, 1),   # nose - l_shoulder
    (0, 2),   # nose - r_shoulder
    (3, 5),   # l_hip - l_knee
    (5, 7),   # l_knee - l_ankle
    (7, 9),   # l_ankle - l_heel
    (7, 11),  # l_ankle - l_foot_index
    (9, 11),  # l_heel - l_foot_index
    (4, 6),   # r_hip - r_knee
    (6, 8),   # r_knee - r_ankle
    (8, 10),  # r_ankle - r_heel
    (8, 12),  # r_ankle - r_foot_index
    (10, 12), # r_heel - r_foot_index
]

POSE_TASK_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_heavy/float16/1/pose_landmarker_heavy.task"
)

DEFAULT_WEIGHTS_DIR = Path(
    r"C:\Users\emeyer\.gemini\antigravity\brain\18f003d2-df4f-4852-a6a3-c14ae5a4f53d\scratch"
)

DEMO_SPECS: list[dict[str, Any]] = [
    {
        "id": "tulloch",
        "title": "Stephen Tulloch (#55) \u2014 Sack Celebration Jump Landing",
        "subtitle": "Detroit Lions vs. Green Bay Packers (Sept 21, 2014) \u00b7 Left ACL Tear",
        "videoPath": "videos/tulloch_celebration.mp4",
        "athlete": {
            "name": "Stephen Tulloch (#55)",
            "massKg": 109,
            "heightM": 1.80,
            "injuredSide": "left",
            "surface": "fieldturf",
            "shoeStiff": 38,
            "cameraView": "oblique-sagittal",
            "slowMoFactor": 0.70,
            "ptsDeg": 9.5,
            "mtdMm": 2.0,
            "aclCsaMm2": 36.0,
            "directContact": False,
        },
        "tracker": {
            "seed": (0.84, 0.40, 0.24, 0.58),
            "min_bh": 0.24,
            "max_bw": 0.45,
            "max_step": 0.14,
            "apex_window": (60, 77),
        },
    },
    {
        "id": "houston",
        "title": "Lamarr Houston (#99) \u2014 Sack Celebration Jump Landing",
        "subtitle": "Chicago Bears vs. New England Patriots (Oct 26, 2014) \u00b7 Right ACL Tear",
        "videoPath": "videos/houston_celebration.mp4",
        "athlete": {
            "name": "Lamarr Houston (#99)",
            "massKg": 136,
            "heightM": 1.91,
            "injuredSide": "right",
            "surface": "fieldturf",
            "shoeStiff": 38,
            "cameraView": "oblique-frontal",
            "slowMoFactor": 0.70,
            "ptsDeg": 9.5,
            "mtdMm": 2.0,
            "aclCsaMm2": 38.0,
            "directContact": False,
        },
        "tracker": {
            "seed": (0.54, 0.59, 0.38, 0.70),
            "min_bh": 0.26,
            "max_bw": 0.48,
            "max_step": 0.16,
            "apex_window": (55, 72),
        },
    },
    {
        "id": "hutchinson",
        "title": "Aidan Hutchinson (#97) \u2014 Split-Stance Jump Celebration Landing",
        "subtitle": "Detroit Lions Celebration Landing \u00b7 Left Knee Hyperextension / Dynamic Overload",
        "videoPath": "videos/hutchinson_celebration.mp4",
        "athlete": {
            "name": "Aidan Hutchinson (#97)",
            "massKg": 122,
            "heightM": 2.01,
            "injuredSide": "left",
            "surface": "fieldturf",
            "shoeStiff": 42,
            "cameraView": "sagittal",
            "slowMoFactor": 0.85,
            "ptsDeg": 9.0,
            "mtdMm": 2.1,
            "aclCsaMm2": 38.0,
            "directContact": False,
        },
        "tracker": {
            "seed": (0.50, 0.42, 0.22, 0.68),
            "min_bh": 0.24,
            "max_bw": 0.38,
            "max_step": 0.14,
            "apex_window": (0, 16),
        },
    },
]


def ensure_weights(weights_dir: Path) -> tuple[Path, Path]:
    weights_dir.mkdir(parents=True, exist_ok=True)
    task_path = weights_dir / "pose_landmarker_heavy.task"
    if not task_path.exists():
        print(f"Downloading pose_landmarker_heavy.task -> {task_path}")
        urllib.request.urlretrieve(POSE_TASK_URL, str(task_path))

    yolo_path = weights_dir / "yolov8n.pt"
    if not yolo_path.exists():
        print(f"Fetching yolov8n.pt -> {yolo_path}")
        model = YOLO("yolov8n.pt")
        cwd_pt = Path("yolov8n.pt")
        if cwd_pt.exists():
            shutil.move(str(cwd_pt), str(yolo_path))
        elif getattr(model, "ckpt_path", None) and Path(model.ckpt_path).exists():
            shutil.copy2(model.ckpt_path, str(yolo_path))
    return yolo_path, task_path


def _candidate_valid(
    demo_id: str,
    f: int,
    cand: tuple[float, float, float, float, float],
    pred_state: tuple[float, float, float, float],
    tracker_cfg: dict[str, Any],
) -> bool:
    cx, cy, bw, bh, _conf = cand
    pcx, pcy, _pbw, pbh = pred_state
    if bw > tracker_cfg["max_bw"] or bh < tracker_cfg["min_bh"]:
        return False

    dist = math.hypot(cx - pcx, cy - pcy)
    if f > 0 and dist > tracker_cfg["max_step"]:
        return False

    if demo_id == "tulloch":
        if f < 108 and cx < 0.45:
            return False
        if f >= 85 and (bh > 0.66 or cy < 0.46):
            return False
        if f >= 105 and dist > 0.10:
            return False

    elif demo_id == "houston":
        if cy < 0.32:
            return False
        if 10 <= f <= 55 and cx < 0.50:
            return False

    elif demo_id == "hutchinson":
        if f < 105 and bh < 0.45:
            return False
        if f < 95 and cx > 0.58:
            return False
        if f >= 92:
            if bh > min(0.62, pbh + 0.08):
                return False
            if cy < 0.54:
                return False

    return True


def track_target_boxes(
    frames_bgr: list[np.ndarray],
    yolo: YOLO,
    demo_spec: dict[str, Any],
) -> tuple[list[list[float]], list[bool]]:
    demo_id = demo_spec["id"]
    tcfg = demo_spec["tracker"]
    seed_cx, seed_cy, seed_bw, seed_bh = tcfg["seed"]

    h, w = frames_bgr[0].shape[:2]
    pred_cx, pred_cy, pred_bw, pred_bh = seed_cx, seed_cy, seed_bw, seed_bh
    vx, vy = 0.0, 0.0

    raw_boxes: list[list[float]] = []
    occluded_flags: list[bool] = []

    for f, frame in enumerate(frames_bgr):
        res = yolo.predict(frame, classes=[0], conf=0.12, iou=0.55, verbose=False)[0]
        cands: list[tuple[float, float, float, float, float]] = []
        for b in res.boxes:
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            x1n, y1n = max(0.0, x1 / w), max(0.0, y1 / h)
            x2n, y2n = min(1.0, x2 / w), min(1.0, y2 / h)
            bw, bh = x2n - x1n, y2n - y1n
            if bw <= 0.01 or bh <= 0.01:
                continue
            cx, cy = 0.5 * (x1n + x2n), 0.5 * (y1n + y2n)
            conf = float(b.conf[0])
            cands.append((cx, cy, bw, bh, conf))

        best = None
        best_cost = float("inf")
        pred_state = (pred_cx + 0.5 * vx, pred_cy + 0.5 * vy, pred_bw, pred_bh)
        for cand in cands:
            if not _candidate_valid(demo_id, f, cand, pred_state, tcfg):
                continue
            cx, cy, bw, bh, conf = cand
            dist = math.hypot(cx - pred_state[0], cy - pred_state[1])
            cost = (
                3.2 * dist
                + 1.6 * abs(bh - pred_bh)
                + 0.8 * abs(bw - pred_bw)
                - 0.25 * conf
            )
            if cost < best_cost:
                best_cost = cost
                best = cand

        if best is not None:
            cx, cy, bw, bh, _conf = best
            if f > 0:
                vx = 0.5 * vx + 0.5 * (cx - pred_cx)
                vy = 0.5 * vy + 0.5 * (cy - pred_cy)
            pred_cx, pred_cy = cx, cy
            pred_bw = 0.65 * bw + 0.35 * pred_bw
            pred_bh = 0.65 * bh + 0.35 * pred_bh
            x1n = max(0.0, cx - 0.5 * bw)
            y1n = max(0.0, cy - 0.5 * bh)
            x2n = min(1.0, cx + 0.5 * bw)
            y2n = min(1.0, cy + 0.5 * bh)
            raw_boxes.append([x1n, y1n, x2n, y2n])
            occluded_flags.append(False)
        else:
            vx *= 0.55
            vy *= 0.55
            pred_cx = min(0.95, max(0.05, pred_cx + vx))
            pred_cy = min(0.95, max(0.05, pred_cy + vy))
            x1n = max(0.0, pred_cx - 0.5 * pred_bw)
            y1n = max(0.0, pred_cy - 0.5 * pred_bh)
            x2n = min(1.0, pred_cx + 0.5 * pred_bw)
            y2n = min(1.0, pred_cy + 0.5 * pred_bh)
            raw_boxes.append([x1n, y1n, x2n, y2n])
            occluded_flags.append(True)

    return raw_boxes, occluded_flags


def smooth_boxes_for_crop(boxes: list[list[float]], half_win: int = 2) -> list[list[float]]:
    n = len(boxes)
    out: list[list[float]] = []
    weights = [half_win + 1 - abs(k) for k in range(-half_win, half_win + 1)]
    for i in range(n):
        acc = [0.0, 0.0, 0.0, 0.0]
        wsum = 0.0
        for k, wk in zip(range(-half_win, half_win + 1), weights):
            j = min(n - 1, max(0, i + k))
            for c in range(4):
                acc[c] += wk * boxes[j][c]
            wsum += wk
        out.append([v / wsum for v in acc])
    return out


def extract_pose_frames(
    frames_bgr: list[np.ndarray],
    fps: float,
    bboxes: list[list[float]],
    occluded_flags: list[bool],
    landmarker: vision.PoseLandmarker,
) -> list[dict[str, Any]]:
    h, w = frames_bgr[0].shape[:2]
    crop_boxes = smooth_boxes_for_crop(bboxes, half_win=2)
    out_frames: list[dict[str, Any]] = []
    prev_valid_hip_y: float | None = None

    for f, (frame, bbox, crop_b, occluded) in enumerate(
        zip(frames_bgr, bboxes, crop_boxes, occluded_flags)
    ):
        bx1, by1, bx2, by2 = crop_b
        bw = max(0.08, bx2 - bx1)
        bh = max(0.14, by2 - by1)
        pad_x = 0.35 * bw
        pad_y = 0.35 * bh

        x0 = max(0, int(math.floor((bx1 - pad_x) * w)))
        y0 = max(0, int(math.floor((by1 - pad_y) * h)))
        x1 = min(w, int(math.ceil((bx2 + pad_x) * w)))
        y1 = min(h, int(math.ceil((by2 + pad_y) * h)))
        cw = max(16, x1 - x0)
        ch = max(16, y1 - y0)

        crop_rgb = cv2.cvtColor(frame[y0:y0 + ch, x0:x0 + cw], cv2.COLOR_BGR2RGB)
        # If athlete is clipped at the bottom edge of the broadcast frame (y1 == h),
        # add neutral dark bottom margin for inference only so MediaPipe still detects upper body/hips.
        extra_bot = int(0.18 * ch) if (y1 >= h - 2 and by2 > 0.88) else 0
        if extra_bot > 0:
            infer_rgb = cv2.copyMakeBorder(
                crop_rgb, 0, extra_bot, 0, 0, cv2.BORDER_CONSTANT, value=(24, 28, 34)
            )
            infer_ch = ch + extra_bot
        else:
            infer_rgb = crop_rgb
            infer_ch = ch

        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=infer_rgb)
        res = landmarker.detect(mp_img)

        lm2d = None
        lm3d = None
        if res.pose_landmarks and res.pose_world_landmarks:
            p2_all = res.pose_landmarks[0]
            p3_all = res.pose_world_landmarks[0]

            lhip = p2_all[23]
            rhip = p2_all[24]
            hip_x = (x0 + 0.5 * (lhip.x + rhip.x) * cw) / w
            hip_y = (y0 + 0.5 * (lhip.y + rhip.y) * infer_ch) / h
            tb_x1, tb_y1, tb_x2, tb_y2 = bbox
            tb_bw = max(0.05, tb_x2 - tb_x1)
            tb_bh = max(0.08, tb_y2 - tb_y1)

            in_target = (
                (tb_x1 - 0.25 * tb_bw) <= hip_x <= (tb_x2 + 0.25 * tb_bw)
                and (tb_y1 - 0.20 * tb_bh) <= hip_y <= (tb_y2 + 0.25 * tb_bh)
            )
            nose_y = (y0 + p2_all[0].y * infer_ch) / h
            ank_y = (y0 + 0.5 * (p2_all[27].y + p2_all[28].y) * infer_ch) / h
            pose_span_y = abs(ank_y - nose_y)
            occluded_false_snap = occluded and (
                pose_span_y > max(0.48, 1.30 * tb_bh)
                or ank_y < tb_y1 + 0.22 * tb_bh
                or (prev_valid_hip_y is not None and hip_y < prev_valid_hip_y - 0.14)
            )

            if in_target and not occluded_false_snap:
                lm2d = []
                lm3d = []
                vis_scale = 0.65 if occluded else 1.0
                for idx in SELECTED_MP_INDICES:
                    p2 = p2_all[idx]
                    p3 = p3_all[idx]
                    gx = (x0 + p2.x * cw) / w
                    gy = (y0 + p2.y * infer_ch) / h
                    vis2 = float(getattr(p2, "visibility", 0.0) or 0.0) * vis_scale
                    vis3 = float(getattr(p3, "visibility", vis2) or vis2) * vis_scale
                    lm2d.append([round(gx, 4), round(gy, 4), round(vis2, 4)])
                    lm3d.append([round(p3.x, 4), round(p3.y, 4), round(p3.z, 4), round(vis3, 4)])
                if not occluded:
                    prev_valid_hip_y = hip_y

        out_frames.append(
            {
                "f": f,
                "t": round(f / fps, 4),
                "bbox": [round(v, 4) for v in bbox],
                "lm2d": lm2d,
                "lm3d": lm3d,
            }
        )

    return out_frames


def _smooth_edge(arr: np.ndarray, radius: int = 1) -> np.ndarray:
    if radius <= 0 or len(arr) < 3:
        return arr.copy()
    padded = np.pad(arr, radius, mode="edge")
    if radius == 1:
        kernel = np.array([0.25, 0.50, 0.25])
    else:
        kernel = np.ones(2 * radius + 1) / (2 * radius + 1)
    return np.convolve(padded, kernel, mode="valid")


def _interp_series(vals: list[float]) -> np.ndarray:
    arr = np.array(vals, dtype=float)
    valid = np.where(np.isfinite(arr))[0]
    if len(valid) == 0:
        return np.zeros(len(arr), dtype=float)
    return np.interp(np.arange(len(arr)), valid, arr[valid])


def detect_events(
    frames: list[dict[str, Any]],
    fps: float,
    demo_spec: dict[str, Any],
) -> dict[str, int]:
    """
    Programmatically detect apexFrame, icFrame, p2EndFrame, and peakCollapseFrame
    from visibility-gated pelvis + injured-foot trajectories and knee flexion/collapse.
    """
    n = len(frames)
    demo_id = demo_spec["id"]
    athlete = demo_spec["athlete"]
    injured_side = athlete["injuredSide"]
    slow_mo = float(athlete["slowMoFactor"])
    dt_video = 1.0 / fps
    dt_real = dt_video * slow_mo

    l_hip_i, r_hip_i = 3, 4
    hip_i = l_hip_i if injured_side == "left" else r_hip_i
    knee_i = 5 if injured_side == "left" else 6
    ank_i = 7 if injured_side == "left" else 8
    toe_i = 11 if injured_side == "left" else 12

    pelv_up_raw: list[float] = []
    foot_up_raw: list[float] = []
    kflex_raw: list[float] = []

    for fr in frames:
        lm2 = fr["lm2d"]
        if lm2 is None:
            pelv_up_raw.append(np.nan)
            foot_up_raw.append(np.nan)
            kflex_raw.append(np.nan)
            continue

        if lm2[l_hip_i][2] >= 0.35 and lm2[r_hip_i][2] >= 0.35:
            pelv_up_raw.append(-0.5 * (lm2[l_hip_i][1] + lm2[r_hip_i][1]))
        else:
            pelv_up_raw.append(np.nan)

        if lm2[ank_i][2] >= 0.40 and 0.0 <= lm2[ank_i][1] <= 0.99:
            fy = (
                lm2[ank_i][1]
                if lm2[toe_i][2] < 0.40
                else 0.5 * (lm2[ank_i][1] + min(0.99, lm2[toe_i][1]))
            )
            foot_up_raw.append(-fy)
        else:
            foot_up_raw.append(np.nan)

        if lm2[hip_i][2] >= 0.35 and lm2[knee_i][2] >= 0.35 and lm2[ank_i][2] >= 0.35:
            v1 = np.array([lm2[knee_i][0] - lm2[hip_i][0], lm2[knee_i][1] - lm2[hip_i][1]])
            v2 = np.array([lm2[ank_i][0] - lm2[knee_i][0], lm2[ank_i][1] - lm2[knee_i][1]])
            n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
            if n1 > 1e-4 and n2 > 1e-4:
                cos_a = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
                kflex_raw.append(math.degrees(math.acos(cos_a)))
            else:
                kflex_raw.append(np.nan)
        else:
            kflex_raw.append(np.nan)

    pelv_up = _smooth_edge(_interp_series(pelv_up_raw), radius=1)
    foot_up = _smooth_edge(_interp_series(foot_up_raw), radius=1)
    kflex = _smooth_edge(_interp_series(kflex_raw), radius=2)
    by2 = _smooth_edge(np.array([fr["bbox"][3] for fr in frames], dtype=float), radius=2)

    a_lo, a_hi = demo_spec["tracker"]["apex_window"]
    a_hi = min(n - 2, a_hi)
    jump_score = 0.80 * foot_up + 0.20 * pelv_up
    apex_frame = int(a_lo + np.argmax(jump_score[a_lo : a_hi + 1]))

    # Camera-tilt-invariant leg vertical extension (pelvis above foot) and foot velocity
    leg_ext = pelv_up - foot_up
    vy_foot = np.gradient(foot_up, dt_real)
    ay_foot = np.gradient(vy_foot, dt_real)

    # Search landing window after apex
    ic_lo = min(n - 1, apex_frame + 3)
    ic_hi = min(
        n - 1,
        apex_frame + (int(round(0.58 * fps)) if demo_spec["athlete"]["cameraView"] == "sagittal" else int(round(0.36 * fps))),
    )

    floor_ref = float(np.percentile(foot_up[ic_lo : ic_hi + 1], 15))
    drop_span = max(1e-4, float(foot_up[apex_frame] - floor_ref))

    best_ic = ic_lo
    best_ic_score = -1e18
    ext_max = float(np.max(leg_ext[ic_lo : ic_hi + 1]))
    ext_min = float(np.min(leg_ext[apex_frame : ic_hi + 1]))
    ext_span = max(1e-4, ext_max - ext_min)

    if demo_spec["athlete"]["cameraView"] == "sagittal":
        for i in range(ic_lo, ic_hi + 1):
            drop_frac = min(1.0, max(0.0, (foot_up[apex_frame] - foot_up[i]) / drop_span))
            if drop_frac < 0.25:
                continue
            ext_norm = (leg_ext[i] - ext_min) / ext_span
            knee_ext_bonus = max(0.0, 1.0 - kflex[i] / 50.0)
            score = (ext_norm ** 2) * (0.4 + knee_ext_bonus) * (0.4 + drop_frac)
            if score > best_ic_score:
                best_ic_score = score
                best_ic = i
    else:
        # First physically valid post-apex braking peak (avoids secondary crouch or mid-air jitter)
        first_peak = None
        for i in range(ic_lo, min(n - 1, ic_hi + 1)):
            dropped_enough = (foot_up[apex_frame] - foot_up[i]) >= 0.028
            no_bounce_up = foot_up[i + 1] <= foot_up[i] + 0.006
            is_braking_peak = (
                ay_foot[i] >= ay_foot[i - 1]
                and ay_foot[i] >= ay_foot[i + 1]
                and ay_foot[i] > 0
            )
            if dropped_enough and no_bounce_up and is_braking_peak:
                first_peak = i
                break
        if first_peak is not None:
            best_ic = first_peak
        else:
            for i in range(ic_lo, ic_hi + 1):
                drop_frac = min(1.0, max(0.0, (foot_up[apex_frame] - foot_up[i]) / drop_span))
                ext_norm = (leg_ext[i] - ext_min) / ext_span
                score = max(0.0, float(ay_foot[i])) * (0.4 + drop_frac) * (0.5 + ext_norm)
                if score > best_ic_score:
                    best_ic_score = score
                    best_ic = i

    ic_frame = int(best_ic)
    p2_steps = max(1, int(math.ceil(0.050 / dt_real)))
    p2_end_frame = int(min(n - 1, ic_frame + p2_steps))

    # Peak collapse: post-P2 drop of pelvis toward bbox bottom + knee buckling
    collapse_lo = min(n - 1, p2_end_frame + 1)
    collapse_hi = min(
        n - 1,
        ic_frame + (int(round(2.4 * fps)) if demo_id == "hutchinson" else int(round(0.95 * fps))),
    )
    pelv_above_bot = by2 + pelv_up  # = by2 - pelvis_y
    pelv_drop = np.maximum(0.0, pelv_above_bot[ic_frame] - pelv_above_bot)
    if demo_id == "hutchinson":
        # Peak left-knee buckling + pelvis sinking in split-stance collapse
        collapse_score = 120.0 * pelv_drop + 1.5 * kflex
    else:
        collapse_score = 220.0 * pelv_drop + 0.4 * kflex
    peak_collapse_frame = int(collapse_lo + np.argmax(collapse_score[collapse_lo : collapse_hi + 1]))

    return {
        "apexFrame": apex_frame,
        "icFrame": ic_frame,
        "p2EndFrame": p2_end_frame,
        "peakCollapseFrame": peak_collapse_frame,
    }


def draw_verification_panel(
    frame_bgr: np.ndarray,
    frame_rec: dict[str, Any],
    label: str,
    injured_side: str,
    panel_size: tuple[int, int] = (480, 320),
) -> np.ndarray:
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]

    bbox = frame_rec["bbox"]
    if bbox is not None:
        x1, y1 = int(round(bbox[0] * w)), int(round(bbox[1] * h))
        x2, y2 = int(round(bbox[2] * w)), int(round(bbox[3] * h))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 225, 0), 3)

    lm2 = frame_rec["lm2d"]
    if lm2 is not None:
        pts: list[tuple[int, int, float]] = []
        for lm in lm2:
            pts.append((int(round(lm[0] * w)), int(round(lm[1] * h)), float(lm[2])))

        inj_indices = {3, 5, 7, 9, 11} if injured_side == "left" else {4, 6, 8, 10, 12}
        for i, j in POSE_CONNECTIONS:
            if pts[i][2] >= 0.25 and pts[j][2] >= 0.25:
                color = (0, 255, 255) if (i in inj_indices and j in inj_indices) else (255, 255, 0)
                cv2.line(canvas, (pts[i][0], pts[i][1]), (pts[j][0], pts[j][1]), color, 3)

        for idx, (px, py, vis) in enumerate(pts):
            if vis >= 0.25:
                color = (0, 255, 255) if idx in inj_indices else (255, 255, 0)
                cv2.circle(canvas, (px, py), 5, color, -1)
                cv2.circle(canvas, (px, py), 5, (0, 0, 0), 1)

    pw, ph = panel_size
    scale = min(pw / w, ph / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(canvas, (nw, nh), interpolation=cv2.INTER_AREA)
    panel = np.zeros((ph, pw, 3), dtype=np.uint8)
    ox, oy = (pw - nw) // 2, (ph - nh) // 2
    panel[oy : oy + nh, ox : ox + nw] = resized

    cv2.rectangle(panel, (0, 0), (pw, 30), (15, 20, 30), -1)
    cv2.putText(
        panel,
        label,
        (10, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return panel


def main() -> None:
    parser = argparse.ArgumentParser(description="Precompute NFL celebration ACL pose demos.")
    parser.add_argument(
        "--project-dir",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Path to MonoPoseInjuryBiomechanics/",
    )
    parser.add_argument(
        "--weights-dir",
        type=Path,
        default=Path(os.environ.get("WEIGHTS_DIR", str(DEFAULT_WEIGHTS_DIR))),
        help="External directory for yolov8n.pt and pose_landmarker_heavy.task",
    )
    parser.add_argument(
        "--verify-out",
        type=Path,
        default=DEFAULT_WEIGHTS_DIR / "verify_3demos_pose.png",
        help="Path to save 3x4 pose verification collage",
    )
    args = parser.parse_args()

    project_dir: Path = args.project_dir.resolve()
    yolo_path, task_path = ensure_weights(args.weights_dir.resolve())

    yolo = YOLO(str(yolo_path))
    mp_opts = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(task_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.20,
        min_pose_presence_confidence=0.20,
        min_tracking_confidence=0.20,
    )

    demos_out: dict[str, Any] = {}
    verify_rows: list[np.ndarray] = []

    with vision.PoseLandmarker.create_from_options(mp_opts) as landmarker:
        for spec in DEMO_SPECS:
            demo_id = spec["id"]
            video_file = project_dir / spec["videoPath"]
            cap = cv2.VideoCapture(str(video_file))
            if not cap.isOpened():
                raise RuntimeError(f"Failed to open video: {video_file}")

            fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            frames_bgr: list[np.ndarray] = []
            while True:
                ret, frm = cap.read()
                if not ret:
                    break
                frames_bgr.append(frm)
            cap.release()

            frame_count = len(frames_bgr)
            duration_sec = round(frame_count / fps, 4)

            bboxes, occluded_flags = track_target_boxes(frames_bgr, yolo, spec)
            pose_frames = extract_pose_frames(
                frames_bgr, fps, bboxes, occluded_flags, landmarker
            )
            events = detect_events(pose_frames, fps, spec)

            vis_vals = [
                lm[2]
                for fr in pose_frames
                if fr["lm2d"] is not None
                for lm in fr["lm2d"]
            ]
            detected_frames = sum(1 for fr in pose_frames if fr["lm2d"] is not None)
            mean_vis = float(np.mean(vis_vals)) if vis_vals else 0.0
            print(
                f"[{demo_id}] {frame_count} frames ({width}x{height} @ {fps:.1f}fps) | "
                f"detected={detected_frames}/{frame_count} | mean_vis={mean_vis:.3f} | "
                f"events={events}"
            )

            demos_out[demo_id] = {
                "id": demo_id,
                "title": spec["title"],
                "subtitle": spec["subtitle"],
                "videoPath": spec["videoPath"],
                "width": width,
                "height": height,
                "fps": round(fps, 3),
                "frameCount": frame_count,
                "durationSec": duration_sec,
                "athlete": spec["athlete"],
                "events": events,
                "frames": pose_frames,
            }

            row_panels = []
            for key, tag in [
                ("apexFrame", "Apex"),
                ("icFrame", "IC (P1)"),
                ("p2EndFrame", "P2 End"),
                ("peakCollapseFrame", "Collapse"),
            ]:
                fidx = events[key]
                lbl = f"{demo_id} | {tag}: f={fidx} ({fidx/fps:.2f}s)"
                row_panels.append(
                    draw_verification_panel(
                        frames_bgr[fidx],
                        pose_frames[fidx],
                        lbl,
                        spec["athlete"]["injuredSide"],
                    )
                )
            verify_rows.append(np.hstack(row_panels))

    payload = {
        "schemaVersion": "1.0",
        "coordinateStandard": "ISB_GroodSuntay_MASTER_SPECS",
        "landmarkOrder": LANDMARK_NAMES,
        "mediapipeIndices": SELECTED_MP_INDICES,
        "demos": demos_out,
    }

    out_json = project_dir / "data" / "demo_celebrations.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, separators=(",", ":"), ensure_ascii=False)

    verify_grid = np.vstack(verify_rows)
    args.verify_out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.verify_out), verify_grid)

    size_kb = out_json.stat().st_size / 1024.0
    print(f"Wrote {out_json} ({size_kb:.1f} KB)")
    print(f"Wrote {args.verify_out}")


if __name__ == "__main__":
    main()
