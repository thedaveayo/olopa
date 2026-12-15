# %% [markdown]
# # 08 · Olopa Theft Model v2: Anti-Cheating, Domain-Robust, Causal Pipeline
#
# Built against [`short_seller_spec.md`](short_seller_spec.md) and [`clean_gold_manifest.json`](clean_gold_manifest.json) (v1.1) to eliminate all diagnosed `v1` cheating vectors:
# 1. **Hip-occlusion fallback & causal kinematics (`olopa_features_v2.py`, 61 features)**: shoulder-anchored virtual-hip fallback (`GOLD_090`), 3-tap visibility-aware smoothing, 2-step causal velocities, wrist-to-body radial geometry, plus raw unsmoothed primitives (`43` dims) so training augmentation & time-reversal never double-smooth or leak `vel[:, 15] == 0`.
# 2. **Manifest-driven hygiene (`clean_gold_manifest.json` v1.1)**: honors `exclude_from_dataset` (`GOLD_014`, `GOLD_087`), `incident_id` (`GOLD_012`/`014`, `GOLD_052`/`053`), `source_group`, `theft_subspans`, `ignore_spans`, `hard_normal_spans`, `ignore_person_ids` (`clip2` id `14`), `ignore_thief_track_entire_clip` (`clip5` id `13`), and exact cut-free/ignore-free 2.0 s window validity.
# 3. **Temporal-order model (`NetV2`, ~47K params, ONNX opset 17)**: positional + multi-scale dilated TCN + 4-quarter temporal pyramid + 64-dim penultimate bottleneck `z`, trained with incident-weighted BCE, normal-only Deep CORAL domain alignment, and soft causal reversal margin.
# 4. **Honest evaluation (`>= 3` seeds + 1,000 video-block bootstrap CIs)**: validation-only threshold selection on dense `retails-val` (`>= 8 h`, zero `idxmax` on test), `>= 10 h` multi-day `retails-eval`, Tracks A (+ 6-fold LOCO), B1/B2/B3, Sanity Gates S1–S5, and apples-to-apples `olopa_theft_v1` + `STG-NF` comparison.
#
# **Promotion rule:** Exports `olopa_theft_v2.onnx` ONLY if all mandatory victory bars and Sanity Gates S1–S5 pass.

# %%
import subprocess, sys, os, io, json, time, types, pickle, zipfile, re, math, hashlib, gc
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F_nn
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression

# Install Colab dependencies (install rtmlib first, then remove CPU onnxruntime and install onnxruntime-gpu cleanly)
if torch.cuda.is_available():
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'onnx', 'pyarrow', 'yt-dlp', 'gdown', 'rtmlib'], check=True)
    subprocess.run([sys.executable, '-m', 'pip', 'uninstall', '-y', '-q', 'onnxruntime'], check=False)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--force-reinstall', '--no-deps', 'onnxruntime-gpu'], check=True)
    import onnxruntime as ort
    if hasattr(ort, 'preload_dlls'):
        try:
            ort.preload_dlls(directory='')
        except Exception:
            pass
else:
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'onnx', 'onnxruntime', 'pyarrow', 'yt-dlp', 'gdown', 'rtmlib'], check=True)
    import onnxruntime as ort

try:
    from google.colab import drive
    drive.mount('/content/drive')
    IN_COLAB = True
except Exception:
    IN_COLAB = False

OLOPA = Path('/content/drive/MyDrive/Olopa') if IN_COLAB else Path('.')
DATA_ROOT = Path('/content/drive/MyDrive/PoseLift') if IN_COLAB else Path('./PoseLift')
MODEL_DIR = OLOPA / 'models'
DS2_DIR = OLOPA / 'dataset_v2_honest'
CLIP_DIR = OLOPA / 'theft_clips'
GOLD_MP4_DIR = OLOPA / 'gold_clips'
MODEL_DIR.mkdir(parents=True, exist_ok=True)
DS2_DIR.mkdir(parents=True, exist_ok=True)
GOLD_MP4_DIR.mkdir(parents=True, exist_ok=True)

# %% [markdown]
# ## 1 · Feature Modules (`v1` for baseline `olopa_theft_v1`, `v2` for `olopa_theft_v2`)
# `FEATURE_V2_CODE` is byte-identical to `olopa_features_v2.py` so training and `demo/olopa_live.py` share exact parity.

# %%
FEATURE_V2_CODE = r'''# Olopa theft model v2: body-normalized, hip-occlusion-resilient, smoothed stick-figure features.
# Shared by notebook 08 (training) and demo/olopa_live.py (inference), ensuring exact training-serving parity.
import numpy as np

KP = 17                        # COCO-17 input keypoints (PoseLift, RetailS, RTMPose)
KEEP_KP = np.array([0, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], np.int64)  # drop eyes/ears [1..4] (144p shortcut)
N_KP = len(KEEP_KP)            # 13 retained keypoints
KEEP_FLIP = np.array([0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11], np.int64)    # left <-> right within KEEP_KP
FLIP = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]             # COCO-17 left <-> right

SHOULDERS, HIPS = [5, 6], [11, 12]
K_LWRI, K_RWRI = 5, 6          # indices inside KEEP_KP (orig 9, 10)
K_LELB, K_RELB = 3, 4          # indices inside KEEP_KP (orig 7, 8)

CONF_MIN = 0.3                 # a point below this confidence counts as "not seen"
WINDOW_S = 2.0                 # 2-second causal window
STEPS = 16                     # 16 evenly spaced moments (8 Hz, dt = 0.125 s)
MAX_GAP_S = 0.25               # max nearest-frame gap
MIN_TORSO_PX = 6.0             # lowered from 10 px for 144p / distant shoppers
MIN_SH_PX = 4.0                # minimum shoulder span for shoulder-only fallback
SH_TO_TORSO = 1.45             # empirical torso_len / shoulder_width ratio when hips are occluded

# Feature layout (N_FEAT = 61):
#   0..26  (26): smoothed (side, up) body-frame coords for KEEP_KP
#  26..39  (13): binary seen flags for KEEP_KP
#  39..41   (2): smoothed anchor motion (dx, dy) in torso lengths
#  41..51  (10): 2-step causal velocities: Lwri(2), Rwri(2), Lelb(2), Relb(2), anchor(2)
#  51..59   (8): wrist-to-body geometry & radial speed: L(d_torso, d_hip, v_rad, y_sh), R(...)
#  59..61   (2): has_hips (1 if both hips seen directly, else 0), person_seen (1 if step valid)
N_FEAT = N_KP * 2 + N_KP + 2 + 10 + 8 + 2   # = 61
N_RAW = N_KP * 2 + N_KP + 2 + 2              # = 43 (pts_raw, vis, anc_rel, has_hips, step_valid)


def _smooth_3tap(arr, mask):
    # Visibility-aware [0.25, 0.5, 0.25] binomial temporal smoothing over valid steps.
    # arr: (STEPS, ...), mask: (STEPS,) or (STEPS, K) in {0, 1}.
    S = arr.shape[0]
    m = mask
    while m.ndim < arr.ndim:
        m = m[..., None]
    w_c = 0.50 * m
    num = w_c * arr
    den = w_c.copy()
    if S > 1:
        w_l = np.zeros_like(m)
        w_l[1:] = 0.25 * m[:-1]
        num[1:] += w_l[1:] * arr[:-1]
        den[1:] += w_l[1:]
        w_r = np.zeros_like(m)
        w_r[:-1] = 0.25 * m[1:]
        num[:-1] += w_r[:-1] * arr[1:]
        den[:-1] += w_r[:-1]
    out = np.where(m > 0.5, num / np.maximum(den, 1e-6), 0.0)
    return out.astype(np.float32)


def _vel_causal(arr, mask):
    # Causal per-step velocity using 2-step diff (0.25 s) when available, else 1-step (0.125 s).
    # Suppresses 144p frame-to-frame jitter while remaining strictly causal and time-reversal antisymmetric.
    S = arr.shape[0]
    vel = np.zeros_like(arr, dtype=np.float32)
    m = mask > 0.5
    for t in range(1, S):
        if not m[t]:
            continue
        if t >= 2 and m[t - 2]:
            vel[t] = 0.5 * (arr[t] - arr[t - 2])
        elif m[t - 1]:
            vel[t] = arr[t] - arr[t - 1]
    return vel


def frame_features(kp, fallback_up=None, fallback_L=None):
    # kp: (17, 3) x, y, conf -> (rel (13, 2), vis (13,), anchor (2,), L, has_hips) or None
    kp = np.nan_to_num(np.asarray(kp, np.float32), nan=0.0)
    seen = kp[:, 2] >= CONF_MIN
    if not seen[SHOULDERS].all():
        return None
    sh = kp[SHOULDERS, :2].mean(0)
    has_hips = bool(seen[HIPS].all())
    if has_hips:
        hip = kp[HIPS, :2].mean(0)
        up_vec = sh - hip
        L = float(np.linalg.norm(up_vec))
        if L < MIN_TORSO_PX:
            return None
        up = up_vec / L
        anchor = hip
    else:
        sh_w = float(np.linalg.norm(kp[5, :2] - kp[6, :2]))
        if fallback_L is not None and fallback_L >= MIN_TORSO_PX:
            L = float(fallback_L)
        else:
            if sh_w < MIN_SH_PX:
                return None
            L = SH_TO_TORSO * sh_w
            if L < MIN_TORSO_PX:
                return None
        if fallback_up is not None:
            up = np.asarray(fallback_up, np.float32)
            nrm = float(np.linalg.norm(up))
            up = up / nrm if nrm > 1e-6 else np.array([0.0, -1.0], np.float32)
        else:
            up = np.array([0.0, -1.0], np.float32)  # image vertical up
        anchor = sh - L * up                       # virtual mid-hip keeps identical body-frame coordinates

    side = np.array([-up[1], up[0]], np.float32)
    r = kp[KEEP_KP, :2] - anchor
    rel = np.stack([r @ side, r @ up], 1) / L
    vis = seen[KEEP_KP].astype(np.float32)
    rel[vis < 0.5] = 0.0
    return rel.astype(np.float32), vis, anchor.astype(np.float32), L, has_hips


def compute_derived_features(pts_raw, vis, anchor_rel, step_valid, has_hips):
    # Pure NumPy assembly from raw per-step (STEPS, 13, 2), (STEPS, 13), (STEPS, 2), (STEPS,), (STEPS,)
    # Separated so training augmentation and unit tests match window_features identically.
    S = pts_raw.shape[0]
    pts_s = _smooth_3tap(pts_raw, vis)
    anc_s = _smooth_3tap(anchor_rel, step_valid)

    out = np.zeros((S, N_FEAT), np.float32)
    out[:, :N_KP * 2] = pts_s.reshape(S, N_KP * 2)
    out[:, N_KP * 2:N_KP * 3] = vis
    out[:, N_KP * 3:N_KP * 3 + 2] = anc_s

    # Causal velocities: L_wrist, R_wrist, L_elbow, R_elbow, anchor
    v_lw = _vel_causal(pts_s[:, K_LWRI], vis[:, K_LWRI])
    v_rw = _vel_causal(pts_s[:, K_RWRI], vis[:, K_RWRI])
    v_le = _vel_causal(pts_s[:, K_LELB], vis[:, K_LELB])
    v_re = _vel_causal(pts_s[:, K_RELB], vis[:, K_RELB])
    v_an = _vel_causal(anc_s, step_valid)
    out[:, 41:51] = np.concatenate([v_lw, v_rw, v_le, v_re, v_an], axis=1)

    # Wrist-to-body geometry & radial reach/hide speed
    wb = np.zeros((S, 8), np.float32)
    for idx_off, k_w in ((0, K_LWRI), (4, K_RWRI)):
        wv = vis[:, k_w]
        wx, wy = pts_s[:, k_w, 0], pts_s[:, k_w, 1]
        d_torso = np.hypot(wx, wy - np.clip(wy, 0.0, 1.0)) * wv
        d_hip = np.hypot(wx, wy) * wv
        v_rad = _vel_causal(d_torso, wv)
        y_sh = (wy - 1.0) * wv
        wb[:, idx_off:idx_off + 4] = np.stack([d_torso, d_hip, v_rad, y_sh], axis=1)
    out[:, 51:59] = wb
    out[:, 59] = has_hips
    out[:, 60] = step_valid
    return out


def window_features_with_raw(track, t_end):
    # Returns (x2 (STEPS, 61), raw (STEPS, 43)) or None.
    if not track:
        return None
    times = np.fromiter((s for s, _ in track), float, len(track))
    targets = t_end - WINDOW_S + WINDOW_S * (np.arange(STEPS) + 0.5) / STEPS

    # Pass 1: sample nearest frame per step and gather hip-seen frames for stable fallback up/L
    sampled = [None] * STEPS
    hip_ups, hip_Ls = [], []
    for i, s in enumerate(targets):
        j = int(np.searchsorted(times, s))
        best = None
        for k in (j - 1, j):
            if 0 <= k < len(times) and abs(times[k] - s) <= MAX_GAP_S and (best is None or abs(times[k] - s) < abs(times[best] - s)):
                best = k
        if best is None:
            continue
        kp = np.nan_to_num(np.asarray(track[best][1], np.float32), nan=0.0)
        sampled[i] = kp
        seen = kp[:, 2] >= CONF_MIN
        if seen[SHOULDERS + HIPS].all():
            up_v = kp[SHOULDERS, :2].mean(0) - kp[HIPS, :2].mean(0)
            L = float(np.linalg.norm(up_v))
            if L >= MIN_TORSO_PX:
                hip_ups.append(up_v / L)
                hip_Ls.append(L)

    fallback_up = None
    fallback_L = None
    if hip_ups:
        u_mean = np.mean(hip_ups, axis=0)
        nrm = float(np.linalg.norm(u_mean))
        if nrm > 1e-6:
            fallback_up = (u_mean / nrm).astype(np.float32)
        fallback_L = float(np.median(hip_Ls))

    # Pass 2: extract body-normalized per-step frames (with shoulder-anchored fallback when hips missing)
    pts_raw = np.zeros((STEPS, N_KP, 2), np.float32)
    vis = np.zeros((STEPS, N_KP), np.float32)
    anchors = [None] * STEPS
    lens = []
    has_hips = np.zeros(STEPS, np.float32)
    step_valid = np.zeros(STEPS, np.float32)

    for i, kp in enumerate(sampled):
        if kp is None:
            continue
        f = frame_features(kp, fallback_up=fallback_up, fallback_L=fallback_L)
        if f is None:
            continue
        rel, v, anc, L, hh = f
        pts_raw[i] = rel
        vis[i] = v
        anchors[i] = anc
        lens.append(L)
        has_hips[i] = 1.0 if hh else 0.0
        step_valid[i] = 1.0

    if len(lens) < STEPS / 2:
        return None

    ref = np.median([a for a in anchors if a is not None], axis=0)
    Lm = float(np.median(lens))
    anc_rel = np.zeros((STEPS, 2), np.float32)
    for i, a in enumerate(anchors):
        if a is not None:
            anc_rel[i] = (a - ref) / Lm

    x2 = compute_derived_features(pts_raw, vis, anc_rel, step_valid, has_hips)
    raw = np.concatenate([
        pts_raw.reshape(STEPS, N_KP * 2),
        vis,
        anc_rel,
        has_hips[:, None],
        step_valid[:, None],
    ], axis=1).astype(np.float32)
    return x2, raw


def window_features(track, t_end):
    # track: [(time in s, kp (17, 3))] sorted by time.
    # Returns (STEPS, N_FEAT) float32 for WINDOW_S ending at t_end, or None if < STEPS/2 valid steps.
    res = window_features_with_raw(track, t_end)
    return None if res is None else res[0]


def mirror_raw(raw):
    # Exact left-right mirror of raw unsmoothed (..., STEPS, N_RAW)
    y = np.array(raw, np.float32, copy=True)
    lead = y.shape[:-1]
    rel = y[..., :N_KP * 2].reshape(*lead, N_KP, 2)[..., KEEP_FLIP, :]
    rel[..., 0] *= -1.0
    y[..., :N_KP * 2] = rel.reshape(*lead, N_KP * 2)
    y[..., N_KP * 2:N_KP * 3] = y[..., N_KP * 2:N_KP * 3][..., KEEP_FLIP]
    y[..., N_KP * 3] *= -1.0
    return y


def mirror(x):
    # Exact left-right mirror of (..., STEPS, N_FEAT).
    y = np.array(x, np.float32, copy=True)
    lead = y.shape[:-1]
    rel = y[..., :N_KP * 2].reshape(*lead, N_KP, 2)[..., KEEP_FLIP, :]
    rel[..., 0] *= -1.0
    y[..., :N_KP * 2] = rel.reshape(*lead, N_KP * 2)
    y[..., N_KP * 2:N_KP * 3] = y[..., N_KP * 2:N_KP * 3][..., KEEP_FLIP]
    y[..., N_KP * 3] *= -1.0                        # anchor dx

    # Velocities 41..51: swap L/R wrist (41:43 <-> 43:45), L/R elbow (45:47 <-> 47:49), negate vx
    v = y[..., 41:51].copy()
    y[..., 41:43] = v[..., 2:4]; y[..., 41] *= -1.0
    y[..., 43:45] = v[..., 0:2]; y[..., 43] *= -1.0
    y[..., 45:47] = v[..., 6:8]; y[..., 45] *= -1.0
    y[..., 47:49] = v[..., 4:6]; y[..., 47] *= -1.0
    y[..., 49] *= -1.0                              # anchor vx

    # Wrist-to-body 51..59: swap L (51..55) <-> R (55..59); scalar distances & radial speeds are sign-invariant
    wb = y[..., 51:59].copy()
    y[..., 51:55] = wb[..., 4:8]
    y[..., 55:59] = wb[..., 0:4]
    return y
'''

F2 = types.ModuleType('olopa_features_v2')
exec(FEATURE_V2_CODE, F2.__dict__)
sys.modules['olopa_features_v2'] = F2

F1 = None
if (MODEL_DIR / 'olopa_features.py').exists():
    F1 = types.ModuleType('olopa_features')
    exec((MODEL_DIR / 'olopa_features.py').read_text(encoding='utf-8'), F1.__dict__)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Device: {DEVICE} | ORT providers: {ort.get_available_providers()} | F2 N_FEAT={F2.N_FEAT}, N_RAW={F2.N_RAW} | F1={F1 is not None}')

# %% [markdown]
# ## 2 · Manifest Ingestion (`clean_gold_manifest.json` v1.1), `>=360p` yt-dlp Refetch, & T4 GPU RTMPose

# %%
FPS_PL = 15
PROC_FPS = 10
DET_EVERY = 5
STRIDE_S = 0.25
PAD_S = 2.0
STG_PAD_S = 0.5
CLIP_S = 10.0
EVAL_HOURS_TARGET = 10.5     # >= 10.0 camera-hours across >= 3 distinct full days
VAL_HOURS_TARGET = 8.0       # >= 2 distinct full days at dense stride=0.25 for val-only thresholding
SEEDS = [0, 1, 2, 3, 4]      # 5 seeds (min 3; median seed exported)

def resolve_manifest_path():
    for p in [
        OLOPA / 'clean_gold_manifest.json',
        OLOPA / 'data_sourcing' / 'clean_gold_manifest.json',
        Path('clean_gold_manifest.json'),
    ]:
        if p.exists():
            return p
    raise FileNotFoundError('clean_gold_manifest.json not found in MyDrive/Olopa or local directory.')

MANIFEST = json.loads(resolve_manifest_path().read_text(encoding='utf-8'))
assert MANIFEST.get('schema_version') == '1.1', f"Unexpected manifest schema {MANIFEST.get('schema_version')}"
ACTIVE_CLIPS = [c for c in MANIFEST['clips'] if not c.get('exclude_from_dataset', False)]
print(f"Loaded manifest v{MANIFEST['schema_version']}: {len(ACTIVE_CLIPS)} active clips (excluded: {MANIFEST['summary']['excluded_entries']})")

def macro_group_of(src_grp):
    if src_grp == 'us_chain_a':
        return 'G2'
    if src_grp.startswith('social_'):
        return 'G3'
    if src_grp in ('wa_store_01', 'wa_store_02', 'wa_store_03'):
        return 'G4'
    if src_grp in ('ke_clip_01', 'ke_clip_02'):
        return 'G4_KE'
    if src_grp == 'uk_clip_01':
        return 'G5'
    return 'G1'

def detect_scene_cuts(mp4_path):
    p = subprocess.run(
        ['ffmpeg', '-hide_banner', '-i', str(mp4_path), '-vf', "select='gt(scene,0.35)',showinfo", '-f', 'null', '-'],
        capture_output=True, text=True
    )
    return [round(float(m.group(1)), 3) for m in re.finditer(r'pts_time:([0-9.]+)', p.stderr)]

def kp_box(kp, shape, conf_min=0.3, grow=0.25):
    pts = kp[kp[:, 2] >= conf_min, :2]
    if len(pts) < 3:
        pts = kp[:, :2]
    (x1, y1), (x2, y2) = pts.min(0), pts.max(0)
    dx, dy = (x2 - x1) * grow + 10, (y2 - y1) * grow + 10
    return [max(0, x1 - dx), max(0, y1 - dy), min(shape[1] - 1, x2 + dx), min(shape[0] - 1, y2 + dy)]

def iou_box(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)

def _active_extract_windows(clip_entry):
    # Extract poses across theft_subspans (+-3s) and hard_normal_spans (+-1s) to cut Colab GPU time without skipping needed tracks
    spans = []
    for a, b in (clip_entry.get('theft_subspans') or []):
        spans.append((max(0.0, a - 3.0), b + 3.0))
    for a, b in (clip_entry.get('hard_normal_spans') or []):
        spans.append((max(0.0, a - 1.0), b + 1.0))
    if not spans:
        return None
    spans.sort()
    merged = [list(spans[0])]
    for a, b in spans[1:]:
        if a <= merged[-1][1] + 2.0:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return [tuple(x) for x in merged]

def extract_rtmpose_video(mp4_path, body, keep_spans=None):
    import cv2
    cap = cv2.VideoCapture(str(mp4_path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, round(src_fps / PROC_FPS))
    tracks, frames = {}, {}
    next_id, idx, n_proc, prev, was_in = 0, 0, 0, [], False
    while True:
        ok, img = cap.read()
        if not ok:
            break
        idx += 1
        if (idx - 1) % step:
            continue
        now = (idx - 1) / src_fps
        in_span = True if keep_spans is None else any(a <= now <= b for a, b in keep_spans)
        if not in_span:
            if was_in:
                prev = []; tracks = {}  # reset tracker across skipped spans so IDs don't bridge gaps
            was_in = False
            n_proc += 1
            continue
        was_in = True

        if n_proc % DET_EVERY == 0 or not prev:
            boxes = np.asarray(body.det_model(img)).reshape(-1, 4)
        else:
            boxes = np.array([kp_box(p['kpts'], img.shape, F2.CONF_MIN) for p in prev]).reshape(-1, 4)
        people = []
        frames[n_proc] = []
        if len(boxes):
            kps, confs = body.pose_model(img, bboxes=boxes)
            live = {pid: tb for pid, tb in tracks.items() if now - tb[1] <= 1.0}
            pairs = sorted(((iou_box(b, live[pid][0]), k, pid) for k, b in enumerate(boxes) for pid in live), reverse=True)
            assigned, used = {}, set()
            for o, k, pid in pairs:
                if o >= 0.3 and k not in assigned and pid not in used:
                    assigned[k] = pid; used.add(pid)
            for k, b in enumerate(boxes):
                if k not in assigned:
                    assigned[k] = next_id; next_id += 1
                tracks[assigned[k]] = (b, now)
                kp = np.c_[kps[k], confs[k]].astype(np.float32)
                people.append({'pid': assigned[k], 'box': b, 'kpts': kp})
                frames[n_proc].append({'pid': int(assigned[k]), 'bbox': np.array([b[0], b[1], b[2]-b[0], b[3]-b[1]]), 'kpts': kp})
        prev, n_proc = people, n_proc + 1
    cap.release()
    return {'name': mp4_path.stem, 'fps': src_fps / step, 'frames': frames, 'source': 'manifest'}

def resolve_clip_mp4(clip_entry):
    # Locate Drive mp4; if colab_action requests >=360p YouTube refetch, attempt yt-dlp <=480p with Drive fallback
    drive_rel = clip_entry.get('drive_target_path') or ''
    fname = Path(drive_rel).name if drive_rel else f"{clip_entry['clip_id']}.mp4"
    local_rel = clip_entry.get('local_mp4_path') or ''
    cands = [
        OLOPA / drive_rel.replace('MyDrive/Olopa/', '') if drive_rel else None,
        OLOPA / 'gold_bundle' / 'mp4' / f"{clip_entry['clip_id']}.mp4",
        GOLD_MP4_DIR / fname,
        CLIP_DIR / fname,
        Path(local_rel) if local_rel else None,
    ]
    local_mp4 = next((p for p in cands if p is not None and p.exists()), None)
    if clip_entry.get('colab_action') == 'refetch_ge360p_in_colab_from_url' and clip_entry.get('url'):
        hq_path = DS2_DIR / 'hq_mp4' / f"{clip_entry['clip_id']}_hq.mp4"
        hq_path.parent.mkdir(parents=True, exist_ok=True)
        if not hq_path.exists():
            cmd = [
                'yt-dlp', '-q', '--no-warnings',
                '-f', 'bestvideo[height>=360][height<=480][ext=mp4]+bestaudio[ext=m4a]/best[height>=360][height<=480][ext=mp4]/best[height<=480]',
                '--merge-output-format', 'mp4', '-o', str(hq_path), clip_entry['url']
            ]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0 and hq_path.exists():
                hq_path.unlink(missing_ok=True)
        if hq_path.exists() and hq_path.stat().st_size > 10000:
            return hq_path, True
    return local_mp4, False

def load_or_extract_manifest_poses():
    pose_cache = DS2_DIR / 'manifest_poses_10fps.pkl'
    cuts_cache = DS2_DIR / 'manifest_cuts.json'
    poses = pickle.load(open(pose_cache, 'rb')) if pose_cache.exists() else {}
    cuts_map = json.loads(cuts_cache.read_text(encoding='utf-8')) if cuts_cache.exists() else {}

    need_pose = []
    for c in ACTIVE_CLIPS:
        cid = c['clip_id']
        if c['dataset_tier'] == 'original_social':
            p_pkl = CLIP_DIR / 'pose' / f'{cid}.pkl'
            if cid not in poses and p_pkl.exists():
                v = pickle.load(open(p_pkl, 'rb'))
                v['source'] = 'clip'
                poses[cid] = v
                cuts_map[cid] = c.get('all_scene_cuts') or []
            continue
        if cid not in poses:
            need_pose.append(c)

    if need_pose:
        from rtmlib import Body
        rtm_dev = 'cuda' if (torch.cuda.is_available() and 'CUDAExecutionProvider' in ort.get_available_providers()) else 'cpu'
        body = Body(mode='balanced', backend='onnxruntime', device=rtm_dev)
        print(f'Extracting RTMPose ({rtm_dev}) for {len(need_pose)} manifest clips...')
        for i, c in enumerate(need_pose):
            cid = c['clip_id']
            mp4, is_hq = resolve_clip_mp4(c)
            if mp4 is None or not mp4.exists():
                print(f'  WARNING: missing mp4 for {cid}')
                continue
            spans = _active_extract_windows(c)
            poses[cid] = extract_rtmpose_video(mp4, body, keep_spans=spans)
            if is_hq or c.get('all_scene_cuts') is None:
                cuts_map[cid] = detect_scene_cuts(mp4)
            else:
                cuts_map[cid] = c.get('all_scene_cuts') or []
            if (i + 1) % 5 == 0 or (i + 1) == len(need_pose):
                print(f'  RTMPose progress: {i + 1}/{len(need_pose)}')
                pickle.dump(poses, open(pose_cache, 'wb'))
                cuts_cache.write_text(json.dumps(cuts_map, indent=1), encoding='utf-8')
    else:
        pickle.dump(poses, open(pose_cache, 'wb'))
        cuts_cache.write_text(json.dumps(cuts_map, indent=1), encoding='utf-8')
    return poses, cuts_map

MANIFEST_POSES, MANIFEST_CUTS = load_or_extract_manifest_poses()
print(f'Loaded poses for {len(MANIFEST_POSES)}/{len(ACTIVE_CLIPS)} active manifest clips.')

# %% [markdown]
# ## 3 · Candidate Thief-PID Ranking & `thief_check` Contact Grids (`gold_thief_ids.json`)
# Automatically ranks candidate `pid`s inside `theft_subspans` on multi-person gold clips using wrist-to-body hiding kinematics, auto-verifies strictly single-track clips (`len(active_pids) == 1`), renders compact `gold_thief_check_sheet_XX.jpg` grids into `DS2_DIR / 'thief_check/'`, and honors confirmed `gold_thief_ids.json` (zero `everyone in view` fallback!).

# %%
def _body_coords_quick(kp):
    seen = kp[:, 2] >= 0.3
    if not seen[[5, 6]].all():
        return None
    sh = kp[[5, 6], :2].mean(0)
    if seen[[11, 12]].all():
        hip = kp[[11, 12], :2].mean(0)
        up = sh - hip; L = float(np.linalg.norm(up))
        if L < 6.0: return None
        up = up / L
    else:
        sh_w = float(np.linalg.norm(kp[5, :2] - kp[6, :2]))
        L = 1.45 * sh_w
        if L < 6.0: return None
        up = np.array([0.0, -1.0], np.float32); hip = sh - L * up
    side = np.array([-up[1], up[0]], np.float32)
    out = []
    for j in (9, 10):
        if seen[j]:
            r = kp[j, :2] - hip
            out.append((abs(float(r @ side)) / L, float(r @ up) / L))
    return out

def rank_candidate_thief_pids(clip_entry, pose_dict):
    subs = clip_entry.get('theft_subspans') or []
    ign_pids = set(clip_entry.get('ignore_person_ids') or [])
    fps = pose_dict['fps']
    per_pid = defaultdict(list)
    for t_idx, people in pose_dict['frames'].items():
        sec = t_idx / fps
        if any(a - 1.0 <= sec <= b + 1.0 for a, b in subs):
            for p in people:
                if p['pid'] in ign_pids:
                    continue
                bc = _body_coords_quick(p['kpts'])
                per_pid[p['pid']].append((sec, bc))
    scores = {}
    for pid, obs in per_pid.items():
        # Score by presence inside theft_subspans + reach-away-then-tuck transition energy
        in_sub = sum(1 for s, _ in obs if any(a <= s <= b for a, b in subs))
        if in_sub == 0:
            continue
        dists = [max(s_v for s_v, _ in bc) for _, bc in obs if bc]
        reach_var = (max(dists) - min(dists)) if len(dists) >= 3 else 0.0
        has_away = any(d >= 0.55 for d in dists)
        has_tuck = any(d <= 0.45 for d in dists)
        scores[pid] = float(in_sub) + 15.0 * reach_var + (20.0 if (has_away and has_tuck) else 0.0)
    return sorted(scores.keys(), key=lambda pid: scores[pid], reverse=True)

REQUIRE_ALL_THIEF_IDS = True
ALLOW_SKIP_UNVERIFIED = False

def build_thief_id_map_and_sheets():
    import cv2
    manual_path = OLOPA / 'gold_thief_ids.json'
    if not manual_path.exists() and Path('gold_thief_ids.json').exists():
        manual_path = Path('gold_thief_ids.json')
    manual_ids = json.loads(manual_path.read_text(encoding='utf-8')) if manual_path.exists() else {}

    tc_dir = DS2_DIR / 'thief_check'
    tc_dir.mkdir(parents=True, exist_ok=True)
    verified_map, proposed_map = {}, {}
    tiles_for_sheets = []

    for c in ACTIVE_CLIPS:
        cid = c['clip_id']
        if cid not in MANIFEST_POSES:
            continue
        if cid in manual_ids:
            verified_map[cid] = {int(x) for x in manual_ids[cid]}
            continue
        if c.get('thief_ids') and not c.get('require_single_track_check', False):
            verified_map[cid] = {int(x) for x in c['thief_ids']}
            continue

        ranked = rank_candidate_thief_pids(c, MANIFEST_POSES[cid])
        if len(ranked) == 1:
            # Unambiguous single track inside theft_subspans
            verified_map[cid] = {int(ranked[0])}
            proposed_map[cid] = [int(ranked[0])]
        elif len(ranked) > 1:
            proposed_map[cid] = [int(ranked[0])]
            # Still left out (masked -1) until manually confirmed in gold_thief_ids.json; render check strip!
            mp4, _ = resolve_clip_mp4(c)
            if mp4 is not None and mp4.exists():
                subs = c.get('theft_subspans') or []
                mid_s = 0.5 * (subs[0][0] + subs[0][1]) if subs else 0.0
                cap = cv2.VideoCapture(str(mp4))
                cap.set(cv2.CAP_PROP_POS_MSEC, mid_s * 1000.0)
                ok, img = cap.read(); cap.release()
                if ok:
                    v = MANIFEST_POSES[cid]
                    if v['frames']:
                        t_near = min(v['frames'], key=lambda f: abs(f / v['fps'] - mid_s))
                        for p in v['frames'][t_near]:
                            x, y, w, h = p['bbox'].astype(int)
                            is_top = (p['pid'] == ranked[0])
                            col = (0, 0, 255) if is_top else (180, 180, 180)
                            cv2.rectangle(img, (x, y), (x + w, y + h), col, 3 if is_top else 1)
                            cv2.putText(img, f"id {p['pid']}{'*' if is_top else ''}", (x, max(20, y - 6)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 2)
                    cv2.putText(img, f"{cid} @{mid_s:.1f}s top={ranked[:3]}", (8, 28),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
                    tiles_for_sheets.append(cv2.resize(img, (480, 270)))

    # Save compact 3x4 verification contact sheets for multi-person unconfirmed clips
    for s_idx in range(0, len(tiles_for_sheets), 12):
        batch = tiles_for_sheets[s_idx:s_idx + 12]
        while len(batch) < 12:
            batch.append(np.zeros((270, 480, 3), np.uint8))
        grid = np.vstack([np.hstack(batch[r:r + 4]) for r in range(0, 12, 4)])
        cv2.imwrite(str(tc_dir / f'gold_thief_check_sheet_{s_idx // 12:02d}.jpg'), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
    (DS2_DIR / 'gold_thief_ids_proposed.json').write_text(json.dumps(proposed_map, indent=1), encoding='utf-8')
    print(f'Thief IDs: {len(verified_map)} verified clips (incl. single-track) | {len(tiles_for_sheets)} multi-person unconfirmed strips saved to {tc_dir}')
    if REQUIRE_ALL_THIEF_IDS and len(tiles_for_sheets) > 0 and not ALLOW_SKIP_UNVERIFIED:
        raise RuntimeError(
            f'ACTION REQUIRED: {len(tiles_for_sheets)} multi-person clips need visual ID confirmation. '
            f'Review {tc_dir}/gold_thief_check_sheet_*.jpg, copy/edit {DS2_DIR}/gold_thief_ids_proposed.json -> '
            f'{OLOPA}/gold_thief_ids.json, and re-run (or set ALLOW_SKIP_UNVERIFIED = True to mask them -1).'
        )
    return verified_map

VERIFIED_THIEF_IDS = build_thief_id_map_and_sheets()
THIEF_HASH = hashlib.sha256(json.dumps(
    {'schema': MANIFEST.get('schema_version'), 'ids': {k: sorted(v) for k, v in sorted(VERIFIED_THIEF_IDS.items())}},
    sort_keys=True
).encode('utf-8')).hexdigest()[:16]
print('THIEF_HASH:', THIEF_HASH)

# %% [markdown]
# ## 4 · Unified Clean Window Builder (`X2` 61-dim + `RAW` 43-dim + `X1` 54-dim + `>= 10 h` RetailS)
# Enforces the exact manifest window cut rule and saves `s3_raw_tracks.pkl` for real raw-track `S3` hip-occlusion testing.

# %%
def runs(mask):
    d = np.diff(np.r_[0, mask.astype(int), 0])
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))

def tracks_of(v):
    tr = defaultdict(list)
    for t in sorted(v['frames']):
        sec = t / v['fps']
        for p in v['frames'][t]:
            tr[p['pid']].append((sec, p['kpts']))
    return tr

def load_poselift():
    pkl_dir = DATA_ROOT / 'Pickle_files'
    label_files = {p.stem: p for p in (pkl_dir / 'GT').glob('*.npy')}
    vids = {}
    for pkl_path in sorted(pkl_dir.glob('T*/*.pkl')):
        with open(pkl_path, 'rb') as f:
            raw = pickle.load(f)
        frames = {}
        for t, people in raw.items():
            frames[t] = []
            for pid, (box, kp) in people.items():
                kp = np.asarray(kp, np.float32)[:, [1, 0, 2]]
                kp[:, 2] = np.nan_to_num(kp[:, 2], nan=0.0)
                x1, y1, x2, y2 = np.asarray(box, np.float32)
                frames[t].append({'pid': int(pid), 'bbox': np.array([x1, y1, x2 - x1, y2 - y1]), 'kpts': kp})
        labels = np.load(label_files[pkl_path.stem]).astype(int) if pkl_path.stem in label_files else None
        vids[pkl_path.stem] = {'name': pkl_path.stem, 'fps': FPS_PL, 'frames': frames, 'labels': labels,
                               'source': 'poselift-test' if labels is not None else 'poselift-train',
                               'cam': int(pkl_path.stem.split('_')[0])}
    return vids

def build_all_windows():
    cache_path = DS2_DIR / 'windows_v2_all.npz'
    meta_path = DS2_DIR / 'windows_v2_meta.parquet'
    events_path = DS2_DIR / 'events_v2.json'
    s3_tracks_path = DS2_DIR / 's3_raw_tracks.pkl'
    if cache_path.exists() and meta_path.exists() and events_path.exists() and s3_tracks_path.exists():
        ev_info = json.loads(events_path.read_text(encoding='utf-8'))
        if ev_info.get('thief_hash') == THIEF_HASH:
            data = np.load(cache_path, allow_pickle=False)
            df = pd.read_parquet(meta_path)
            return data['X2'].astype(np.float32), data['RAW'].astype(np.float32), data['X1'].astype(np.float32), df, ev_info
        print(f'THIEF_HASH changed ({ev_info.get("thief_hash")} -> {THIEF_HASH}); invalidating cached windows...')

    pl_vids = load_poselift()
    X2_list, RAW_list, X1_list, meta = [], [], [], []
    zero_v1 = np.zeros((F2.STEPS, F1.N_FEAT if F1 else 54), np.float32)
    s3_tracks = {}

    def push_win(tr, t_end, row_dict):
        res = F2.window_features_with_raw(tr, t_end)
        if res is None:
            return
        x2, raw = res
        x1 = F1.window_features(tr, t_end) if F1 else None
        X2_list.append(x2.astype(np.float16))
        RAW_list.append(raw.astype(np.float16))
        X1_list.append((x1 if x1 is not None else zero_v1).astype(np.float16))
        row_dict['v1_valid'] = int(x1 is not None)
        meta.append(row_dict)

    # 4a. PoseLift
    pl_events = []
    pl_train_hours = 0.0
    for name, v in pl_vids.items():
        if v['source'] == 'poselift-train':
            pl_train_hours += len(v['frames']) / FPS_PL / 3600.0
        else:
            for a, b in runs(v['labels'] == 1):
                pl_events.append((name, a / FPS_PL, b / FPS_PL, None))
        tr_map = tracks_of(v)
        if v['source'] == 'poselift-test':
            s3_tracks[name] = {
                'source': 'poselift-test',
                'tracks': {
                    str(pid): (
                        np.array([s for s, _ in tr], np.float32),
                        np.stack([kp for _, kp in tr]).astype(np.float16)
                    ) for pid, tr in tr_map.items() if tr
                }
            }
        for pid, tr in tr_map.items():
            start, end = tr[0][0] + F2.WINDOW_S, tr[-1][0]
            for t_end in np.arange(start, end + 1e-6, STRIDE_S):
                c = t_end - F2.WINDOW_S / 2.0
                if v['source'] == 'poselift-train':
                    y = 0
                else:
                    lab, fc = v['labels'], int(round(c * FPS_PL))
                    if fc >= len(lab):
                        y = -1
                    elif lab[fc] == 1:
                        y = 1
                    else:
                        y = -1 if lab[max(0, int((c - 1) * FPS_PL)):int((c + 1) * FPS_PL) + 1].any() else 0
                push_win(tr, t_end, dict(
                    video=name, source=v['source'], domain='AlphaPose', group='G1', source_group='uncc_us_store',
                    incident=f'INC_{name}', cam=v['cam'], day='pl', pid=str(pid),
                    t_end=round(float(t_end), 3), label=int(y), is_eval_normal=0
                ))
    del pl_vids; gc.collect()

    # 4b. All active manifest clips (gold + reviewed keep + original_social)
    manifest_events = []
    manifest_min = {}
    rtm_norm_hours_by_vid = {}
    for c_entry in ACTIVE_CLIPS:
        cid = c_entry['clip_id']
        if cid not in MANIFEST_POSES:
            continue
        v = MANIFEST_POSES[cid]
        src_grp = c_entry['source_group']
        m_grp = macro_group_of(src_grp)
        inc_id = c_entry['incident_id']
        cuts = MANIFEST_CUTS.get(cid, c_entry.get('all_scene_cuts') or [])
        subs = c_entry.get('theft_subspans') or []
        igns = c_entry.get('ignore_spans') or []
        hn_spans = c_entry.get('hard_normal_spans')  # None for original_social; list for gold/reviewed keep
        ign_pids = set(str(x) for x in (c_entry.get('ignore_person_ids') or []))
        ign_entire = bool(c_entry.get('ignore_thief_track_entire_clip', False))
        t_pids = VERIFIED_THIEF_IDS.get(cid)
        t_pids_str = {str(x) for x in t_pids} if t_pids is not None else None
        manifest_min[cid] = float(c_entry.get('duration_sec') or (len(v['frames']) / v['fps'])) / 60.0

        # Track confirmed normal duration for S2 RTMPose FA rate
        if hn_spans is None:
            rtm_norm_hours_by_vid[cid] = manifest_min[cid] / 60.0 if not ign_entire else 0.0
        else:
            rtm_norm_hours_by_vid[cid] = sum(max(0.0, b - a) for a, b in hn_spans) / 3600.0

        # Register event-level GT (clip6 = 2 separate events; clip1 & all others = 1 coarse incident span, filtered by thief_pids)
        if t_pids_str is not None and subs:
            raw_sp = c_entry.get('raw_theft_span')
            if cid == 'clip6':
                for a, b in subs:
                    manifest_events.append((cid, float(a), float(b), list(t_pids_str), m_grp))
            elif raw_sp and len(raw_sp) == 2:
                manifest_events.append((cid, float(raw_sp[0]), float(raw_sp[1]), list(t_pids_str), m_grp))
            else:
                manifest_events.append((cid, float(subs[0][0]), float(subs[-1][1]), list(t_pids_str), m_grp))

        tr_map = tracks_of(v)
        if m_grp == 'G3':
            s3_tracks[cid] = {
                'source': 'clip',
                'tracks': {
                    str(pid): (
                        np.array([s for s, _ in tr], np.float32),
                        np.stack([kp for _, kp in tr]).astype(np.float16)
                    ) for pid, tr in tr_map.items() if tr
                }
            }

        # Build continuous cut-free, ignore-free time intervals for this clip
        t_max_clip = float(c_entry.get('duration_sec') or 1e6)
        cut_pts = sorted({0.0, t_max_clip} | {float(ct) for ct in cuts if 0.0 < ct < t_max_clip})
        raw_segs = [(cut_pts[i], cut_pts[i + 1]) for i in range(len(cut_pts) - 1) if cut_pts[i + 1] - cut_pts[i] >= 0.5]
        clean_segs = []
        for sa, sb in raw_segs:
            cur = [(sa, sb)]
            for ia, ib in igns:
                nxt = []
                for xa, xb in cur:
                    if ib <= xa or ia >= xb:
                        nxt.append((xa, xb))
                    else:
                        if ia > xa + 0.5: nxt.append((xa, ia))
                        if ib < xb - 0.5: nxt.append((ib, xb))
                cur = nxt
            clean_segs.extend(cur)

        for pid, tr in tr_map.items():
            spid = str(pid)
            if spid in ign_pids:
                continue
            for sa, sb in clean_segs:
                seg_tr = [(sec, kp) for sec, kp in tr if sa - 1e-4 <= sec <= sb + 1e-4]
                if not seg_tr or seg_tr[-1][0] - seg_tr[0][0] < 1.0:
                    continue
                # For cut-bounded segments >= 2s, keep strict [sa+2, sb]; for 1..2s theft segments (e.g. GOLD_071), clip track to [sa, sb]
                has_sub = any(max(sa, a) < min(sb, b) for a, b in subs)
                if sb - sa >= F2.WINDOW_S:
                    t_lo, t_hi = max(sa + F2.WINDOW_S, seg_tr[0][0] + F2.WINDOW_S), min(sb, seg_tr[-1][0])
                elif has_sub:
                    t_lo = sa + F2.WINDOW_S / 2.0 + 0.25
                    t_hi = sb + F2.WINDOW_S / 2.0 - 0.25
                else:
                    continue
                for t_end in np.arange(t_lo, t_hi + 1e-6, STRIDE_S):
                    w_start, w_end = t_end - F2.WINDOW_S, t_end
                    mid = t_end - F2.WINDOW_S / 2.0
                    if ign_entire and t_pids_str is not None and spid in t_pids_str:
                        y = -1
                    elif any(a <= mid <= b for a, b in subs):
                        y = 1 if (t_pids_str is not None and spid in t_pids_str) else -1
                    elif sb - sa < F2.WINDOW_S:
                        continue
                    else:
                        near_bad = any(a - 2.0 <= mid <= b + 2.0 for a, b in subs) or any(a - 2.0 <= mid <= b + 2.0 for a, b in igns)
                        if near_bad:
                            y = -1
                        elif hn_spans is None:
                            y = 0
                        elif any(ha <= w_start + 1e-4 and w_end - 1e-4 <= hb for ha, hb in hn_spans):
                            y = 0
                        else:
                            y = -1

                    push_win(seg_tr, t_end, dict(
                        video=cid, source=c_entry['dataset_tier'], domain='RTMPose', group=m_grp,
                        source_group=src_grp, incident=inc_id, cam=0, day=cid, pid=spid,
                        t_end=round(float(t_end), 3), label=int(y), is_eval_normal=0
                    ))

    # 4c. RetailS (>= 10 h eval E, >= 8 h dense val, day-disjoint pool, staged)
    zip_path = Path('/content/drive/MyDrive/RetailS/RetailS-Zip.zip')
    if not zip_path.exists():
        zip_path = OLOPA / 'RetailS-Zip.zip'
    if not zip_path.exists():
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(['gdown', '--fuzzy', 'https://drive.google.com/file/d/1uBCvDm7QdYjxwS9HT63lYaucATrecNuH/view', '-O', str(zip_path)], check=True)
    Z = zipfile.ZipFile(zip_path)
    names = Z.namelist()
    assert all(n.endswith(('.json', '.npy', '/')) for n in names)
    files = lambda part, ext: sorted(n for n in names if f'RetailS_{part}/' in n and n.endswith(ext))
    stem = lambda n: n.rsplit('/', 1)[1].rsplit('.', 1)[0]
    TRAIN_F, STAGED_F, REAL_F = files('train', '.json'), files('test_staged', '.json'), files('test_realworld', '.json')
    STAGED_GT = {stem(n): n for n in files('test_staged', '.npy')}

    def read_retails_tracks(n):
        d = json.loads(Z.read(n))
        tr, last = {}, 0
        for pid, fr in d.items():
            fs = sorted(fr, key=int)
            kp = np.array([fr[f]['keypoints'] for f in fs], np.float32).reshape(-1, 17, 3)[:, :, [1, 0, 2]]
            kp[:, :, 2] = np.nan_to_num(kp[:, :, 2], nan=0.0)
            t = np.array(fs, int)
            tr[pid] = (t, kp)
            last = max(last, int(t[-1]))
        return tr, (last + 1) / FPS_PL

    ref_test = set()
    for n in REAL_F:
        for _, kp in read_retails_tracks(n)[0].values():
            ref_test |= {r.tobytes() for r in np.round(kp[:, :, :2] / 2).astype(np.int32)}

    day_of = lambda n: stem(n).split('_')[1] if stem(n).count('_') >= 2 else stem(n)
    cam_of = lambda n: int(stem(n).split('_')[0]) if stem(n).split('_')[0].isdigit() else 0
    days = sorted({day_of(n) for n in TRAIN_F})
    rng = np.random.default_rng(0)
    rng.shuffle(days)

    # 2-pass streaming over RetailS train files to avoid Colab RAM OOM
    day_files_meta = defaultdict(list)  # d -> [(n, cam, dur)]
    day_hours = defaultdict(float)
    for n in TRAIN_F:
        tr, dur = read_retails_tracks(n)
        fp = set().union(*[{r.tobytes() for r in np.round(kp[::5, :, :2] / 2).astype(np.int32)} for _, kp in tr.values()]) if tr else set()
        overlap = len(fp & ref_test) > 0.05 * max(1, len(fp))
        del tr, fp
        if overlap:
            continue
        d = day_of(n)
        day_files_meta[d].append((n, cam_of(n), dur))
        day_hours[d] += dur / 3600.0

    eval_days, val_days, eval_hours, val_hours = set(), set(), 0.0, 0.0
    for d in days:
        if d not in day_files_meta:
            continue
        if eval_hours < EVAL_HOURS_TARGET or len(eval_days) < 3:
            eval_days.add(d); eval_hours += day_hours[d]
        elif val_hours < VAL_HOURS_TARGET or len(val_days) < 2:
            val_days.add(d); val_hours += day_hours[d]
        if eval_hours >= EVAL_HOURS_TARGET and len(eval_days) >= 3 and val_hours >= VAL_HOURS_TARGET and len(val_days) >= 2:
            break

    for d, items in day_files_meta.items():
        is_eval = (d in eval_days)
        is_val = (d in val_days)
        stride = STRIDE_S if (is_eval or is_val) else 2.0
        keep = 1.0 if (is_eval or is_val) else 0.08
        src_name = 'retails-eval' if is_eval else ('retails-val' if is_val else 'retails-pool')
        for n, cam, _ in items:
            sn = stem(n)
            tr, _ = read_retails_tracks(n)
            if is_eval:
                s3_tracks[sn] = {
                    'source': 'retails-eval',
                    'tracks': {str(pid): ((t / FPS_PL).astype(np.float32), kp.astype(np.float16)) for pid, (t, kp) in tr.items() if len(t)}
                }
            tr_conv = {pid: list(zip(t / FPS_PL, kp)) for pid, (t, kp) in tr.items()}
            del tr
            for pid, track in tr_conv.items():
                for t_end in np.arange(track[0][0] + F2.WINDOW_S, track[-1][0] + 1e-6, stride):
                    if keep < 1.0 and rng.random() > keep:
                        continue
                    push_win(track, t_end, dict(
                        video=sn, source=src_name, domain='AlphaPose', group='G1', source_group='uncc_us_store',
                        incident=f'INC_{sn}', cam=cam, day=d, pid=str(pid),
                        t_end=round(float(t_end), 3), label=0, is_eval_normal=int(is_eval)
                    ))
            del tr_conv
        gc.collect()

    stg_events = []
    for n in STAGED_F:
        sn = stem(n)
        cam = cam_of(n)
        lab = np.load(io.BytesIO(Z.read(STAGED_GT[sn])), allow_pickle=False).astype(int)
        for a, b in runs(lab == 1):
            stg_events.append((sn, a / FPS_PL, b / FPS_PL, None))
        for pid, (t, kp) in read_retails_tracks(n)[0].items():
            track = list(zip(t / FPS_PL, kp))
            for t_end in np.arange(track[0][0] + F2.WINDOW_S, track[-1][0] + 1e-6, STRIDE_S):
                fc = int(round((t_end - F2.WINDOW_S / 2.0) * FPS_PL))
                if fc >= len(lab):
                    y = -1
                elif lab[fc] == 1:
                    y = 1
                else:
                    y = -1 if lab[max(0, fc - FPS_PL):fc + FPS_PL + 1].any() else 0
                push_win(track, t_end, dict(
                    video=sn, source='retails-staged', domain='AlphaPose', group='G1', source_group='uncc_us_store',
                    incident=f'INC_STG_{sn}', cam=cam, day='staged', pid=str(pid),
                    t_end=round(float(t_end), 3), label=int(y), is_eval_normal=0
                ))

    Z.close(); del Z; gc.collect()
    X2_16 = np.stack(X2_list); del X2_list; gc.collect()
    RAW_16 = np.stack(RAW_list); del RAW_list; gc.collect()
    X1_16 = np.stack(X1_list); del X1_list; gc.collect()
    df = pd.DataFrame(meta); del meta; gc.collect()
    ev_info = dict(
        thief_hash=THIEF_HASH,
        pl_events=pl_events, manifest_events=manifest_events, stg_events=stg_events,
        eval_hours=eval_hours, eval_days=sorted(eval_days),
        val_hours=val_hours, val_days=sorted(val_days),
        pl_train_hours=pl_train_hours, manifest_min=manifest_min,
        rtm_norm_hours_by_vid=rtm_norm_hours_by_vid,
    )
    np.savez_compressed(cache_path, X2=X2_16, RAW=RAW_16, X1=X1_16)
    df.to_parquet(meta_path, index=False)
    events_path.write_text(json.dumps(ev_info), encoding='utf-8')
    pickle.dump(s3_tracks, open(s3_tracks_path, 'wb'))
    del s3_tracks; gc.collect()
    X2 = X2_16.astype(np.float32); del X2_16; gc.collect()
    RAW = RAW_16.astype(np.float32); del RAW_16; gc.collect()
    X1 = X1_16.astype(np.float32); del X1_16; gc.collect()
    return X2, RAW, X1, df, ev_info

X2, RAW, X1, DF, EV = build_all_windows()
print(f'Total windows: {len(DF):,} | eval_hours={EV["eval_hours"]:.2f}h ({len(EV["eval_days"])}d) | val_hours={EV["val_hours"]:.2f}h ({len(EV["val_days"])}d)')
print(DF.groupby(['group', 'label']).size().unstack(fill_value=0))

# %% [markdown]
# ## 5 · `NetV2` Architecture, Single-Pass Augmentation (`RAW -> X2`), CORAL & Causal Reversal

# %%
class NetV2(nn.Module):
    # Positional + Multi-Scale Dilated 1D-CNN + 4-Quarter Temporal Pyramid + 64-dim Penultimate Bottleneck
    def __init__(self, in_feat=F2.N_FEAT, d=48, emb_dim=64):
        super().__init__()
        self.proj = nn.Conv1d(in_feat, d, kernel_size=1)
        self.pos_emb = nn.Parameter(torch.randn(1, d, F2.STEPS) * 0.02)
        self.b1 = nn.Sequential(nn.Conv1d(d, d, 3, padding=1), nn.GroupNorm(4, d), nn.GELU(), nn.Dropout(0.15))
        self.b2 = nn.Sequential(nn.Conv1d(d, d, 3, padding=2, dilation=2), nn.GroupNorm(4, d), nn.GELU(), nn.Dropout(0.15))
        self.b3 = nn.Sequential(nn.Conv1d(d, d, 3, padding=4, dilation=4), nn.GroupNorm(4, d), nn.GELU())
        self.emb_head = nn.Sequential(nn.Linear(7 * d, emb_dim), nn.LayerNorm(emb_dim), nn.GELU())
        self.drop = nn.Dropout(0.25)
        self.clf = nn.Linear(emb_dim, 1)

    def encode(self, x):
        h = self.proj(x.transpose(1, 2)) + self.pos_emb
        h = h + self.b1(h)
        h = h + self.b2(h)
        h = h + self.b3(h)
        q0 = h[:, :, 0:4].mean(dim=2)
        q1 = h[:, :, 4:8].mean(dim=2)
        q2 = h[:, :, 8:12].mean(dim=2)
        q3 = h[:, :, 12:16].mean(dim=2)
        gmax = h.amax(dim=2)
        summ = torch.cat([q0, q1, q2, q3, gmax, q3 - q0, q2 - q0], dim=1)
        z = self.emb_head(summ)
        logit = self.clf(self.drop(z)).squeeze(1)
        return z, logit

    def forward(self, x):
        _, logit = self.encode(x)
        return torch.sigmoid(logit)

def _smooth_3tap_torch(arr, mask):
    m = mask
    while m.ndim < arr.ndim:
        m = m.unsqueeze(-1)
    w_c = 0.50 * m
    num = w_c * arr
    den = w_c.clone()
    w_l = torch.zeros_like(m); w_l[:, 1:] = 0.25 * m[:, :-1]
    num[:, 1:] = num[:, 1:] + w_l[:, 1:] * arr[:, :-1]
    den[:, 1:] = den[:, 1:] + w_l[:, 1:]
    w_r = torch.zeros_like(m); w_r[:, :-1] = 0.25 * m[:, 1:]
    num[:, :-1] = num[:, :-1] + w_r[:, :-1] * arr[:, 1:]
    den[:, :-1] = den[:, :-1] + w_r[:, :-1]
    return torch.where(m > 0.5, num / den.clamp_min(1e-6), torch.zeros_like(arr))

def _vel_causal_torch(arr, mask):
    m = mask > 0.5
    d2 = torch.zeros_like(arr); d2[:, 2:] = 0.5 * (arr[:, 2:] - arr[:, :-2])
    m2 = torch.zeros_like(m); m2[:, 2:] = m[:, 2:] & m[:, :-2]
    d1 = torch.zeros_like(arr); d1[:, 1:] = arr[:, 1:] - arr[:, :-1]
    m1 = torch.zeros_like(m); m1[:, 1:] = m[:, 1:] & m[:, :-1]
    use2, use1 = m2, m1 & (~m2)
    while use2.ndim < arr.ndim:
        use2 = use2.unsqueeze(-1); use1 = use1.unsqueeze(-1)
    return torch.where(use2, d2, torch.where(use1, d1, torch.zeros_like(arr)))

def recompute_derived_torch(pts_raw, vis, anc_rel, step_valid, has_hips):
    # Exact PyTorch twin of olopa_features_v2.compute_derived_features (single-pass smoothing!)
    pts_s = _smooth_3tap_torch(pts_raw, vis)
    anc_s = _smooth_3tap_torch(anc_rel, step_valid)
    v_lw = _vel_causal_torch(pts_s[:, :, F2.K_LWRI], vis[:, :, F2.K_LWRI])
    v_rw = _vel_causal_torch(pts_s[:, :, F2.K_RWRI], vis[:, :, F2.K_RWRI])
    v_le = _vel_causal_torch(pts_s[:, :, F2.K_LELB], vis[:, :, F2.K_LELB])
    v_re = _vel_causal_torch(pts_s[:, :, F2.K_RELB], vis[:, :, F2.K_RELB])
    v_an = _vel_causal_torch(anc_s, step_valid)
    wb_list = []
    for k_w in (F2.K_LWRI, F2.K_RWRI):
        wv = vis[:, :, k_w]
        wx, wy = pts_s[:, :, k_w, 0], pts_s[:, :, k_w, 1]
        d_torso = torch.sqrt(wx * wx + (wy - wy.clamp(0.0, 1.0)) ** 2 + 1e-12) * wv
        d_hip = torch.sqrt(wx * wx + wy * wy + 1e-12) * wv
        v_rad = _vel_causal_torch(d_torso, wv)
        y_sh = (wy - 1.0) * wv
        wb_list.extend([d_torso, d_hip, v_rad, y_sh])
    wb = torch.stack(wb_list, dim=-1)
    return torch.cat([
        pts_s.reshape(pts_s.shape[0], F2.STEPS, F2.N_KP * 2),
        vis, anc_s, v_lw, v_rw, v_le, v_re, v_an, wb,
        has_hips.unsqueeze(-1), step_valid.unsqueeze(-1)
    ], dim=-1)

def unpack_raw_torch(raw_b):
    B, S = raw_b.shape[:2]
    pts = raw_b[:, :, :F2.N_KP * 2].reshape(B, S, F2.N_KP, 2)
    vis = raw_b[:, :, F2.N_KP * 2:F2.N_KP * 3]
    anc = raw_b[:, :, F2.N_KP * 3:F2.N_KP * 3 + 2]
    has_hips = raw_b[:, :, F2.N_KP * 3 + 2]
    step_valid = raw_b[:, :, F2.N_KP * 3 + 3]
    return pts, vis, anc, step_valid, has_hips

def augment_v2_from_raw(raw_b):
    # Applies geometric + 144p jitter + dropout + hip-occlusion augmentations directly on UNSMOOTHED raw_b,
    # then applies 3-tap smoothing & causal diffs ONCE (eliminates double-smoothing!).
    B, S = raw_b.shape[:2]
    dev = raw_b.device
    pts, vis, anc, step_valid, has_hips = [t.clone() for t in unpack_raw_torch(raw_b)]

    a = (torch.rand(B, 1, 1, device=dev) - 0.5) * 0.5
    ca, sa = torch.cos(a), torch.sin(a)
    sc = 1.0 + (torch.rand(B, 1, 1, 1, device=dev) - 0.5) * 0.24
    px, py = pts[..., 0], pts[..., 1]
    pts = torch.stack([ca * px - sa * py, sa * px + ca * py], -1) * sc
    ax, ay = anc[..., 0], anc[..., 1]
    a2, sc2 = a.squeeze(-1), sc.squeeze(-1)
    anc = torch.stack([torch.cos(a2) * ax - torch.sin(a2) * ay, torch.sin(a2) * ax + torch.cos(a2) * ay], -1) * sc2

    sig = torch.rand(B, 1, 1, 1, device=dev) * 0.045
    pts = pts + torch.randn_like(pts) * sig
    anc = anc + torch.randn_like(anc) * sig.squeeze(-1)
    drop_p = torch.rand(B, 1, 1, device=dev) * 0.15
    keep_mask = (torch.rand(B, S, F2.N_KP, device=dev) > drop_p).float()
    keep_mask[:, :, [1, 2]] = 1.0
    vis = vis * keep_mask * step_valid.unsqueeze(-1)

    occ = (torch.rand(B, 1, device=dev) < 0.10)
    vis[:, :, 7:9] = torch.where(occ.unsqueeze(-1), torch.zeros_like(vis[:, :, 7:9]), vis[:, :, 7:9])
    has_hips = torch.where(occ, torch.zeros_like(has_hips), has_hips)

    pts = pts * vis.unsqueeze(-1)
    anc = anc * step_valid.unsqueeze(-1)
    return recompute_derived_torch(pts, vis, anc, step_valid, has_hips)

def reverse_from_raw_torch(raw_b):
    # Reverses raw unsmoothed sequence along time and recomputes derived features from scratch:
    # BOTH forward X_pos and reversed X_rev have vel[:, 0] == 0 and true causal diffs (zero S1 shortcut!).
    pts, vis, anc, step_valid, has_hips = unpack_raw_torch(torch.flip(raw_b, dims=[1]))
    return recompute_derived_torch(pts, vis, anc, step_valid, has_hips)

def coral_loss(z_a, z_b):
    if z_a.shape[0] < 8 or z_b.shape[0] < 8:
        return z_a.sum() * 0.0
    mu_a, mu_b = z_a.mean(0), z_b.mean(0)
    ca, cb = z_a - mu_a, z_b - mu_b
    cov_a = (ca.T @ ca) / (z_a.shape[0] - 1)
    cov_b = (cb.T @ cb) / (z_b.shape[0] - 1)
    d = z_a.shape[1]
    return ((mu_a - mu_b) ** 2).mean() + ((cov_a - cov_b) ** 2).sum() / (4.0 * d)

def train_net_v2(RAW_tr, ytr, w_inc_tr, is_rtm_tr, epochs=12, seed=0, batch_size=256):
    torch.manual_seed(seed); np.random.seed(seed)
    Ra = np.concatenate([RAW_tr, F2.mirror_raw(RAW_tr)]).astype(np.float32)
    ya = np.concatenate([ytr, ytr]).astype(np.float32)
    wa = np.concatenate([w_inc_tr, w_inc_tr]).astype(np.float32)
    da = np.concatenate([is_rtm_tr, is_rtm_tr]).astype(np.float32)

    pos_w = min(40.0, float((ya == 0).sum()) / max(1.0, float((ya == 1).sum())))
    net = NetV2().to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=1.5e-3, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    Rt = torch.from_numpy(Ra).to(DEVICE)
    yt = torch.from_numpy(ya).to(DEVICE)
    wt = torch.from_numpy(wa).to(DEVICE)
    dt = torch.from_numpy(da).to(DEVICE)

    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(yt), device=DEVICE)
        for idx in perm.split(batch_size):
            rb = Rt[idx]
            xb = augment_v2_from_raw(rb)
            yb, wb, db = yt[idx], wt[idx], dt[idx]
            z, logit = net.encode(xb)
            sample_w = torch.where(yb > 0.5, pos_w * wb, torch.ones_like(wb))
            bce = (F_nn.binary_cross_entropy_with_logits(logit, yb, reduction='none') * sample_w).mean()

            m_rtm0 = (yb < 0.5) & (db > 0.5)
            m_alp0 = (yb < 0.5) & (db < 0.5)
            l_dom = coral_loss(z[m_rtm0], z[m_alp0])

            m_pos = yb > 0.5
            if m_pos.sum() >= 2:
                x_rev_pos = reverse_from_raw_torch(rb[m_pos])
                _, logit_rev = net.encode(x_rev_pos)
                l_rev = torch.relu(logit_rev - logit[m_pos] + 1.0).mean()
            else:
                l_rev = bce * 0.0

            loss = bce + 0.25 * l_dom + 0.20 * l_rev
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            opt.step()
        sched.step()
    return net.eval()

def predict_v2(net, Xq, return_z=False):
    net.eval()
    probs, zs = [], []
    with torch.no_grad():
        for i in range(0, len(Xq), 2048):
            xb = torch.from_numpy(Xq[i:i + 2048]).to(DEVICE)
            z, logit = net.encode(xb)
            probs.append(torch.sigmoid(logit).cpu().numpy())
            if return_z:
                zs.append(z.cpu().numpy())
    p = np.concatenate(probs) if probs else np.zeros(0, np.float32)
    return (p, np.concatenate(zs)) if return_z else p

print('NetV2 param count:', sum(p.numel() for p in NetV2().parameters()))

# %% [markdown]
# ## 6 · Evaluation Engine: Validation-Only Thresholds, Incident Weighting, & Thief-PID Event Catch

# %%
def count_alerts(times):
    n, last = 0, -np.inf
    for t in sorted(times):
        if t >= last + CLIP_S:
            n += 1; last = t
    return n

def incident_weights(df_sub):
    y = df_sub.label.values
    w = np.ones(len(df_sub), np.float32)
    pos_m = y == 1
    if not pos_m.any():
        return w
    counts = df_sub.loc[pos_m].groupby('incident').size().to_dict()
    w_pos = np.array([1.0 / max(1, counts[inc]) for inc in df_sub.loc[pos_m, 'incident']], np.float32)
    w_pos = w_pos / w_pos.mean()
    w[pos_m] = w_pos
    return w

def weighted_aucs(df_sub, scores):
    m = df_sub.label.values >= 0
    if not m.any() or len(np.unique(df_sub.label.values[m])) < 2:
        return np.nan, np.nan
    y = df_sub.label.values[m]
    s = scores[m]
    w = incident_weights(df_sub.iloc[m])
    return float(roc_auc_score(y, s, sample_weight=w)), float(average_precision_score(y, s, sample_weight=w))

def block_bootstrap_ci(df_sub, scores, B=1000, seed=0):
    m = df_sub.label.values >= 0
    sub = df_sub.iloc[m].copy()
    sub['_s'] = scores[m]
    incs = sub['incident'].unique()
    rng = np.random.default_rng(seed)
    by_inc = {inc: g for inc, g in sub.groupby('incident')}
    aucs = []
    for _ in range(B):
        samp = rng.choice(incs, size=len(incs), replace=True)
        df_b = pd.concat([by_inc[i] for i in samp], ignore_index=True)
        if df_b['label'].nunique() < 2:
            continue
        w = incident_weights(df_b)
        aucs.append(roc_auc_score(df_b['label'].values, df_b['_s'].values, sample_weight=w))
    return (float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))) if aucs else (np.nan, np.nan)

def calibrate_thresholds_val_only(val_df, val_scores, val_hours, budgets=(50, 20, 10)):
    vdf = val_df.reset_index(drop=True)
    by_vid = {n: g.index.values for n, g in vdf.groupby('video')}
    t_ends = vdf.t_end.values
    cands = np.unique(np.quantile(val_scores, np.r_[np.linspace(0.5, 0.99, 60), np.linspace(0.99, 0.99999, 80)]))
    curve = []
    for thr in cands:
        hit = val_scores >= thr
        alerts = sum(count_alerts(t_ends[idx][hit[idx]]) for idx in by_vid.values())
        curve.append((float(thr), alerts / max(1e-6, val_hours)))
    thrs = {}
    for b in budgets:
        ok = [t for t, fa in curve if fa <= b]
        thrs[b] = min(ok) if ok else float(cands[-1])
    return thrs

def eval_event_metrics(df_sub, scores, thr_or_vec, events, pad_s, normal_only=False):
    # thr_or_vec can be scalar float OR array aligned with df_sub (e.g. per-fold threshold)
    by_vid = defaultdict(lambda: np.zeros(0, int))
    for i, v in enumerate(df_sub.video.values):
        by_vid[v] = np.append(by_vid[v], i) if len(by_vid[v]) else np.array([i], int)
    t_end = df_sub.t_end.values
    mid = t_end - F2.WINDOW_S / 2.0
    pids = df_sub.pid.values.astype(str)
    hit = scores >= thr_or_vec
    if normal_only:
        return sum(count_alerts(t_end[idxs][hit[idxs]]) for idxs in by_vid.values())
    caught = 0
    for ev in events:
        vid, a, b, thief_pids = ev[0], ev[1], ev[2], ev[3]
        loc = by_vid[vid]
        if not len(loc):
            continue
        m_ev = hit[loc] & (mid[loc] >= a - pad_s) & (mid[loc] <= b + pad_s)
        if thief_pids:
            tp_set = {str(x) for x in thief_pids}
            m_ev = m_ev & np.isin(pids[loc], list(tp_set))
        if m_ev.any():
            caught += 1
    return caught / max(1, len(events))

def eval_clip_false_rates(df_sub, scores, thr_or_vec, events_by_vid, dur_min_map, pad_s=2.0):
    t_end = df_sub.t_end.values
    mid = t_end - F2.WINDOW_S / 2.0
    hit = scores >= thr_or_vec
    not_masked = (df_sub.label.values != -1)
    per_clip, tot_fa, tot_min = {}, 0, 0.0
    for vid, dur_m in dur_min_map.items():
        m = (df_sub.video.values == vid)
        if not m.any():
            per_clip[vid] = 0.0; tot_min += dur_m; continue
        wins = events_by_vid.get(vid, [])
        near = np.any([(mid[m] >= a - pad_s) & (mid[m] <= b + pad_s) for a, b in wins], axis=0) if wins else np.zeros(m.sum(), bool)
        fa = count_alerts(t_end[m][hit[m] & not_masked[m] & ~near])
        per_clip[vid] = fa / max(1e-6, dur_m)
        tot_fa += fa; tot_min += dur_m
    return tot_fa / max(1e-6, tot_min), per_clip

# %% [markdown]
# ## 7 · Baseline Evaluation: `olopa_theft_v1` (OOF Group Models + Zero-Shot `G2`/`G4`) & `STG-NF` Reference
# - Scores `clip1..6` and `PoseLift`/`RetailS` using `olopa_theft_v1_group0..4.onnx` OOF (or flags in-sample if group models missing),
# - Scores `G2` (`US-chain`) & `G4` (`GOLD_088..090`) **zero-shot** with `olopa_theft_v1.onnx`,
# - Calibrates `v1`'s `@20/h` and `@10/h` thresholds on `retails-val` AND compares against saved `0.738`.

# %%
def score_onnx_batched(onnx_path, X_in):
    sess = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
    out = []
    for i in range(0, len(X_in), 4096):
        out.append(sess.run(None, {'windows': X_in[i:i + 4096].astype(np.float32)})[0])
    return np.concatenate(out)

v1_path = MODEL_DIR / 'olopa_theft_v1.onnx'
if v1_path.exists() and F1 is not None:
    v1_json = json.loads((MODEL_DIR / 'olopa_theft_v1.json').read_text()) if (MODEL_DIR / 'olopa_theft_v1.json').exists() else {}
    v1_saved_thr = float(v1_json.get('default_threshold', 0.738))
    v1_full = np.where(DF.v1_valid.values == 1, score_onnx_batched(v1_path, X1), 0.0).astype(np.float32)

    # Reconstruct v1 OOF predictions via group0..4 models when present
    v1_oof = v1_full.copy()
    has_groups = all((MODEL_DIR / f'olopa_theft_v1_group{k}.onnx').exists() for k in range(5))
    pl_tag = 'in-sample'
    if has_groups:
        pl_tag = 'OOF(group0..4)'
        # 06_retails.ipynb fold assignment on PoseLift + clips + eval
        pl_names = sorted(DF.loc[DF.source.isin(['poselift-train', 'poselift-test']), 'video'].unique())
        o = list(pl_names); np.random.default_rng(0).shuffle(o)
        v1_fold = {n: i % 5 for i, n in enumerate(o)}
        v1_fold.update({c: i % 5 for i, c in enumerate(['clip1', 'clip2', 'clip3', 'clip4', 'clip5', 'clip6'])})
        ev_n = sorted(DF.loc[DF.source.isin(['retails-eval', 'retails-val']), 'video'].unique())
        np.random.default_rng(2).shuffle(ev_n)
        v1_fold.update({n: i % 5 for i, n in enumerate(ev_n)})
        for k in range(5):
            vids_k = [n for n, fk in v1_fold.items() if fk == k]
            mk = DF.video.isin(vids_k).values
            if mk.any():
                g_raw = score_onnx_batched(MODEL_DIR / f'olopa_theft_v1_group{k}.onnx', X1[mk])
                v1_oof[mk] = np.where(DF.v1_valid.values[mk] == 1, g_raw, 0.0)

    # Calibrate v1 thresholds on retails-val (note: retails-staged/retails-eval are partially in-sample vs 06_retails PX)
    m_val = (DF.source.values == 'retails-val')
    v1_val_thrs = calibrate_thresholds_val_only(DF.iloc[m_val], v1_oof[m_val], EV['val_hours'])
    print(f'=== Saved olopa_theft_v1 ({pl_tag} on PoseLift/G3; partially in-sample on RetailS; Zero-Shot on G2/G4) ===')
    print(f'  v1 thresholds: val@20/h={v1_val_thrs[20]:.3f}, val@10/h={v1_val_thrs[10]:.3f}, saved={v1_saved_thr:.3f}')
    for tag, mask in [
        (f'PoseLift Test ({pl_tag})', DF.source.values == 'poselift-test'),
        ('RetailS Staged (in-sample/06)', DF.source.values == 'retails-staged'),
        ('African G3 (OOF)', DF.group.values == 'G3'),
        ('African G4 (Zero-Shot)', DF.group.values == 'G4'),
        ('African G3+G4', DF.group.isin(['G3', 'G4']).values),
        ('US-chain G2 (Zero-Shot)', DF.group.values == 'G2'),
    ]:
        if mask.any():
            ra, pa = weighted_aucs(DF.iloc[mask], v1_oof[mask])
            print(f'  v1 {tag:30s}: ROC-AUC={ra:.3f} | PR-AUC={pa:.3f} | v1_drop={1 - DF.v1_valid.values[mask].mean():.1%}')

    for t_name, thr_use in [('val@20/h', v1_val_thrs[20]), ('val@10/h', v1_val_thrs[10]), ('saved_0.738', v1_saved_thr)]:
        m_ev = DF.source.values == 'retails-eval'
        m_pl = DF.source.values == 'poselift-test'
        m_af = DF.group.isin(['G3', 'G4']).values
        fa_e = eval_event_metrics(DF.iloc[m_ev], v1_oof[m_ev], thr_use, [], 0, normal_only=True) / EV['eval_hours']
        c_pl = eval_event_metrics(DF.iloc[m_pl], v1_oof[m_pl], thr_use, EV['pl_events'], PAD_S)
        af_evs = [ev for ev in EV['manifest_events'] if ev[4] in ('G3', 'G4')]
        c_af = eval_event_metrics(DF.iloc[m_af], v1_oof[m_af], thr_use, af_evs, PAD_S)
        ev_map = defaultdict(list)
        for vid, a, b, _, _ in af_evs:
            ev_map[vid].append((a, b))
        dur_map = {v: EV['manifest_min'][v] for v in DF.loc[m_af, 'video'].unique()}
        fa_af, _ = eval_clip_false_rates(DF.iloc[m_af], v1_oof[m_af], thr_use, ev_map, dur_map)
        print(f'  v1 @{t_name:11s} (thr={thr_use:.3f}): RetailS_E(part-insample)={fa_e:.1f}/h | PoseLift={c_pl:.1%} | G3+G4 catch={c_af:.1%} @ {fa_af:.2f}/min')
    print('  STG-NF reference (02_stgnf_benchmark.ipynb): PoseLift AUC=0.633 | ~50% catch @ ~250/h | <10% below 100/h')
else:
    print('olopa_theft_v1.onnx not found in', MODEL_DIR, '- skipping live ONNX baseline.')

del X1; gc.collect()

# %% [markdown]
# ## 8 · Track A (5-Fold + 6-Fold LOCO) & Track B1 / B2 / B3 Out-of-Store Evaluation

# %%
N_FOLDS = 5

def assign_track_a_folds(df):
    folds = np.full(len(df), -1, int)
    rng = np.random.default_rng(0)
    pl_vids = sorted(df.loc[df.source.isin(['poselift-train', 'poselift-test']), 'video'].unique())
    rng.shuffle(pl_vids)
    pl_map = {n: i % N_FOLDS for i, n in enumerate(pl_vids)}
    m_pl = df.source.isin(['poselift-train', 'poselift-test']).values
    folds[m_pl] = df.loc[m_pl, 'video'].map(pl_map).values

    m_stg = (df.source == 'retails-staged').values
    folds[m_stg] = ((df.loc[m_stg, 'cam'].values - 1) % N_FOLDS)

    for src_nm, s_rng in (('retails-eval', 2), ('retails-val', 3)):
        m_s = (df.source == src_nm).values
        vids = sorted(df.loc[m_s, 'video'].unique())
        np.random.default_rng(s_rng).shuffle(vids)
        v_map = {n: i % N_FOLDS for i, n in enumerate(vids)}
        folds[m_s] = df.loc[m_s, 'video'].map(v_map).values

    pool_days = sorted(df.loc[df.source == 'retails-pool', 'day'].unique())
    p_map = {d: i % N_FOLDS for i, d in enumerate(pool_days)}
    m_pool = (df.source == 'retails-pool').values
    folds[m_pool] = df.loc[m_pool, 'day'].map(p_map).values

    # G3+G4 (+ G4_KE) grouped strictly by incident cluster (clip3+clip5 together, GOLD_088+089 together)
    af_incs = sorted(df.loc[df.group.isin(['G3', 'G4', 'G4_KE']), 'incident'].unique())
    af_map = {inc: i % N_FOLDS for i, inc in enumerate(af_incs)}
    m_af = df.group.isin(['G3', 'G4', 'G4_KE']).values
    folds[m_af] = df.loc[m_af, 'incident'].map(af_map).values
    return folds

FOLDS_A = assign_track_a_folds(DF)

def run_fold_train_and_val_thr(tr_mask, seed, epochs=12):
    is_tr = tr_mask & (~DF.source.isin(['retails-val', 'retails-eval']).values) & (DF.label.values >= 0)
    w_inc = incident_weights(DF.iloc[is_tr])
    is_rtm = (DF.domain.values[is_tr] == 'RTMPose').astype(np.float32)
    net = train_net_v2(RAW[is_tr], DF.label.values[is_tr], w_inc, is_rtm, epochs=epochs, seed=seed)

    is_val = (DF.source.values == 'retails-val')
    val_scores = predict_v2(net, X2[is_val])
    val_thrs = calibrate_thresholds_val_only(DF.iloc[is_val], val_scores, val_hours=EV['val_hours'])
    return net, val_thrs

track_a_oof, track_a_nets, track_a_fold_thrs, track_a_rows = {}, {}, {}, []

for seed in SEEDS:
    t0 = time.time()
    oof_s = np.zeros(len(DF), np.float32)
    oof_z = np.zeros((len(DF), 64), np.float32)
    thr20_vec = np.zeros(len(DF), np.float32)
    thr10_vec = np.zeros(len(DF), np.float32)
    fold_thrs, nets_s = {}, {}

    for k in range(N_FOLDS):
        tr_m = ((FOLDS_A != k) | DF.group.isin(['G2', 'G5']).values) & (~DF.source.isin(['retails-val', 'retails-eval']).values) & (DF.label.values >= 0)
        net, thrs = run_fold_train_and_val_thr(tr_m, seed=seed, epochs=12)
        te_m = (FOLDS_A == k)
        s_k, z_k = predict_v2(net, X2[te_m], return_z=True)
        oof_s[te_m] = s_k
        oof_z[te_m] = z_k
        thr20_vec[te_m] = thrs[20]
        thr10_vec[te_m] = thrs[10]
        fold_thrs[k] = thrs
        nets_s[k] = net

    track_a_oof[seed] = (oof_s, oof_z, thr20_vec, thr10_vec)
    track_a_nets[seed] = nets_s
    track_a_fold_thrs[seed] = fold_thrs

    m_pl = DF.source.values == 'poselift-test'
    m_stg = DF.source.values == 'retails-staged'
    m_ev = DF.source.values == 'retails-eval'
    m_af = DF.group.isin(['G3', 'G4']).values

    auc_pl, ap_pl = weighted_aucs(DF.iloc[m_pl], oof_s[m_pl])
    auc_stg, _ = weighted_aucs(DF.iloc[m_stg], oof_s[m_stg])
    auc_af, _ = weighted_aucs(DF.iloc[m_af], oof_s[m_af])
    fa20 = eval_event_metrics(DF.iloc[m_ev], oof_s[m_ev], thr20_vec[m_ev], [], 0, normal_only=True) / EV['eval_hours']
    fa10 = eval_event_metrics(DF.iloc[m_ev], oof_s[m_ev], thr10_vec[m_ev], [], 0, normal_only=True) / EV['eval_hours']
    c_pl20 = eval_event_metrics(DF.iloc[m_pl], oof_s[m_pl], thr20_vec[m_pl], EV['pl_events'], PAD_S)
    c_pl10 = eval_event_metrics(DF.iloc[m_pl], oof_s[m_pl], thr10_vec[m_pl], EV['pl_events'], PAD_S)
    c_stg20 = eval_event_metrics(DF.iloc[m_stg], oof_s[m_stg], thr20_vec[m_stg], EV['stg_events'], STG_PAD_S)

    row = dict(seed=seed, auc_pl=auc_pl, ap_pl=ap_pl, auc_stg=auc_stg, auc_af_cv=auc_af,
               pl_at20=c_pl20, pl_at10=c_pl10, stg_at20=c_stg20,
               fa_realized_20=fa20, fa_realized_10=fa10,
               thr20_med=float(np.median([t[20] for t in fold_thrs.values()])),
               wall_s=round(time.time() - t0, 1))
    track_a_rows.append(row)
    print('Track A:', row)

df_ta = pd.DataFrame(track_a_rows)
print('\nTrack A Summary (mean ± std across seeds):')
print(df_ta.agg(['mean', 'std']).round(3))

# %%
# Track B1 (Zero-Shot African: G1+G2+G5 -> G3+G4), Track B2 (G2 US-chain Holdout), Track B3 (Zero-Shot PoseLift) + LOCO
b2_oof_s0 = np.zeros(len(DF), np.float32)
b2_oof_z0 = np.zeros((len(DF), 64), np.float32)
b2_thr20_0 = 0.5

def run_losgo_suite(seeds=SEEDS[:3]):
    global b2_oof_s0, b2_oof_z0, b2_thr20_0
    b_rows = []
    af_evs_10 = [ev for ev in EV['manifest_events'] if ev[4] in ('G3', 'G4')]
    af_evs_all = [ev for ev in EV['manifest_events'] if ev[4] in ('G3', 'G4', 'G4_KE')]
    g2_evs = [ev for ev in EV['manifest_events'] if ev[4] == 'G2']

    for seed in seeds:
        # B1 Pure Zero-Shot African: train G1 (no eval/val) + G2 + G5 (ZERO African clips incl. G4_KE!)
        m_tr_b1 = DF.group.isin(['G1', 'G2', 'G5']).values & (~DF.source.isin(['retails-val', 'retails-eval']).values) & (DF.label.values >= 0)
        net_b1, thr_b1 = run_fold_train_and_val_thr(m_tr_b1, seed=seed, epochs=12)
        m_te_b1 = DF.group.isin(['G3', 'G4']).values
        s_b1 = predict_v2(net_b1, X2[m_te_b1])
        auc_b1_zs, _ = weighted_aucs(DF.iloc[m_te_b1], s_b1)
        c_b1 = eval_event_metrics(DF.iloc[m_te_b1], s_b1, thr_b1[20], af_evs_10, PAD_S)

        ev_map = defaultdict(list)
        for vid, a, b, _, _ in af_evs_10:
            ev_map[vid].append((a, b))
        dur_map = {v: EV['manifest_min'][v] for v in DF.loc[m_te_b1, 'video'].unique()}
        fa_b1, per_clip_fa = eval_clip_false_rates(DF.iloc[m_te_b1], s_b1, thr_b1[20], ev_map, dur_map)

        m_te_b1_all = DF.group.isin(['G3', 'G4', 'G4_KE']).values
        s_b1_all = predict_v2(net_b1, X2[m_te_b1_all])
        c_b1_all = eval_event_metrics(DF.iloc[m_te_b1_all], s_b1_all, thr_b1[20], af_evs_all, PAD_S)

        # B2 US-chain Holdout: train G1 + G3 + G4 + G4_KE + G5, test G2
        m_tr_b2 = DF.group.isin(['G1', 'G3', 'G4', 'G4_KE', 'G5']).values & (~DF.source.isin(['retails-val', 'retails-eval']).values) & (DF.label.values >= 0)
        net_b2, thr_b2 = run_fold_train_and_val_thr(m_tr_b2, seed=seed, epochs=12)
        m_te_b2 = (DF.group.values == 'G2')
        s_b2, z_b2 = predict_v2(net_b2, X2[m_te_b2], return_z=True)
        if seed == 0:
            b2_oof_s0[m_te_b2] = s_b2
            b2_oof_z0[m_te_b2] = z_b2
            b2_thr20_0 = thr_b2[20]
        auc_b2, _ = weighted_aucs(DF.iloc[m_te_b2], s_b2)
        c_b2 = eval_event_metrics(DF.iloc[m_te_b2], s_b2, thr_b2[20], g2_evs, PAD_S)

        # B3 Zero-Shot PoseLift: train G2 + G3 + G4 + G4_KE + G5 + G1_normal_only, test PoseLift Test
        m_tr_b3 = (
            (DF.group.isin(['G2', 'G3', 'G4', 'G4_KE', 'G5']).values | DF.source.isin(['poselift-train', 'retails-pool']).values)
            & (DF.label.values >= 0)
        )
        net_b3, _ = run_fold_train_and_val_thr(m_tr_b3, seed=seed, epochs=12)
        m_te_b3 = (DF.source.values == 'poselift-test')
        s_b3 = predict_v2(net_b3, X2[m_te_b3])
        auc_b3, _ = weighted_aucs(DF.iloc[m_te_b3], s_b3)

        b_rows.append(dict(
            seed=seed, b1_zs_auc=auc_b1_zs, b1_zs_catch=c_b1, b1_zs_all_catch=c_b1_all,
            b1_zs_fa_min=fa_b1, b1_max_clip_fa=max(per_clip_fa.values()) if per_clip_fa else 0.0,
            b2_auc=auc_b2, b2_catch=c_b2, b3_zs_pl_auc=auc_b3
        ))
        print('Track B:', b_rows[-1])

    # 6-fold Leave-One-Camera-Out diagnostic on G1 (seed 0)
    loco_oof = np.zeros(len(DF), np.float32)
    m_g1_all = (DF.group.values == 'G1')
    for cam in range(1, 7):
        tr_c = (DF.cam.values != cam) & (~DF.source.isin(['retails-val', 'retails-eval']).values) & (DF.label.values >= 0)
        net_c, _ = run_fold_train_and_val_thr(tr_c, seed=0, epochs=10)
        te_c = m_g1_all & (DF.cam.values == cam)
        loco_oof[te_c] = predict_v2(net_c, X2[te_c])
    m_pl = (DF.source.values == 'poselift-test')
    loco_auc, _ = weighted_aucs(DF.iloc[m_pl], loco_oof[m_pl])
    print(f'Diagnostic · 6-Fold Leave-One-Camera-Out (LOCO) PoseLift AUC: {loco_auc:.3f}')
    return pd.DataFrame(b_rows), loco_auc

df_tb, loco_auc = run_losgo_suite(seeds=SEEDS[:3])

# %% [markdown]
# ## 9 · Deterministic Sanity & Adversarial Gates (S1–S5)
# - **S1 & S2:** Strictly unseen OOF rows (`FOLDS_A >= 0` + Track B2 OOF for `G2`), never `FOLDS_A == -1` zero rows; `S1` uses `reverse_from_raw_torch(RAW)` so `vel[:, 0] == 0` on both `X_pos` and `X_rev`; `S2` enforces `rtm_norm_fa <= 1.5 * alp_norm_fa`.
# - **S3:** Re-runs `F2.window_features()` directly on raw tracks from `s3_raw_tracks.pkl` after zeroing hip confidence (`50%` & `100%`) so true shoulder-anchored fallback (`fallback_up=[0, -1]`, `L = 1.45 * sh_w`) is tested!

# %%
def run_sanity_gates():
    oof_s0, oof_z0, thr20_vec, _ = track_a_oof[0]

    # Combine strictly unseen OOF rows: FOLDS_A >= 0 (G1, G3, G4, G4_KE) + Track B2 OOF (G2)
    s_oof_all = oof_s0.copy()
    z_oof_all = oof_z0.copy()
    thr_all = thr20_vec.copy()
    m_g2 = (DF.group.values == 'G2')
    s_oof_all[m_g2] = b2_oof_s0[m_g2]
    z_oof_all[m_g2] = b2_oof_z0[m_g2]
    thr_all[m_g2] = b2_thr20_0
    m_valid_oof = (FOLDS_A >= 0) | m_g2

    # S1: Time-Reversal Causality Check using raw time flip -> single-pass recompute (Track A OOF rows only)
    m_pos_ta = (DF.label.values == 1) & (FOLDS_A >= 0)
    s_pos_ta = oof_s0[m_pos_ta]
    X_rev_ta = reverse_from_raw_torch(torch.from_numpy(RAW[m_pos_ta])).numpy()
    s_rev_ta = np.zeros_like(s_pos_ta)
    f_ta = FOLDS_A[m_pos_ta]
    for k in range(N_FOLDS):
        mk = (f_ta == k)
        if mk.any():
            s_rev_ta[mk] = predict_v2(track_a_nets[0][k], X_rev_ta[mk])
    s1_auc = float(roc_auc_score(np.r_[np.ones(len(s_pos_ta)), np.zeros(len(s_rev_ta))], np.r_[s_pos_ta, s_rev_ta]))
    s1_delta = float(s_pos_ta.mean() - s_rev_ta.mean())
    s1_pass = (s1_auc >= 0.65) and (s1_delta >= 0.10)
    print(f'S1 Time-Reversal (unseen OOF, vel[:,0]==0 parity): AUC={s1_auc:.3f} | mean_delta={s1_delta:+.3f} -> {"PASS" if s1_pass else "FAIL"}')

    # S2: Domain-Classifier Probe on z (normal unseen OOF only) + FA parity + 144p Degradation Stress
    m_norm = (DF.label.values == 0) & m_valid_oof
    z_norm = z_oof_all[m_norm]
    d_norm = (DF.domain.values[m_norm] == 'RTMPose').astype(int)
    probe_auc = np.nan
    if len(np.unique(d_norm)) == 2 and d_norm.sum() >= 20:
        rng = np.random.default_rng(0)
        idx = np.arange(len(d_norm)); rng.shuffle(idx)
        sp = int(0.7 * len(idx))
        clf = LogisticRegression(max_iter=500, class_weight='balanced').fit(z_norm[idx[:sp]], d_norm[idx[:sp]])
        probe_auc = float(roc_auc_score(d_norm[idx[sp:]], clf.predict_proba(z_norm[idx[sp:]])[:, 1]))

    # RTMPose normal FA vs AlphaPose normal FA at @20/h (window-level FA rate + alerts/hr)
    m_rtm_norm = (DF.label.values == 0) & (DF.domain.values == 'RTMPose') & m_valid_oof
    m_alp_ev = (DF.source.values == 'retails-eval')
    rtm_win_fa = float((s_oof_all[m_rtm_norm] >= thr_all[m_rtm_norm]).mean()) if m_rtm_norm.any() else 0.0
    alp_win_fa = float((s_oof_all[m_alp_ev] >= thr_all[m_alp_ev]).mean())
    fa_ratio_win = rtm_win_fa / max(1e-6, alp_win_fa)

    # 144p Degradation Stress on RAW -> recompute_derived_torch (single-pass smoothing!)
    m_pl_ev = DF.source.isin(['poselift-test', 'retails-eval']).values
    pts_d, vis_d, anc_d, sv_d, hh_d = [t.clone() for t in unpack_raw_torch(torch.from_numpy(RAW[m_pl_ev]))]
    pts_d = pts_d + torch.randn_like(pts_d) * 0.04
    vis_d = vis_d * (torch.rand_like(vis_d) > 0.15).float() * sv_d.unsqueeze(-1)
    vis_d[:, :, [1, 2]] = sv_d.unsqueeze(-1)  # respect step_valid, never force 1.0 on missing steps!
    pts_d = pts_d * vis_d.unsqueeze(-1)
    X_deg_np = recompute_derived_torch(pts_d, vis_d, anc_d, sv_d, hh_d).numpy()

    s_orig = oof_s0[m_pl_ev]
    s_deg = np.zeros_like(s_orig)
    f_sub = FOLDS_A[m_pl_ev]
    for k in range(N_FOLDS):
        mk = (f_sub == k)
        if mk.any():
            s_deg[mk] = predict_v2(track_a_nets[0][k], X_deg_np[mk])

    df_sub = DF.iloc[m_pl_ev]
    m_pl_sub = (df_sub.source.values == 'poselift-test')
    m_ev_sub = (df_sub.source.values == 'retails-eval')
    thr_sub_ev = thr20_vec[m_pl_ev][m_ev_sub]
    auc_orig, _ = weighted_aucs(df_sub.iloc[m_pl_sub], s_orig[m_pl_sub])
    auc_deg, _ = weighted_aucs(df_sub.iloc[m_pl_sub], s_deg[m_pl_sub])
    fa_orig = eval_event_metrics(df_sub.iloc[m_ev_sub], s_orig[m_ev_sub], thr_sub_ev, [], 0, normal_only=True) / EV['eval_hours']
    fa_deg = eval_event_metrics(df_sub.iloc[m_ev_sub], s_deg[m_ev_sub], thr_sub_ev, [], 0, normal_only=True) / EV['eval_hours']
    s2_delta_mean = float(np.abs(s_deg.mean() - s_orig.mean()))
    s2_delta_auc = abs(auc_deg - auc_orig)
    s2_fa_ratio = fa_deg / max(1e-6, fa_orig)
    s2_pass = (np.isnan(probe_auc) or probe_auc < 0.75) and (fa_ratio_win <= 1.5) and (s2_delta_mean < 0.05) and (s2_delta_auc < 0.03) and (s2_fa_ratio < 1.3)
    print(f'S2 Domain/144p: probe_AUC={probe_auc:.3f} | rtm/alp_win_FA={fa_ratio_win:.2f}x | |dMean|={s2_delta_mean:.3f} | |dAUC|={s2_delta_auc:.3f} | deg_FA_ratio={s2_fa_ratio:.2f} -> {"PASS" if s2_pass else "FAIL"}')

    # S3: Real Raw-Track Counter Hip-Occlusion Stress Test (50% and 100% hips zeroed, re-run F2.window_features!)
    s3_tracks = pickle.load(open(DS2_DIR / 's3_raw_tracks.pkl', 'rb'))
    m_s3 = DF.source.isin(['poselift-test', 'retails-eval']).values | (DF.group.values == 'G3')
    df_s3 = DF.iloc[m_s3]
    s_orig_s3 = oof_s0[m_s3]
    f_s3 = FOLDS_A[m_s3]
    m_pl_s3 = (df_s3.source.values == 'poselift-test')
    m_ev_s3 = (df_s3.source.values == 'retails-eval')
    m_g3_s3 = (df_s3.group.values == 'G3')
    thr_s3 = thr20_vec[m_s3]
    g3_evs = [ev for ev in EV['manifest_events'] if ev[4] == 'G3']

    s3_res = {}
    for pct_occ, stride_occ in ((0.5, 2), (1.0, 1)):
        # Build occluded raw tracks per video so memory stays tiny
        n_s3 = len(df_s3)
        occ_X = np.zeros((n_s3, F2.STEPS, F2.N_FEAT), np.float32)
        valid_mask = np.zeros(n_s3, bool)
        dropped, total = 0, n_s3
        s3_vids = df_s3['video'].values
        s3_pids = df_s3['pid'].astype(str).values
        s3_tends = df_s3['t_end'].values
        vid_to_rows = defaultdict(list)
        for ri, vid in enumerate(s3_vids):
            vid_to_rows[vid].append(ri)
        for vid, row_idxs in vid_to_rows.items():
            vinfo = s3_tracks[vid]
            vid_occ = {}
            for pid, tr_orig in vinfo['tracks'].items():
                if isinstance(tr_orig, tuple):
                    t_arr, kp_arr = tr_orig
                    tr_occ = []
                    for fi in range(len(t_arr)):
                        kp2 = kp_arr[fi].astype(np.float32, copy=True)
                        if fi % stride_occ == 0:
                            kp2[[11, 12], 2] = 0.0
                        tr_occ.append((float(t_arr[fi]), kp2))
                else:
                    tr_occ = []
                    for fi, (sec, kp) in enumerate(tr_orig):
                        kp2 = kp.copy()
                        if fi % stride_occ == 0:
                            kp2[[11, 12], 2] = 0.0
                        tr_occ.append((sec, kp2))
                vid_occ[str(pid)] = tr_occ
            for ri in row_idxs:
                x_o = F2.window_features(vid_occ[s3_pids[ri]], float(s3_tends[ri]))
                if x_o is None:
                    dropped += 1
                else:
                    occ_X[ri] = x_o
                    valid_mask[ri] = True
            del vid_occ
        gc.collect()
        s_occ = np.zeros(len(occ_X), np.float32)
        for k in range(N_FOLDS):
            mk = (f_s3 == k)
            if mk.any():
                s_occ[mk] = predict_v2(track_a_nets[0][k], occ_X[mk])
        s_occ = np.where(valid_mask, s_occ, 0.0)

        c_orig_pl = eval_event_metrics(df_s3.iloc[m_pl_s3], s_orig_s3[m_pl_s3], thr_s3[m_pl_s3], EV['pl_events'], PAD_S)
        c_occ_pl = eval_event_metrics(df_s3.iloc[m_pl_s3], s_occ[m_pl_s3], thr_s3[m_pl_s3], EV['pl_events'], PAD_S)
        c_orig_g3 = eval_event_metrics(df_s3.iloc[m_g3_s3], s_orig_s3[m_g3_s3], thr_s3[m_g3_s3], g3_evs, PAD_S)
        c_occ_g3 = eval_event_metrics(df_s3.iloc[m_g3_s3], s_occ[m_g3_s3], thr_s3[m_g3_s3], g3_evs, PAD_S)
        fa_occ = eval_event_metrics(df_s3.iloc[m_ev_s3], s_occ[m_ev_s3], thr_s3[m_ev_s3], [], 0, normal_only=True) / EV['eval_hours']
        ret_pl = c_occ_pl / max(1e-6, c_orig_pl)
        ret_g3 = c_occ_g3 / max(1e-6, c_orig_g3)
        s3_res[pct_occ] = (dropped / max(1, total), ret_pl, ret_g3, fa_occ / max(1e-6, fa_orig))
        print(f'  S3 raw-track {int(pct_occ*100)}% hip-occluded: drop={s3_res[pct_occ][0]:.1%} (v1=100% @100%) | PL_ret={ret_pl:.1%} | G3_ret={ret_g3:.1%} | FA_ratio={s3_res[pct_occ][3]:.2f}')
    s3_pass = (s3_res[1.0][1] >= 0.50) and (s3_res[1.0][3] <= 1.30) and (s3_res[0.5][1] >= 0.65)
    print(f'S3 Counter Hip-Occlusion -> {"PASS" if s3_pass else "FAIL"}')

    # S4: PyTorch <-> ONNX Parity across domains, zero-windows, and batch sizes {1, 7, 512}
    tmp_onnx = DS2_DIR / '_tmp_parity.onnx'
    net0 = track_a_nets[0][0].cpu().eval()
    kw = dict(input_names=['windows'], output_names=['theft_prob'], dynamic_axes={'windows': {0: 'n'}, 'theft_prob': {0: 'n'}}, opset_version=17)
    try:
        torch.onnx.export(net0, torch.zeros(1, F2.STEPS, F2.N_FEAT), str(tmp_onnx), dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(net0, torch.zeros(1, F2.STEPS, F2.N_FEAT), str(tmp_onnx), **kw)
    sess = ort.InferenceSession(str(tmp_onnx), providers=['CPUExecutionProvider'])
    max_diff = 0.0
    m_rtm_sample = np.flatnonzero(DF.domain.values == 'RTMPose')[:7]
    for batch in [X2[:1], X2[:7], X2[:512], X2[m_rtm_sample], np.zeros((7, F2.STEPS, F2.N_FEAT), np.float32)]:
        if len(batch) == 0: continue
        pt_p = net0(torch.from_numpy(batch)).detach().numpy()
        ox_p = sess.run(None, {'windows': batch})[0]
        max_diff = max(max_diff, float(np.abs(pt_p - ox_p).max()))
    s4_pass = max_diff < 1e-4
    print(f'S4 ONNX Parity: max_abs_diff={max_diff:.2e} -> {"PASS" if s4_pass else "FAIL"}')
    track_a_nets[0][0].to(DEVICE)

    # S5: Anti-"Always-On" African Clip Calibration (on Track A OOF with per-fold thresholds)
    m_af = DF.group.isin(['G3', 'G4']).values
    af_evs = [ev for ev in EV['manifest_events'] if ev[4] in ('G3', 'G4')]
    ev_map = defaultdict(list)
    for vid, a, b, _, _ in af_evs:
        ev_map[vid].append((a, b))
    dur_map = {v: EV['manifest_min'][v] for v in DF.loc[m_af, 'video'].unique()}
    fa_af, per_clip = eval_clip_false_rates(DF.iloc[m_af], oof_s0[m_af], thr20_vec[m_af], ev_map, dur_map)
    max_clip_fa = max(per_clip.values()) if per_clip else 0.0
    s5_pass = (fa_af <= 1.5) and (max_clip_fa <= 4.0)
    print(f'S5 Anti-Always-On: overall_fa={fa_af:.2f}/min | max_clip={max_clip_fa:.2f}/min -> {"PASS" if s5_pass else "FAIL"}')

    return {'S1': s1_pass, 'S2': s2_pass, 'S3': s3_pass, 'S4': s4_pass, 'S5': s5_pass}

sanity = run_sanity_gates()

# %% [markdown]
# ## 10 · Victory Bar Gatekeeper & Conditional ONNX Export (Median Seed Only!)

# %%
pl_auc_mean, pl_auc_min = df_ta['auc_pl'].mean(), df_ta['auc_pl'].min()
pl_20_mean = df_ta['pl_at20'].mean()
pl_10_mean = df_ta['pl_at10'].mean()
stg_auc_mean, stg_20_mean = df_ta['auc_stg'].mean(), df_ta['stg_at20'].mean()
fa20_realized = df_ta['fa_realized_20'].mean()
fa10_realized = df_ta['fa_realized_10'].mean()
af_cv_auc_mean, af_cv_auc_min = df_ta['auc_af_cv'].mean(), df_ta['auc_af_cv'].min()

b1_zs_auc = df_tb['b1_zs_auc'].mean()
b1_zs_catch = df_tb['b1_zs_catch'].mean()
b1_zs_fa = df_tb['b1_zs_fa_min'].mean()
b2_auc, b2_catch = df_tb['b2_auc'].mean(), df_tb['b2_catch'].mean()
b3_auc = df_tb['b3_zs_pl_auc'].mean()

m_pl = DF.source.values == 'poselift-test'
ci_pl = block_bootstrap_ci(DF.iloc[m_pl], track_a_oof[0][0][m_pl], B=1000, seed=0)
print(f'PoseLift 95% Video-Block Bootstrap CI (seed 0): [{ci_pl[0]:.3f}, {ci_pl[1]:.3f}]')

gates = {
    'TrackA_PoseLift_AUC>=0.750': pl_auc_mean >= 0.750 and pl_auc_min > 0.710,
    'TrackA_PoseLift_@20h>=55%': pl_20_mean >= 0.550 and fa20_realized <= 22.0,
    'TrackA_PoseLift_@10h>=35%': pl_10_mean >= 0.350 and fa10_realized <= 12.0,
    'TrackA_RetailS_Acted': stg_auc_mean >= 0.610 and stg_20_mean >= 0.650,
    'TrackB1_African_CV_AUC>=0.650': af_cv_auc_mean >= 0.650 and af_cv_auc_min >= 0.600,
    'TrackB1_ZeroShot_Catch>=60%_FA<=1.5': b1_zs_catch >= 0.600 and b1_zs_fa <= 1.5,
    'TrackB2_US-chain_Holdout': b2_auc >= 0.680 and b2_catch >= 0.500,
    'TrackB3_ZeroShot_PoseLift>=0.650': b3_auc >= 0.650,
    'Sanity_S1_to_S5': all(sanity.values()),
}

print('\n=== MANDATORY VICTORY GATE AUDIT ===')
for k, ok in gates.items():
    print(f'  {k:40s}: {"PASS" if ok else "FAIL"}')

def export_onnx_v2(net, out_path):
    net_cpu = net.cpu().eval()
    kw = dict(input_names=['windows'], output_names=['theft_prob'], dynamic_axes={'windows': {0: 'n'}, 'theft_prob': {0: 'n'}}, opset_version=17)
    try:
        torch.onnx.export(net_cpu, torch.zeros(1, F2.STEPS, F2.N_FEAT), str(out_path), dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(net_cpu, torch.zeros(1, F2.STEPS, F2.N_FEAT), str(out_path), **kw)
    sess = ort.InferenceSession(str(out_path), providers=['CPUExecutionProvider'])
    diff = float(np.abs(sess.run(None, {'windows': X2[:512]})[0] - net_cpu(torch.from_numpy(X2[:512])).detach().numpy()).max())
    assert diff < 1e-4, f'ONNX export diff {diff}'

if all(gates.values()):
    med_seed = int(df_ta.sort_values('auc_pl').iloc[len(df_ta) // 2]['seed'])
    print(f'\nALL GATES PASSED! Exporting olopa_theft_v2.onnx using median seed {med_seed}...')
    m_all = (~DF.source.isin(['retails-val', 'retails-eval']).values) & (DF.label.values >= 0)
    w_all = incident_weights(DF.iloc[m_all])
    rtm_all = (DF.domain.values[m_all] == 'RTMPose').astype(np.float32)
    final_net = train_net_v2(RAW[m_all], DF.label.values[m_all], w_all, rtm_all, epochs=12, seed=med_seed)

    export_onnx_v2(final_net, MODEL_DIR / 'olopa_theft_v2.onnx')
    for k, net in track_a_nets[med_seed].items():
        export_onnx_v2(net, MODEL_DIR / f'olopa_theft_v2_group{k}.onnx')
    (MODEL_DIR / 'olopa_features_v2.py').write_text(FEATURE_V2_CODE, encoding='utf-8')

    fthrs = track_a_fold_thrs[med_seed]
    thrs_med = {b: float(np.median([fthrs[k][b] for k in range(N_FOLDS)])) for b in (50, 20, 10)}
    cfg = {
        'name': 'Olopa theft model v2',
        'trained': time.strftime('%Y-%m-%d'),
        'median_seed': med_seed,
        'input': f'windows: (n, {F2.STEPS}, {F2.N_FEAT}) float32 from olopa_features_v2.window_features',
        'window_s': F2.WINDOW_S, 'stride_s': STRIDE_S, 'conf_min': F2.CONF_MIN,
        'thresholds': {'sensitive (~50/h)': thrs_med[50], 'balanced (~20/h)': thrs_med[20], 'strict (~10/h)': thrs_med[10]},
        'default_threshold': thrs_med[20],
        'demo_model_for_clip': {c: f"olopa_theft_v2_group{int(FOLDS_A[DF.video.values == c][0])}.onnx"
                                for c in sorted(DF.loc[DF.group == 'G3', 'video'].unique())},
        'track_a_summary': df_ta.round(4).to_dict('records'),
        'track_b_summary': df_tb.round(4).to_dict('records'),
        'loco_poselift_auc': round(loco_auc, 4),
        'sanity_gates': sanity,
    }
    (MODEL_DIR / 'olopa_theft_v2.json').write_text(json.dumps(cfg, indent=1), encoding='utf-8')
    print('Exported olopa_theft_v2.onnx + group0..4 + json + olopa_features_v2.py!')
else:
    print('\nVICTORY GATES FAILED — olopa_theft_v2.onnx NOT promoted; keeping olopa_theft_v1.onnx.')
