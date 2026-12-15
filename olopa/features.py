# Olopa theft model v2: body-normalized, hip-occlusion-resilient, smoothed stick-figure features.
# Shared by training and olopa/live.py (inference), so features are computed identically in both.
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
