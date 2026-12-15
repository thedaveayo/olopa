"""Evaluation metrics used in the Olopa paper.

Every function here is a self-contained copy of the code that produced the paper's numbers.

* Frame-level ROC-AUC on PoseLift, using the frame mapping of the STG-NF evaluation code
  (Table 5, "authors' test split, frame-level").
* Incident-weighted window-level ROC-AUC (every theft incident counts equally, however many
  windows it spans).
* Alert counting, validation-only threshold calibration to a false-alert budget per
  camera-hour, and event catch rate at that budget.

Windows are 2 s long and are described by (video, pid, t_end): the person's track id and the
time in seconds at which the window ends. Scores are theft probabilities, higher = more likely.
"""
from collections import defaultdict

import numpy as np
from scipy.ndimage import gaussian_filter1d
from sklearn.metrics import roc_auc_score

WINDOW_S = 2.0      # window length in seconds
CLIP_S = 10.0       # alerts closer together than this count as one alert
FPS_POSELIFT = 15   # PoseLift frame rate

# Frame mappings: how many frames either side of a window's middle frame receive its score.
# 'stride' (the headline, fixed before the run) covers the 0.25 s scoring stride at 15 fps.
MAPPINGS = {'mid': 0, 'stride': 2, 'span': int(round(WINDOW_S * FPS_POSELIFT / 2))}


# --------------------------------------------------------------------------------------------
# Frame-level AUC (PoseLift authors' protocol)
# --------------------------------------------------------------------------------------------
def middle_frames(t_end, fps=FPS_POSELIFT, window_s=WINDOW_S):
    """Frame index of each window's middle moment."""
    return np.rint((np.asarray(t_end, float) - window_s / 2.0) * fps).astype(int)


def frame_scores(videos, mid_frames, scores, n_frames, half=MAPPINGS['stride'], smooth=True):
    """Turn window scores into one score per video frame.

    videos, mid_frames, scores: one entry per window.
    n_frames: {video: number of frames} for EVERY test video, including videos with no windows.

    A window's score goes to frames mid-half .. mid+half; a frame keeps the highest score of anyone
    in it; frames with no window get the lowest score seen anywhere; then each video is smoothed with
    Gaussian filters of sigma 1..6 in turn, as in the STG-NF evaluation code.
    """
    videos = np.asarray(videos); mid_frames = np.asarray(mid_frames); scores = np.asarray(scores, float)
    out = {}
    for v, n in n_frames.items():
        f = np.full(n, -np.inf)
        m = videos == v
        if m.any():
            for off in range(-half, half + 1):
                idx = mid_frames[m] + off
                ok = (idx >= 0) & (idx < n)
                np.maximum.at(f, idx[ok], scores[m][ok])
        out[v] = f
    lo = min(float(f[np.isfinite(f)].min()) for f in out.values() if np.isfinite(f).any())
    for v, f in out.items():
        f[~np.isfinite(f)] = lo
        if smooth:
            for sig in range(1, 7):
                f = gaussian_filter1d(f, sigma=sig)
        out[v] = f
    return out


def frame_auc(videos, mid_frames, scores, gt, half=MAPPINGS['stride'], smooth=True):
    """Frame-level ROC-AUC over all test frames concatenated. gt: {video: 0/1 array per frame}."""
    order = sorted(gt)
    fs = frame_scores(videos, mid_frames, scores, {v: len(gt[v]) for v in order}, half, smooth)
    return float(roc_auc_score(np.concatenate([gt[v] for v in order]), np.concatenate([fs[v] for v in order])))


# --------------------------------------------------------------------------------------------
# Window-level AUC
# --------------------------------------------------------------------------------------------
def incident_weights(labels, incidents):
    """Weight theft windows so that each theft incident has equal total weight (mean weight 1)."""
    labels = np.asarray(labels); incidents = np.asarray(incidents)
    w = np.ones(len(labels), np.float32)
    pos = labels == 1
    if not pos.any():
        return w
    inc_pos = incidents[pos]
    uniq, counts = np.unique(inc_pos, return_counts=True)
    n_of = dict(zip(uniq, counts))
    wp = np.array([1.0 / max(1, n_of[i]) for i in inc_pos], np.float32)
    w[pos] = wp / wp.mean()
    return w


def window_auc(labels, incidents, scores):
    """Incident-weighted window ROC-AUC. Windows labelled -1 (ambiguous) are ignored."""
    labels = np.asarray(labels); m = labels >= 0
    y, s, inc = labels[m], np.asarray(scores)[m], np.asarray(incidents)[m]
    return float(roc_auc_score(y, s, sample_weight=incident_weights(y, inc)))


# --------------------------------------------------------------------------------------------
# Alert budget
# --------------------------------------------------------------------------------------------
def count_alerts(times, gap_s=CLIP_S):
    """Number of alerts raised by a set of above-threshold window end times in one video."""
    n, last = 0, -np.inf
    for t in sorted(times):
        if t >= last + gap_s:
            n += 1
            last = t
    return n


def calibrate_thresholds(videos, t_end, scores, hours, budgets=(50, 20, 10)):
    """Lowest threshold whose alert rate on NORMAL validation footage is at most each budget
    (alerts per camera-hour). Thresholds are fixed here and never tuned on test data."""
    videos = np.asarray(videos); t_end = np.asarray(t_end, float); scores = np.asarray(scores, float)
    by_vid = defaultdict(list)
    for i, v in enumerate(videos):
        by_vid[v].append(i)
    by_vid = {v: np.array(ix) for v, ix in by_vid.items()}
    # dense grid of 1,500 score quantiles, as used for Olopa-v3/v4
    cands = np.unique(np.quantile(scores, np.r_[np.linspace(0.3, 0.99, 200), np.linspace(0.99, 0.99999, 1300)]))
    curve = []
    for thr in cands:
        hit = scores >= thr
        alerts = sum(count_alerts(t_end[ix][hit[ix]]) for ix in by_vid.values())
        curve.append((float(thr), alerts / max(1e-6, hours)))
    out = {}
    for b in budgets:
        ok = [t for t, fa in curve if fa <= b]
        out[b] = min(ok) if ok else float(cands[-1])
    return out


def catch_rate(videos, pids, t_end, scores, threshold, events, pad_s=2.0, window_s=WINDOW_S):
    """Share of theft events caught: an event counts as caught if any window of the thief
    (or of anyone, when no thief track ids are given) scores at or above threshold with its middle
    moment inside [start - pad_s, end + pad_s].

    events: list of (video, start_s, end_s, [thief pids]).
    """
    videos = np.asarray(videos); pids = np.asarray(pids).astype(str)
    t_end = np.asarray(t_end, float); mid = t_end - window_s / 2.0
    hit = np.asarray(scores) >= threshold
    by_vid = defaultdict(list)
    for i, v in enumerate(videos):
        by_vid[v].append(i)
    caught = 0
    for vid, a, b, thief in events:
        loc = np.array(by_vid.get(vid, []), int)
        if not len(loc):
            continue
        m = hit[loc] & (mid[loc] >= a - pad_s) & (mid[loc] <= b + pad_s)
        if thief:
            m &= np.isin(pids[loc], [str(x) for x in thief])
        caught += bool(m.any())
    return caught / max(1, len(events))
