"""Quick checks: python -m pytest tests  (or python tests/test_basic.py)."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from olopa import features as F  # noqa: E402
from olopa import metrics as M  # noqa: E402


def synthetic_track(seconds=3.0, fps=10, reach=True):
    """One standing person; optionally the right wrist reaches out and back to the torso."""
    track = []
    for t in np.arange(0, seconds, 1 / fps):
        kp = np.zeros((17, 3), np.float32)
        kp[:, 2] = 0.9
        cx, hip_y, L = 300.0, 300.0, 100.0
        r = np.exp(-((t - 1.5) / 0.4) ** 2) if reach else 0.0
        kp[0, :2] = [cx, hip_y - 1.3 * L]
        kp[5, :2], kp[6, :2] = [cx + 35, hip_y - L], [cx - 35, hip_y - L]
        kp[7, :2], kp[8, :2] = [cx + 50, hip_y - 0.65 * L], [cx - 50 - 30 * r, hip_y - 0.65 * L]
        kp[9, :2], kp[10, :2] = [cx + 50, hip_y - 0.35 * L], [cx - 50 - 110 * r, hip_y - (0.2 + 0.6 * r) * L]
        kp[11, :2], kp[12, :2] = [cx + 22, hip_y], [cx - 22, hip_y]
        kp[13, :2], kp[14, :2] = [cx + 22, hip_y + 0.5 * L], [cx - 22, hip_y + 0.5 * L]
        kp[15, :2], kp[16, :2] = [cx + 22, hip_y + L], [cx - 22, hip_y + L]
        track.append((float(t), kp))
    return track


def test_features_shape():
    x = F.window_features(synthetic_track(), t_end=2.5)
    assert x is not None and x.shape == (F.STEPS, F.N_FEAT) == (16, 61)
    assert np.isfinite(x).all()
    assert F.window_features(synthetic_track()[:3], t_end=2.5) is None   # too little seen


def test_onnx_runs():
    import onnxruntime as ort
    sess = ort.InferenceSession(str(ROOT / 'weights' / 'olopa_theft_v4.onnx'), providers=['CPUExecutionProvider'])
    xs = np.stack([F.window_features(synthetic_track(reach=r), t_end=2.5) for r in (True, False)]).astype(np.float32)
    p = sess.run(None, {'windows': xs})[0]
    assert p.shape == (2,) and ((p >= 0) & (p <= 1)).all()
    p1 = np.array([sess.run(None, {'windows': xs[i:i + 1]})[0][0] for i in range(2)])
    assert np.abs(p - p1).max() < 1e-5                                      # batch = one at a time
    card = json.loads((ROOT / 'weights' / 'olopa_theft_v4.json').read_text())
    assert 0 < card['default_threshold'] < 1


def test_count_alerts():
    assert M.count_alerts([]) == 0
    assert M.count_alerts([1.0, 2.0, 9.0]) == 1          # within the 10 s cooldown
    assert M.count_alerts([1.0, 11.0, 12.0, 25.0]) == 3


def test_incident_weights():
    w = M.incident_weights([1, 1, 1, 1, 0], ['a', 'a', 'a', 'b', 'x'])
    assert np.isclose(w[:4].mean(), 1.0) and np.isclose(w[:3].sum(), w[3])   # each incident weighs the same


def test_frame_auc_perfect_and_constant():
    gt = {'v1': np.r_[np.zeros(30), np.ones(30)].astype(int), 'v2': np.zeros(40, int)}
    vids = ['v1'] * 4 + ['v2'] * 2
    mids = [5, 15, 40, 50, 10, 30]
    good = [0.1, 0.1, 0.9, 0.9, 0.1, 0.1]
    assert M.frame_auc(vids, mids, good, gt) > 0.9
    assert np.isclose(M.frame_auc(vids, mids, [0.5] * 6, gt), 0.5)


def test_calibrate_and_catch():
    rng = np.random.default_rng(0)
    n = 3600
    vids = np.repeat(['a', 'b'], n // 2); t = np.tile(np.arange(n // 2) * 0.25 + 2, 2); s = rng.random(n)
    thr = M.calibrate_thresholds(vids, t, s, hours=(n // 2) * 0.25 / 3600 * 2)
    assert thr[50] <= thr[20] <= thr[10]
    events = [('a', 10.0, 12.0, [])]
    assert M.catch_rate(vids, ['0'] * n, t, s, 0.0, events) == 1.0
    assert M.catch_rate(vids, ['0'] * n, t, s, 1.1, events) == 0.0


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn(); print('ok', name)
