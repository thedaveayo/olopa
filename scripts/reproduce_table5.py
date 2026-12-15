"""Reproduce the frame-level PoseLift rows of the paper's Table 5 from the released window scores.

    python scripts/reproduce_table5.py --gt PATH/TO/PoseLift/Pickle_files/GT

Needs only the public PoseLift ground truth (one <video>.npy of 0/1 per frame for each test video;
download PoseLift from its authors) and the files in this repository:

  splits/poselift_test_windows.csv   one row per scored window: video, pid, t_end, label, incident, ...
  splits/poselift_test_videos.csv    the 47 test videos and their frame counts
  results/scores/scores_<config>_seed<k>.npz   per-window scores (v2, ucfpos, v4) for each run

It recomputes frame-level AUC (all mappings, with and without smoothing) and window-level AUC for
each configuration and seed, prints mean +- std over the three seeds, and checks every number
against results/frame_eval_summary.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from olopa import metrics as M  # noqa: E402

CONFIGS = {
    'store_zero_shot': 'Olopa-v4, no theft labels from the PoseLift store (B3)',
    'official_split': 'Olopa-v4, all our data except the 47 test videos',
    'our_folds': 'Olopa-v4, five-fold out-of-fold models (check)',
}
MODELS = {'v4': 'olopa_v4', 'v2': 'v2_recipe', 'ucfpos': 'ucf_pos'}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--gt', required=True, help='folder with the PoseLift test ground truth <video>.npy files')
    ap.add_argument('--tol', type=float, default=1e-4,
                    help='allowed difference from the stored summary (smoothed AUCs differ by up to ~3e-5 '
                         'across scipy versions; numbers are reported to 3 decimals)')
    args = ap.parse_args()

    win = pd.read_csv(ROOT / 'splits' / 'poselift_test_windows.csv')
    vids = pd.read_csv(ROOT / 'splits' / 'poselift_test_videos.csv')
    gt = {}
    for v, n in zip(vids.video, vids.n_frames):
        g = np.load(Path(args.gt) / f'{v}.npy').astype(int)
        if len(g) != n:
            sys.exit(f'{v}: ground truth has {len(g)} frames, expected {n}. Is this the PoseLift test GT?')
        gt[v] = g
    lab = np.concatenate(list(gt.values()))
    print(f'PoseLift test: {len(gt)} videos, {len(lab):,} frames, {lab.mean():.1%} theft frames, {len(win)} windows')

    summary = json.loads((ROOT / 'results' / 'frame_eval_summary.json').read_text())
    rows, worst = {}, 0.0
    for cfg in CONFIGS:
        for seed in (0, 1, 2):
            f = ROOT / 'results' / 'scores' / f'scores_{cfg}_seed{seed}.npz'
            sc = np.load(f)
            assert len(sc['v4']) == len(win), f'{f.name}: {len(sc["v4"])} scores for {len(win)} windows'
            for key, model in MODELS.items():
                s = sc[key].astype(float)
                r = {f'frame_auc_{name}': M.frame_auc(win.video, win.mid_frame, s, gt, half)
                     for name, half in M.MAPPINGS.items()}
                r['frame_auc_stride_unsmoothed'] = M.frame_auc(win.video, win.mid_frame, s, gt, M.MAPPINGS['stride'], smooth=False)
                r['window_auc'] = M.window_auc(win.label, win.incident, s)
                for metric, val in r.items():
                    rows.setdefault((cfg, model, metric), []).append(val)

    print(f'\n{"configuration":16s} {"model":10s} {"metric":28s} {"mean":>7s} {"std":>7s}  stored')
    for (cfg, model, metric), vals in rows.items():
        mean, std = float(np.mean(vals)), float(np.std(vals))
        ref = summary[f'{cfg}|{model}|{metric}']
        diff = max(abs(mean - ref['mean']), abs(std - ref['std']))
        worst = max(worst, diff)
        flag = 'ok' if diff <= args.tol else f'DIFF {diff:.2e}'
        print(f'{cfg:16s} {model:10s} {metric:28s} {mean:7.4f} {std:7.4f}  {flag}')

    print('\nTable 5, frame-level rows (Olopa-v4, stride mapping, smoothed; catch from the stored run):')
    for cfg, label in CONFIGS.items():
        v = rows[(cfg, 'olopa_v4', 'frame_auc_stride')]
        c = summary.get(f'{cfg}|olopa_v4|catch20')
        catch = f'{100 * c["mean"]:.1f}%' if c else '--'
        print(f'  {label:62s} {np.mean(v):.3f} +- {np.std(v):.3f}   catch@20/h {catch}')
    print(f'\nLargest difference from the stored results: {worst:.2e}')
    sys.exit(0 if worst <= args.tol else 1)


if __name__ == '__main__':
    main()
