# === OLOPA-v4 FRAME-LEVEL EVALUATION ON POSELIFT (authors' scoring rule) ===
# Purpose: give a number that can be set beside published PoseLift results (GEPC, TSGAD, STG-NF,
# Shopformer), which are frame-level ROC-AUC on the authors' fixed test split.
#
# How to run (Colab, T4 GPU):
#   from google.colab import drive; drive.mount('/content/drive')
#   exec(open('/content/drive/MyDrive/Olopa/frame_eval/colab_poselift_frame_eval.py').read(), globals())
# Needs, in MyDrive/Olopa/frame_eval/: this file, 08_olopa_v2_pipeline.py, colab_train_v3_ucf.py,
# colab_combo_experiments.py (copies of the files in training/). Everything else comes from the Drive
# caches that the v2/v3/combo runs already built (dataset_v2_honest/, ucf_train_windows_v2.npz, ...).
#
# Configurations (each trains the two v4 members: v2-recipe net and UCF-Pos net, then blends 0.75/0.25):
#   official_split  : train on everything EXCEPT the 47 PoseLift test videos, score those videos.
#                     Closest to the authors' split. Uses RetailS staged (acted) thefts from the same
#                     store, which the unsupervised published methods do not use -> disclose.
#   store_zero_shot : Track B3. No theft labels at all from the PoseLift/RetailS store (its normal
#                     footage only). The strictest comparison with the unsupervised methods.
#   our_folds       : the paper's 5-fold out-of-fold protocol, scored frame by frame (optional, last).
#
# Frame scoring follows the authors' STG-NF mapping (as in our nb02 reproduction): a window's score is
# placed on frames around its middle frame, a frame keeps the highest score of anyone in it, frames with
# no scored window count as normal (lowest score), then the authors' repeated Gaussian smoothing
# (sigma 1..6) is applied per video, and ROC-AUC is taken over all test frames concatenated.
# HEADLINE (fixed before seeing results): 'stride' = each window covers its 0.25 s stride
# (middle frame +-2 frames at 15 fps), smoothed. Other mappings are reported as sensitivity checks.
import json, time, gc
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from sklearn.metrics import roc_auc_score

HERE = Path('/content/drive/MyDrive/Olopa/frame_eval')
SEEDS_FE = [0, 1, 2]
RUN_FOLDS = True          # set False to stop after the two single-split configurations
T_START = time.time()

def _log(*a):
    print(f'[{(time.time() - T_START) / 60:6.1f} min]', *a, flush=True)

# ------------------------------------------------------------------------------
# 1. Bootstrap the training pipeline (skips every training loop in the notebook)
# ------------------------------------------------------------------------------
if 'train_gen' not in globals():
    import re
    _cells = [c.strip() for c in re.split(r'^# %%.*$', (HERE / '08_olopa_v2_pipeline.py').read_text(encoding='utf-8'), flags=re.M)]
    _code = [c for c in _cells if c and not all(l.startswith('#') for l in c.splitlines())]   # code cells, in order
    for _i in [0, 1, 2, 3, 4, 5, 6, 8]:
        _src = _code[_i]
        if _i == 8:   # keep fold assignment, drop the old NetV2 multi-seed training loop
            _src = _src.split('track_a_oof, track_a_nets')[0]
        _log(f'notebook cell {_i} ...')
        exec(compile(_src, f'nb08_cell_{_i}', 'exec'), globals())
        if _i == 9 and 'X1' in globals():
            del X1; gc.collect()
    if 'mirror_raw_torch' not in globals():
        _KEEP_FLIP_T = torch.tensor(F2.KEEP_FLIP, dtype=torch.long, device=DEVICE)
        def mirror_raw_torch(raw_t):
            B, S = raw_t.shape[:2]
            y = raw_t.clone()
            rel = y[:, :, :F2.N_KP * 2].view(B, S, F2.N_KP, 2)[:, :, _KEEP_FLIP_T, :]
            rel[:, :, :, 0] *= -1.0
            y[:, :, :F2.N_KP * 2] = rel.reshape(B, S, F2.N_KP * 2)
            y[:, :, F2.N_KP * 2:F2.N_KP * 3] = y[:, :, F2.N_KP * 2:F2.N_KP * 3][:, :, _KEEP_FLIP_T]
            y[:, :, F2.N_KP * 3] *= -1.0
            return y
    _v3 = (HERE / 'colab_train_v3_ucf.py').read_text(encoding='utf-8').split('# PART 6:')[0]
    _log('v3 pipeline (parts 1-5, cached data) ...')
    exec(compile(_v3, 'colab_train_v3_ucf', 'exec'), globals())
    _log('combo trainer ...')
    exec(compile((HERE / 'colab_combo_experiments.py').read_text(encoding='utf-8'), 'colab_combo_experiments', 'exec'), globals())
_log('pipeline ready. windows:', len(DF_ALL), '| device:', DEVICE)

# ------------------------------------------------------------------------------
# 2. PoseLift test frames and labels
# ------------------------------------------------------------------------------
GT_DIR = DATA_ROOT / 'Pickle_files' / 'GT'
M_PL = (DF_ALL.source.values == 'poselift-test')
PL_DF = DF_ALL.loc[M_PL, ['video', 'pid', 't_end', 'label']].reset_index(drop=True)
PL_VIDS = sorted(PL_DF.video.unique())
_all_test = sorted(p.stem for p in (DATA_ROOT / 'Pickle_files').glob('T*/*.pkl') if (GT_DIR / f'{p.stem}.npy').exists())
GT = {v: np.load(GT_DIR / f'{v}.npy').astype(int) for v in _all_test}
VIDS_FE = _all_test   # every test video is scored; a video with no windows can only miss (all frames normal)
_lab = np.concatenate([GT[v] for v in VIDS_FE])
assert set(np.unique(_lab)) <= {0, 1}, np.unique(_lab)
_log(f'PoseLift test: {len(VIDS_FE)} videos ({len(PL_VIDS)} with windows), {len(_lab):,} frames, '
     f'{_lab.mean():.1%} theft frames, {len(PL_DF):,} windows')
X_PL_T = X2_ALL_T[torch.from_numpy(M_PL).to(DEVICE)]
_MID = np.rint((PL_DF.t_end.values - F2.WINDOW_S / 2.0) * FPS_PL).astype(int)
_VID = PL_DF.video.values
MAPPINGS = {'mid': 0, 'stride': 2, 'span': int(round(F2.WINDOW_S * FPS_PL / 2))}

def frame_scores(s, half, smooth=True):
    out = {}
    for v in VIDS_FE:
        n = len(GT[v]); f = np.full(n, -np.inf)
        m = (_VID == v)
        if m.any():
            for off in range(-half, half + 1):
                idx = _MID[m] + off; ok = (idx >= 0) & (idx < n)
                np.maximum.at(f, idx[ok], s[m][ok])
        out[v] = f
    lo = min(float(f[np.isfinite(f)].min()) for f in out.values() if np.isfinite(f).any())
    for v, f in out.items():
        f[~np.isfinite(f)] = lo
        if smooth:
            for sig in range(1, 7):
                f = gaussian_filter1d(f, sigma=sig)
        out[v] = f
    return out

def frame_metrics(s):
    gt = np.concatenate([GT[v] for v in VIDS_FE]); r = {}
    for name, half in MAPPINGS.items():
        fs = frame_scores(s, half)
        r[f'frame_auc_{name}'] = float(roc_auc_score(gt, np.concatenate([fs[v] for v in VIDS_FE])))
    fs = frame_scores(s, MAPPINGS['stride'], smooth=False)
    r['frame_auc_stride_unsmoothed'] = float(roc_auc_score(gt, np.concatenate([fs[v] for v in VIDS_FE])))
    r['window_auc'] = float(weighted_aucs(DF_ALL.iloc[M_PL], s)[0])
    return r

# ------------------------------------------------------------------------------
# 3. Runs (resumable: results and raw window scores saved to Drive after each unit)
# ------------------------------------------------------------------------------
OUT = HERE / 'frame_eval_results.json'
RESF = json.loads(OUT.read_text(encoding='utf-8')) if OUT.exists() else {}
def _save():
    OUT.write_text(json.dumps(RESF, indent=2), encoding='utf-8')

def _members(tr_mask, seed):
    n2 = train_gen(tr_mask, V2R_CFG, seed, include_ucf=False)
    nx = train_gen(tr_mask, UCFPOS_CFG, seed, include_ucf=True)
    return n2, nx

def _report(s2, sx, h4=None):
    s4 = (0.75 * s2 + 0.25 * sx).astype(np.float32)
    res = {'v2_recipe': frame_metrics(s2), 'ucf_pos': frame_metrics(sx), 'olopa_v4': frame_metrics(s4)}
    if h4 is not None:   # alert-budget catch on the 43 PoseLift thefts, thresholds frozen on retails-val
        res['olopa_v4']['catch20'] = float(eval_event_metrics(DF_ALL.iloc[M_PL], s4, h4.thr(DOM_RTM[M_PL], 20), EV['pl_events'], PAD_S))
        res['olopa_v4']['catch10'] = float(eval_event_metrics(DF_ALL.iloc[M_PL], s4, h4.thr(DOM_RTM[M_PL], 10), EV['pl_events'], PAD_S))
    return res, s4

def run_single(cfg_name, tr_mask, seed):
    key = f'{cfg_name}_seed{seed}'
    if key in RESF:
        _log('skip (done):', key); return
    t0 = time.time()
    n2, nx = _members(tr_mask, seed)
    s2, sx = Head._p(n2, X_PL_T), Head._p(nx, X_PL_T)
    res, s4 = _report(s2, sx, Head([n2, nx], [0.75, 0.25]))
    res['_wall_s'] = round(time.time() - t0, 1); res['_n_train_windows'] = int(tr_mask.sum())
    np.savez_compressed(HERE / f'scores_{key}.npz', v2=s2, ucfpos=sx, v4=s4)
    RESF[key] = res; _save()
    _log(key, '| v4 frame AUC (stride) =', round(res['olopa_v4']['frame_auc_stride'], 4),
         '| window AUC =', round(res['olopa_v4']['window_auc'], 4), '| catch20 =', res['olopa_v4'].get('catch20'))
    del n2, nx; gc.collect(); torch.cuda.empty_cache()

def run_folds(seed):
    key = f'our_folds_seed{seed}'
    if key in RESF:
        _log('skip (done):', key); return
    t0 = time.time()
    s2 = np.zeros(len(PL_DF), np.float32); sx = np.zeros(len(PL_DF), np.float32)
    f_pl = FOLDS_ALL[M_PL]
    for k in range(N_FOLDS):
        tr_m = ((FOLDS_ALL != k) | DF_ALL.group.isin(['G2', 'G5', 'G_UCF_TR']).values)
        n2, nx = _members(tr_m, seed)
        mk = (f_pl == k); idx = torch.from_numpy(np.flatnonzero(mk)).to(DEVICE)
        s2[mk] = Head._p(n2, X_PL_T[idx]); sx[mk] = Head._p(nx, X_PL_T[idx])
        _log(f'{key} fold {k} done')
        del n2, nx; gc.collect(); torch.cuda.empty_cache()
    res, s4 = _report(s2, sx)
    res['_wall_s'] = round(time.time() - t0, 1)
    np.savez_compressed(HERE / f'scores_{key}.npz', v2=s2, ucfpos=sx, v4=s4)
    RESF[key] = res; _save()
    _log(key, '| v4 frame AUC (stride) =', round(res['olopa_v4']['frame_auc_stride'], 4),
         '| window AUC =', round(res['olopa_v4']['window_auc'], 4))

M_OFFICIAL = ~M_PL
M_B3 = (DF_ALL.group.isin(['G2', 'G3', 'G4', 'G4_KE', 'G5', 'G_UCF_TR']).values
        | DF_ALL.source.isin(['poselift-train', 'retails-pool']).values)
assert not (M_OFFICIAL & M_PL).any() and not (M_B3 & M_PL).any()

for seed in SEEDS_FE:
    run_single('official_split', M_OFFICIAL, seed)
for seed in SEEDS_FE:
    run_single('store_zero_shot', M_B3, seed)
if RUN_FOLDS:
    for seed in SEEDS_FE:
        run_folds(seed)

# ------------------------------------------------------------------------------
# 4. Summary (mean +- std over seeds)
# ------------------------------------------------------------------------------
def summary():
    rows = {}
    for key, res in RESF.items():
        cfg = key.rsplit('_seed', 1)[0]
        for model, r in res.items():
            if model.startswith('_'): continue
            for metric, v in r.items():
                rows.setdefault((cfg, model, metric), []).append(v)
    print('\n=== FRAME-LEVEL POSELIFT SUMMARY (mean +- std over seeds) ===', flush=True)
    for (cfg, model, metric), vals in sorted(rows.items()):
        print(f'{cfg:16s} {model:10s} {metric:28s} {np.mean(vals):.4f} +- {np.std(vals):.4f}  (n={len(vals)})', flush=True)
    (HERE / 'frame_eval_summary.json').write_text(json.dumps(
        {f'{c}|{m}|{k}': {'mean': float(np.mean(v)), 'std': float(np.std(v)), 'n': len(v)} for (c, m, k), v in rows.items()},
        indent=2), encoding='utf-8')
summary()
_log('ALL DONE')
