# === OLOPA COMBO EXPERIMENTS (v1 / v2 / v3 combinations) ===
# Run in Colab AFTER: notebook setup cells (3-7, 10, 12, 14, 16, 18, 20, 22, 23), mirror_raw_torch,
# and exec of colab_train_v3_ucf.py up to "# PART 6:" (gives DF_ALL, RAW_ALL_T, X2_ALL_T, FOLDS_ALL,
# NetV2DualS10, _augment_v2_fast, _coral_loss_4d, _GradReverse, balanced_incident_weights_v3,
# _calibrate_val, _fetch_ucf_test_ann, IS_VAL_MASK, DF_VAL ...).
#
# Stage 1  run_stage1()              : blends of the finished v1/v2/v3 bundles on UCF-Crime Test (Track C)
# Stage 2  run_variant(name, seed)   : per-fold Track A/B + Track C for
#            'pair'   -> heads v2r (v2 recipe, no UCF), v3r (v3 recipe), ft (v2r fine-tuned on v3 mix),
#                        blend75/50/25 (weight on v2r), route (AlphaPose->v2r, RTMPose->v3r)
#            'lowucf' -> v3 recipe with UCF positive share 0.06 (old domains at v2 shares)
#            'wide'   -> v3 recipe with d=128 (about 4x parameters)
# Results -> /content/drive/MyDrive/Olopa/combo_results.json (resumable; saved after each variant/seed)
import json, time, gc, pickle, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F_nn
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression
import onnxruntime as ort

COMBO_OUT = DRIVE_DIR / 'combo_results.json'
RES = json.loads(COMBO_OUT.read_text(encoding='utf-8')) if COMBO_OUT.exists() else {}
def _save_res():
    COMBO_OUT.write_text(json.dumps(RES, indent=2), encoding='utf-8')

DOM_RTM = (DF_ALL.domain.values == 'RTMPose')

# ------------------------------------------------------------------------------
# Track C window table (UCF-Crime Test), built once and cached in /content
# ------------------------------------------------------------------------------
TC = None
def build_tc(with_v1=True):
    global TC
    cache = Path('/content/tc_windows.pkl')
    if cache.exists():
        TC = pickle.load(open(cache, 'rb')); print('Loaded cached Track C windows:', len(TC['te']), flush=True); return TC
    F1 = None
    if with_v1:
        sys.path.insert(0, str(DRIVE_DIR / 'models'))
        try:
            import olopa_features as F1
        except Exception as e:
            print('[WARN] v1 features unavailable:', e, flush=True); F1 = None
    tracks_db = pickle.load(open(DRIVE_DIR / 'ucf_crime_tracks_trackc.pkl', 'rb'))
    shoplift_ann, normal_vids = {}, []
    for line in _fetch_ucf_test_ann().splitlines():
        p = line.strip().split()
        if len(p) < 6: continue
        vid, typ = p[0], p[1]
        s1, e1, s2, e2 = int(p[2]), int(p[3]), int(p[4]), int(p[5])
        if typ.lower() == 'shoplifting':
            sp = []
            if s1 >= 0 and e1 > s1: sp.append((s1, e1))
            if s2 >= 0 and e2 > s2: sp.append((s2, e2))
            if sp: shoplift_ann[vid] = sp
        elif typ.lower() == 'normal':
            normal_vids.append(vid)
    normal_vids = sorted(normal_vids)[:25]
    vids, X2l, X1l, v1ok, vid_i, te_l, lab_l = [], [], [], [], [], [], []
    events, norm_idx, norm_hours = [], [], 0.0
    def _add_video(vid, spans_s):
        vi = len(vids); vids.append(vid)
        info = tracks_db[vid]
        for pid, tr in info['tracks'].items():
            if len(tr) < 8: continue
            t_grid = np.arange(max(F2.WINDOW_S, tr[0][0] + F2.WINDOW_S / 2.0), tr[-1][0] + 0.01, 0.25)
            for te in t_grid:
                w = F2.window_features(tr, float(te))
                if w is None: continue
                mid = float(te) - F2.WINDOW_S / 2.0
                if spans_s is None: lab = 0
                elif any(a <= mid <= b for a, b in spans_s): lab = 1
                elif not any((a - 2.0) <= mid <= (b + 2.0) for a, b in spans_s): lab = 0
                else: lab = -1
                X2l.append(w.astype(np.float32)); vid_i.append(vi); te_l.append(float(te)); lab_l.append(lab)
                if F1 is not None:
                    w1 = F1.window_features(tr, float(te))
                    v1ok.append(w1 is not None); X1l.append(None if w1 is None else np.asarray(w1, np.float32))
        return vi
    for vid, fspans in sorted(shoplift_ann.items()):
        if vid not in tracks_db: continue
        fps = tracks_db[vid]['nat_fps']
        sec = [(sf / fps, ef / fps) for sf, ef in fspans]
        vi = _add_video(vid, sec)
        for a, b in sec: events.append((vi, a, b, vid))
    for vid in normal_vids:
        if vid not in tracks_db: continue
        norm_hours += tracks_db[vid]['dur_s'] / 3600.0
        norm_idx.append(_add_video(vid, None))
    TC = dict(vids=vids, X2=np.stack(X2l), vid_i=np.array(vid_i), te=np.array(te_l), lab=np.array(lab_l),
              events=events, norm_idx=norm_idx, norm_hours=norm_hours)
    if F1 is not None:
        ok = np.array(v1ok)
        shp = next(x.shape for x in X1l if x is not None)
        TC['v1ok'] = ok
        TC['X1'] = np.stack([x if x is not None else np.zeros(shp, np.float32) for x in X1l])
    TC['mid'] = TC['te'] - F2.WINDOW_S / 2.0
    pickle.dump(TC, open(cache, 'wb'))
    print(f"Track C windows: {len(TC['te'])}, events={len(events)}, normal_h={norm_hours:.3f}", flush=True)
    return TC

def tc_metrics(s, t50, t20, t10, valid=None):
    v = np.ones(len(s), bool) if valid is None else valid
    wm = v & (TC['lab'] >= 0)
    out = dict(window_roc_auc=round(float(roc_auc_score(TC['lab'][wm], s[wm])), 4),
               window_pr_auc=round(float(average_precision_score(TC['lab'][wm], s[wm])), 4))
    if t20 is None:
        return out
    hits, per_ev = {50: 0, 20: 0, 10: 0}, []
    for vi, a, b, vid in TC['events']:
        m = v & (TC['vid_i'] == vi) & (TC['mid'] >= a - 2.0) & (TC['mid'] <= b + 2.0)
        mx = float(s[m].max()) if m.any() else -1.0
        per_ev.append([vid, round(a, 1), round(b, 1), round(mx, 3), int(mx >= t20)])
        for bb, t in ((50, t50), (20, t20), (10, t10)):
            hits[bb] += int(mx >= t)
    fa = {50: 0, 20: 0, 10: 0}
    for vi in TC['norm_idx']:
        m = v & (TC['vid_i'] == vi)
        te, ss = TC['te'][m], s[m]
        for bb, t in ((50, t50), (20, t20), (10, t10)):
            fa[bb] += count_alerts(te[ss >= t])
    n_ev, nh = max(1, len(TC['events'])), max(1e-6, TC['norm_hours'])
    out.update({f'catch_at_{bb}': round(hits[bb] / n_ev, 4) for bb in (50, 20, 10)})
    out.update({f'ucf_norm_fa_at_{bb}': round(fa[bb] / nh, 2) for bb in (50, 20, 10)})
    out['thr'] = [round(float(t50), 4), round(float(t20), 4), round(float(t10), 4)]
    out['per_event'] = per_ev
    return out

# ------------------------------------------------------------------------------
# STAGE 1: blends of finished bundles
# ------------------------------------------------------------------------------
def _ort_scores(onnx_p, X):
    sess = ort.InferenceSession(str(onnx_p), providers=['CPUExecutionProvider'])
    nm = sess.get_inputs()[0].name
    return np.concatenate([sess.run(None, {nm: X[i:i + 4096]})[0].reshape(-1) for i in range(0, len(X), 4096)])

def _json_thrs(p):
    t = json.load(open(p)).get('thresholds', {})
    def pick(b, word):
        for k, v in t.items():
            kl = str(k).lower()
            if kl == str(b) or kl.startswith(f'{b}_') or f'~{b}/h' in kl or kl.startswith(word): return float(v)
    return pick(50, 'sensitive'), pick(20, 'balanced'), pick(10, 'strict')

def run_stage1():
    build_tc()
    B2, B3 = DRIVE_DIR, DRIVE_DIR / 'olopa_v3_bundle'  # shipped v2 lives at MyDrive/Olopa/olopa_theft_v2.*
    models = {'v2': (B2 / 'olopa_theft_v2.onnx', B2 / 'olopa_theft_v2.json'),
              'v3s0': (B3 / 'olopa_theft_v3_seed0.onnx', B3 / 'olopa_theft_v3_seed0.json'),
              'v3s2': (B3 / 'olopa_theft_v3.onnx', B3 / 'olopa_theft_v3.json')}
    Xv = X2_ALL[IS_VAL_MASK].astype(np.float32)
    S, SV, out = {}, {}, {}
    for nm, (op, jp) in models.items():
        S[nm] = _ort_scores(op, TC['X2']); SV[nm] = _ort_scores(op, Xv)
        out[nm] = tc_metrics(S[nm], *_json_thrs(jp))
        cal = _calibrate_val(DF_VAL, SV[nm], val_hours=EV['val_hours'])
        out[nm]['recal_thr_check'] = [round(cal[50], 4), round(cal[20], 4), round(cal[10], 4)]
    def blend(name, parts):
        s = sum(w * S[m] for m, w in parts); sv = sum(w * SV[m] for m, w in parts)
        cal = _calibrate_val(DF_VAL, sv, val_hours=EV['val_hours'])
        out[name] = tc_metrics(s, cal[50], cal[20], cal[10])
    blend('v2_75+v3s2_25', [('v2', 0.75), ('v3s2', 0.25)])
    blend('v2_50+v3s2_50', [('v2', 0.5), ('v3s2', 0.5)])
    blend('v2_25+v3s2_75', [('v2', 0.25), ('v3s2', 0.75)])
    blend('v2_50+v3s0_50', [('v2', 0.5), ('v3s0', 0.5)])
    blend('v2+v3s0+v3s2_mean', [('v2', 1 / 3), ('v3s0', 1 / 3), ('v3s2', 1 / 3)])
    s_mx = np.maximum(S['v2'], S['v3s2']); sv_mx = np.maximum(SV['v2'], SV['v3s2'])
    cal = _calibrate_val(DF_VAL, sv_mx, val_hours=EV['val_hours'])
    out['max(v2,v3s2)'] = tc_metrics(s_mx, cal[50], cal[20], cal[10])
    v1o, v1j = DRIVE_DIR / 'models' / 'olopa_theft_v1.onnx', DRIVE_DIR / 'models' / 'olopa_theft_v1.json'
    if 'X1' in TC and v1o.exists():
        ok = TC['v1ok']
        s1 = np.zeros(len(TC['te']), np.float32); s1[ok] = _ort_scores(v1o, TC['X1'][ok])
        out['v1'] = tc_metrics(s1, *_json_thrs(v1j), valid=ok)
        out['v1 (AUC only, same windows as blends)'] = tc_metrics(s1, None, None, None, valid=ok)
        out['v1+v2_50 (AUC only)'] = tc_metrics(0.5 * s1 + 0.5 * S['v2'], None, None, None, valid=ok)
        out['v1+v2+v3s2_mean (AUC only)'] = tc_metrics((s1 + S['v2'] + S['v3s2']) / 3, None, None, None, valid=ok)
    RES['stage1'] = out; _save_res()
    print('=== STAGE 1 (Track C, UCF-Crime Test) ===', flush=True)
    for k, r in out.items():
        print(f"{k:38s} AUC {r['window_roc_auc']:.4f} PR {r['window_pr_auc']:.4f}" +
              (f" | c20 {r['catch_at_20']:.2f} fa20 {r['ucf_norm_fa_at_20']:.1f} | c10 {r['catch_at_10']:.2f} fa10 {r['ucf_norm_fa_at_10']:.1f}" if 'catch_at_20' in r else ''), flush=True)
    return out

# ------------------------------------------------------------------------------
# STAGE 2/3: generic trainer + heads
# ------------------------------------------------------------------------------
V2R_CFG = dict(emb_dim=24, bs=512, pos_repeat=2, shares=(0.45, 0.25, 0.30, 0.0), pos_w_cap=20.0, neg_focal=0.5,
               lr=9e-4, epochs=16, swa_start=10, w_dom=1.2, w_dann=1.6, lam_grl=1.6, w_rev=0.18, rev_margin=0.90, d=64)
V3R_CFG = dict(V2R_CFG, shares=(0.38, 0.20, 0.24, 0.18))
FT_CFG = dict(V3R_CFG, lr=2e-4, epochs=5, swa_start=2)
LOWUCF_CFG = dict(V3R_CFG, shares=(0.45, 0.25, 0.30, 0.06))
WIDE_CFG = dict(V3R_CFG, d=128)

def train_gen(tr_mask, cfg, seed=0, include_ucf=True, init_state=None):
    torch.manual_seed(seed); np.random.seed(seed)
    is_tr = tr_mask & (~DF_ALL.source.isin(['retails-val', 'retails-eval']).values) & (DF_ALL.label.values >= 0)
    is_ucf_all = (DF_ALL.group.values == 'G_UCF_TR')
    if not include_ucf:
        is_tr &= ~is_ucf_all
    if cfg.get('ucf_neg_frac', 1.0) < 1.0:
        rng_u = np.random.default_rng(seed + 123)
        neg_u = is_tr & is_ucf_all & (DF_ALL.label.values == 0)
        is_tr &= ~(neg_u & (rng_u.random(len(DF_ALL)) >= cfg['ucf_neg_frac']))
    df_tr = DF_ALL.iloc[is_tr]
    is_ucf = is_ucf_all[is_tr].astype(np.float32)
    w_inc = balanced_incident_weights_v3(df_tr, *cfg['shares'])
    is_rtm = (df_tr.domain.values == 'RTMPose').astype(np.float32)
    idx_t = torch.from_numpy(np.flatnonzero(is_tr)).to(DEVICE)
    r_tr = RAW_ALL_T[idx_t]
    Rt = torch.cat([r_tr, mirror_raw_torch(r_tr)], dim=0)
    yt = torch.from_numpy(np.r_[df_tr.label.values, df_tr.label.values].astype(np.float32)).to(DEVICE)
    wt = torch.from_numpy(np.r_[w_inc, w_inc].astype(np.float32)).to(DEVICE)
    dt = torch.from_numpy(np.r_[is_rtm, is_rtm].astype(np.float32)).to(DEVICE)
    ut = torch.from_numpy(np.r_[is_ucf, is_ucf].astype(np.float32)).to(DEVICE)
    if cfg['pos_repeat'] > 1:
        pm = torch.nonzero(yt > 0.5, as_tuple=True)[0]
        Rt = torch.cat([Rt] + [Rt[pm]] * (cfg['pos_repeat'] - 1), dim=0)
        yt = torch.cat([yt] + [yt[pm]] * (cfg['pos_repeat'] - 1), dim=0)
        wt = torch.cat([wt] + [wt[pm]] * (cfg['pos_repeat'] - 1), dim=0)
        dt = torch.cat([dt] + [dt[pm]] * (cfg['pos_repeat'] - 1), dim=0)
        ut = torch.cat([ut] + [ut[pm]] * (cfg['pos_repeat'] - 1), dim=0)
    if cfg.get('ucf_in_dom', True):
        rtm0_pool = torch.nonzero((yt < 0.5) & (dt > 0.5), as_tuple=True)[0]
    else:  # UCF rows never enter the CORAL/DANN alignment batches
        rtm0_pool = torch.nonzero((yt < 0.5) & (dt > 0.5) & (ut < 0.5), as_tuple=True)[0]
    alp0_pool = torch.nonzero((yt < 0.5) & (dt < 0.5), as_tuple=True)[0]
    pos_w = min(cfg['pos_w_cap'], float((yt == 0).sum().item()) / max(1.0, float((yt == 1).sum().item())))
    net = NetV2DualS10(d=cfg.get('d', 64), emb_dim=24, leg_w=0.25, vel_scale=1.5).to(DEVICE)
    if init_state is not None:
        net.load_state_dict(init_state)
    dom_head = nn.Sequential(nn.Linear(24, 24), nn.GELU(), nn.Linear(24, 1)).to(DEVICE)
    params = list(net.parameters()) + list(dom_head.parameters())
    opt = torch.optim.AdamW(params, lr=cfg['lr'], weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg['epochs'])
    swa_state, swa_n = None, 0
    for ep in range(cfg['epochs']):
        net.train(); dom_head.train()
        lam_grl = cfg['lam_grl'] * min(1.0, (ep + 1) / max(1.0, 0.35 * cfg['epochs']))
        perm = torch.randperm(len(yt), device=DEVICE)
        for idx in perm.split(cfg['bs']):
            rb, yb, wb, db = Rt[idx], yt[idx], wt[idx], dt[idx]
            xb = _augment_v2_fast(rb, db=db, alp_only_rtm_aug=True)
            z, logit = net.encode(xb)
            neg_w = torch.sigmoid(logit.detach()).pow(cfg['neg_focal']) if cfg['neg_focal'] > 0 else torch.ones_like(wb)
            sample_w = torch.where(yb > 0.5, pos_w * wb, neg_w)
            loss = (F_nn.binary_cross_entropy_with_logits(logit, yb, reduction='none') * sample_w).mean()
            if len(rtm0_pool) >= 16 and len(alp0_pool) >= 16:
                r_idx = rtm0_pool[torch.randint(0, len(rtm0_pool), (128,), device=DEVICE)]
                a_idx = alp0_pool[torch.randint(0, len(alp0_pool), (128,), device=DEVICE)]
                zr, _ = net.encode(_augment_v2_fast(Rt[r_idx], db=dt[r_idx], alp_only_rtm_aug=True))
                za, _ = net.encode(_augment_v2_fast(Rt[a_idx], db=dt[a_idx], alp_only_rtm_aug=True))
                loss = loss + cfg['w_dom'] * _coral_loss_4d(zr, za)
                d_log = dom_head(_GradReverse.apply(torch.cat([zr, za], dim=0), lam_grl)).squeeze(1)
                d_tgt = torch.cat([torch.ones(128, device=DEVICE), torch.zeros(128, device=DEVICE)], dim=0)
                loss = loss + cfg['w_dann'] * F_nn.binary_cross_entropy_with_logits(d_log, d_tgt)
            m_pos_idx = torch.nonzero(yb > 0.5, as_tuple=True)[0]
            if len(m_pos_idx) >= 2:
                m_pos_idx = m_pos_idx[:96]
                x_rev = _augment_v2_fast(torch.flip(rb[m_pos_idx], dims=[1]), db=db[m_pos_idx], alp_only_rtm_aug=True)
                _, logit_rev = net.encode(x_rev)
                gate = torch.sigmoid(logit[m_pos_idx].detach())
                l_rev = (torch.relu(logit_rev - logit[m_pos_idx] + cfg['rev_margin']) * wb[m_pos_idx] * gate).mean()
                loss = loss + cfg['w_rev'] * l_rev
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
        sched.step()
        if cfg['swa_start'] <= ep:
            if swa_state is None:
                swa_state = {k: v.detach().clone() for k, v in net.state_dict().items()}; swa_n = 1
            else:
                for k, v in net.state_dict().items(): swa_state[k].add_(v.detach())
                swa_n += 1
    if swa_state is not None and swa_n > 0:
        for k in swa_state: swa_state[k] = swa_state[k] / float(swa_n)
        net.load_state_dict(swa_state)
    net.eval()
    del Rt, yt, wt, dt, ut; torch.cuda.empty_cache()
    return net

class Head:
    def __init__(self, nets, w=None, route=False):
        self.nets, self.w, self.route = nets, w, route
        self.calibrate()
    @staticmethod
    def _p(net, Xt, want_z=False):
        net.eval(); ps, zs = [], []
        with torch.no_grad():
            for i in range(0, len(Xt), 8192):
                z, lg = net.encode(Xt[i:i + 8192])
                ps.append(torch.sigmoid(lg).cpu().numpy())
                if want_z: zs.append(z.cpu().numpy())
        p = np.concatenate(ps) if ps else np.zeros(0, np.float32)
        return (p, np.concatenate(zs)) if want_z else p
    def score(self, Xt, dom):
        ps = [self._p(n, Xt) for n in self.nets]
        if self.route: return np.where(dom, ps[1], ps[0]).astype(np.float32)
        if len(ps) == 1: return ps[0]
        return sum(w * p for w, p in zip(self.w, ps)).astype(np.float32)
    def score_mask(self, m):
        return self.score(X2_ALL_T[torch.from_numpy(m).to(DEVICE)], DOM_RTM[m])
    def emb_mask(self, m):
        if len(self.nets) != 1: return None
        return self._p(self.nets[0], X2_ALL_T[torch.from_numpy(m).to(DEVICE)], want_z=True)[1]
    def calibrate(self):
        Xv = X2_ALL_T[torch.from_numpy(IS_VAL_MASK).to(DEVICE)]
        if self.route:
            self.thr_a = _calibrate_val(DF_VAL, self._p(self.nets[0], Xv), val_hours=EV['val_hours'])
            self.thr_r = _calibrate_val(DF_VAL, self._p(self.nets[1], Xv), val_hours=EV['val_hours'])
        else:
            self.thr_a = self.thr_r = _calibrate_val(DF_VAL, self.score(Xv, np.zeros(int(IS_VAL_MASK.sum()), bool)), val_hours=EV['val_hours'])
    def thr(self, dom, b):
        return np.where(dom, self.thr_r[b], self.thr_a[b]).astype(np.float32)

def build_pair(tr_mask, seed):
    n2 = train_gen(tr_mask, V2R_CFG, seed, include_ucf=False)
    n3 = train_gen(tr_mask, V3R_CFG, seed, include_ucf=True)
    nf = train_gen(tr_mask, FT_CFG, seed, include_ucf=True, init_state={k: v.clone() for k, v in n2.state_dict().items()})
    return {'v2r': Head([n2]), 'v3r': Head([n3]), 'ft': Head([nf]),
            'blend75': Head([n2, n3], [0.75, 0.25]), 'blend50': Head([n2, n3], [0.5, 0.5]),
            'blend25': Head([n2, n3], [0.25, 0.75]), 'route': Head([n2, n3], route=True)}
def build_lowucf(tr_mask, seed): return {'lowucf': Head([train_gen(tr_mask, LOWUCF_CFG, seed)])}
def build_wide(tr_mask, seed): return {'wide': Head([train_gen(tr_mask, WIDE_CFG, seed)])}
UCFPOS_CFG = dict(V3R_CFG, ucf_neg_frac=0.0)                      # UCF thefts only, no UCF hard-normals
NODOM_CFG = dict(V3R_CFG, ucf_in_dom=False)                       # UCF kept out of CORAL/DANN
UCFLITE_CFG = dict(V3R_CFG, ucf_neg_frac=0.1, ucf_in_dom=False)   # 10% of UCF hard-normals + out of CORAL/DANN
def build_ucfpos(tr_mask, seed): return {'ucfpos': Head([train_gen(tr_mask, UCFPOS_CFG, seed)])}
def build_nodom(tr_mask, seed): return {'nodom': Head([train_gen(tr_mask, NODOM_CFG, seed)])}
def build_ucflite(tr_mask, seed): return {'ucflite': Head([train_gen(tr_mask, UCFLITE_CFG, seed)])}
def _make_pair_builder(cfg, tag):
    # v2r (no UCF) blended with a UCF-trained partner; keeps v2r's AlphaPose/PoseLift ranking
    def b(tr_mask, seed):
        n2 = train_gen(tr_mask, V2R_CFG, seed, include_ucf=False)
        nx = train_gen(tr_mask, cfg, seed, include_ucf=True)
        return {f'{tag}_v2r': Head([n2]), f'{tag}_x': Head([nx]),
                f'{tag}_b75': Head([n2, nx], [0.75, 0.25]), f'{tag}_b50': Head([n2, nx], [0.5, 0.5]),
                f'{tag}_b25': Head([n2, nx], [0.25, 0.75])}
    return b
BUILDERS = {'pair': build_pair, 'lowucf': build_lowucf, 'wide': build_wide,
            'ucfpos': build_ucfpos, 'nodom': build_nodom, 'ucflite': build_ucflite,
            'pairpos': _make_pair_builder(UCFPOS_CFG, 'pp'),
            'pairnodom': _make_pair_builder(NODOM_CFG, 'pn'),
            'pairlite': _make_pair_builder(UCFLITE_CFG, 'pt')}

def run_variant(vname, seed=0):
    key = f'{vname}_seed{seed}'
    if key in RES.get('stage2', {}):
        print('skip (done):', key, flush=True); return RES['stage2'][key]
    if TC is None: build_tc()
    builder = BUILDERS[vname]
    t0 = time.time(); N = len(DF_ALL)
    oof, fold_heads = {}, {}
    for k in range(N_FOLDS):
        tr_m = ((FOLDS_ALL != k) | DF_ALL.group.isin(['G2', 'G5', 'G_UCF_TR']).values)
        hs = builder(tr_m, seed)
        te_m = (FOLDS_ALL == k)
        for hn, h in hs.items():
            d = oof.setdefault(hn, dict(s=np.zeros(N, np.float32), t20=np.zeros(N, np.float32), t10=np.zeros(N, np.float32), z=None))
            d['s'][te_m] = h.score_mask(te_m)
            d['t20'][te_m] = h.thr(DOM_RTM[te_m], 20); d['t10'][te_m] = h.thr(DOM_RTM[te_m], 10)
            z = h.emb_mask(te_m)
            if z is not None:
                if d['z'] is None: d['z'] = np.zeros((N, z.shape[1]), np.float32)
                d['z'][te_m] = z
        fold_heads[k] = hs
        print(f'[{key}] fold {k} done ({time.time() - t0:.0f}s)', flush=True)

    m_pl = (DF_ALL.source.values == 'poselift-test'); m_stg = (DF_ALL.source.values == 'retails-staged')
    m_ev = (DF_ALL.source.values == 'retails-eval'); m_af = DF_ALL.group.isin(['G3', 'G4']).values
    af_evs = [ev for ev in EV['manifest_events'] if ev[4] in ('G3', 'G4')]
    ev_map = {}
    for vid, a, b, _, _ in af_evs: ev_map.setdefault(vid, []).append((a, b))
    dur_map = {v: EV['manifest_min'][v] for v in DF_ALL.loc[m_af, 'video'].unique()}
    m_g2 = (DF_ALL.group.values == 'G2')
    m_tr_b3 = (DF_ALL.group.isin(['G2', 'G3', 'G4', 'G4_KE', 'G5', 'G_UCF_TR']).values | DF_ALL.source.isin(['poselift-train', 'retails-pool']).values)
    hb1 = builder(DF_ALL.group.isin(['G1', 'G2', 'G5', 'G_UCF_TR']).values, seed); print(f'[{key}] B1 trained', flush=True)
    hb2 = builder(DF_ALL.group.isin(['G1', 'G3', 'G4', 'G4_KE', 'G5', 'G_UCF_TR']).values, seed); print(f'[{key}] B2 trained', flush=True)
    hb3 = builder(m_tr_b3, seed); print(f'[{key}] B3 trained', flush=True)
    hall = builder(np.ones(N, bool), seed); print(f'[{key}] all-data trained ({time.time() - t0:.0f}s)', flush=True)

    m_pos_ta = (DF_ALL.label.values == 1) & (FOLDS_ALL >= 0)
    X_rev_t = _reverse_from_raw_fast(RAW_ALL_T[torch.nonzero(torch.from_numpy(m_pos_ta), as_tuple=True)[0].to(DEVICE)])
    f_ta = FOLDS_ALL[m_pos_ta]; dom_ta = DOM_RTM[m_pos_ta]
    m_norm = (DF_ALL.label.values == 0) & (FOLDS_ALL >= 0)
    Xtc = torch.from_numpy(TC['X2']).to(DEVICE); dom_tc = np.ones(len(TC['te']), bool)
    out = {}
    for hn, d in oof.items():
        s, t20, t10 = d['s'], d['t20'], d['t10']
        auc_pl, ap_pl = weighted_aucs(DF_ALL.iloc[m_pl], s[m_pl])
        auc_stg, _ = weighted_aucs(DF_ALL.iloc[m_stg], s[m_stg])
        auc_af, _ = weighted_aucs(DF_ALL.iloc[m_af], s[m_af])
        r = dict(auc_pl=auc_pl, ap_pl=ap_pl,
                 pl20=eval_event_metrics(DF_ALL.iloc[m_pl], s[m_pl], t20[m_pl], EV['pl_events'], PAD_S),
                 pl10=eval_event_metrics(DF_ALL.iloc[m_pl], s[m_pl], t10[m_pl], EV['pl_events'], PAD_S),
                 fa20=eval_event_metrics(DF_ALL.iloc[m_ev], s[m_ev], t20[m_ev], [], 0, normal_only=True) / EV['eval_hours'],
                 fa10=eval_event_metrics(DF_ALL.iloc[m_ev], s[m_ev], t10[m_ev], [], 0, normal_only=True) / EV['eval_hours'],
                 auc_stg=auc_stg,
                 stg20=eval_event_metrics(DF_ALL.iloc[m_stg], s[m_stg], t20[m_stg], EV['stg_events'], STG_PAD_S),
                 af_cv=auc_af, af_fa=eval_clip_false_rates(DF_ALL.iloc[m_af], s[m_af], t20[m_af], ev_map, dur_map)[0])
        h1 = hb1[hn]; s1 = h1.score_mask(m_af)
        r['b1_auc'] = weighted_aucs(DF_ALL.iloc[m_af], s1)[0]
        r['b1_cat'] = eval_event_metrics(DF_ALL.iloc[m_af], s1, h1.thr(DOM_RTM[m_af], 20), af_evs, PAD_S)
        r['b1_fa'] = eval_clip_false_rates(DF_ALL.iloc[m_af], s1, h1.thr(DOM_RTM[m_af], 20), ev_map, dur_map)[0]
        h2 = hb2[hn]; s2 = h2.score_mask(m_g2)
        r['b2_auc'] = weighted_aucs(DF_ALL.iloc[m_g2], s2)[0]
        r['b2_cat'] = eval_event_metrics(DF_ALL.iloc[m_g2], s2, h2.thr(DOM_RTM[m_g2], 20), [ev for ev in EV['manifest_events'] if ev[4] == 'G2'], PAD_S)
        h3 = hb3[hn]; s3 = h3.score_mask(m_pl)
        r['b3_auc'] = weighted_aucs(DF_ALL.iloc[m_pl], s3)[0]
        r['b3_cat'] = eval_event_metrics(DF_ALL.iloc[m_pl], s3, h3.thr(DOM_RTM[m_pl], 20), EV['pl_events'], PAD_S)
        s_pos = s[m_pos_ta]; s_rev = np.zeros_like(s_pos)
        for k in range(N_FOLDS):
            mk = (f_ta == k)
            if mk.any(): s_rev[mk] = fold_heads[k][hn].score(X_rev_t[torch.from_numpy(mk).to(DEVICE)], dom_ta[mk])
        r['s1_auc'] = float(roc_auc_score(np.r_[np.ones(len(s_pos)), np.zeros(len(s_rev))], np.r_[s_pos, s_rev]))
        r['s1_d'] = float(s_pos.mean() - s_rev.mean())
        r['s2_pr'] = float('nan')
        if d['z'] is not None:
            z_n, d_n = d['z'][m_norm], DOM_RTM[m_norm].astype(int)
            rng = np.random.default_rng(0); idx = np.arange(len(d_n)); rng.shuffle(idx); sp = int(0.7 * len(idx))
            clf = LogisticRegression(max_iter=500, class_weight='balanced').fit(z_n[idx[:sp]], d_n[idx[:sp]])
            r['s2_pr'] = float(roc_auc_score(d_n[idx[sp:]], clf.predict_proba(z_n[idx[sp:]])[:, 1]))
        ha = hall[hn]; s_tc = ha.score(Xtc, dom_tc)
        r['track_c'] = tc_metrics(s_tc, ha.thr_r[50], ha.thr_r[20], ha.thr_r[10])
        out[hn] = {k2: (round(float(v), 4) if isinstance(v, (float, np.floating, int, np.integer)) else v) for k2, v in r.items()}
    out['_wall_s'] = round(time.time() - t0, 1)
    RES.setdefault('stage2', {})[key] = out; _save_res()
    del fold_heads, hb1, hb2, hb3, hall, X_rev_t, Xtc; gc.collect(); torch.cuda.empty_cache()
    print_summary(key)
    return out

SUM_KEYS = ['auc_pl', 'pl20', 'pl10', 'auc_stg', 'stg20', 'af_cv', 'af_fa', 'b1_auc', 'b1_cat', 'b1_fa', 'b2_auc', 'b2_cat', 'b3_auc', 's1_auc', 's2_pr']
def print_summary(key=None):
    for k, res in RES.get('stage2', {}).items():
        if key and k != key: continue
        print(f'=== {k} ({res.get("_wall_s")}s) ===', flush=True)
        for hn, r in res.items():
            if hn.startswith('_'): continue
            tc = r['track_c']
            print(f"{hn:8s} " + ' '.join(f"{sk}={r[sk]}" for sk in SUM_KEYS) +
                  f" | TC auc={tc['window_roc_auc']} pr={tc['window_pr_auc']} c20={tc['catch_at_20']} fa20={tc['ucf_norm_fa_at_20']} c10={tc['catch_at_10']} fa10={tc['ucf_norm_fa_at_10']}", flush=True)

print('combo experiments loaded. N_FOLDS =', N_FOLDS, '| wide params:',
      sum(p.numel() for p in NetV2DualS10(d=128, emb_dim=24).parameters()), '| base params:',
      sum(p.numel() for p in NetV2DualS10(d=64, emb_dim=24).parameters()), flush=True)
