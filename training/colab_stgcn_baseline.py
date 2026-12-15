# === SUPERVISED ST-GCN BASELINE ON EXACT OLOPA V2 SPLITS (clean_gold_manifest.json) ===
# Runs in Colab after the cells of 08_olopa_v2_pipeline.py (opened as a notebook) are loaded
# (expects DF, RAW, X2, EV, DEVICE, F2, FOLDS_A, count_alerts, eval_event_metrics,
#  weighted_aucs, eval_clip_false_rates, PAD_S, STG_PAD_S, unpack_raw_torch, mirror_raw_torch).
#
# Compares TWO supervised ST-GCN variants against Olopa v2 (S18_EMA, 0.724 AUC / 51.2% @20/h):
#   1. STGCN_Vanilla_S0: Standard academic supervised ST-GCN (3-channel (x,y,vis) skeleton,
#      plain BCE + AdamW + cosine LR, NO Olopa CORAL/DANN/time-reversal/SWA tricks).
#   2. STGCN_S18Recipe_S0: Same ST-GCN backbone trained with Olopa's full S18_EMA recipe
#      (CORAL + DANN + time-reversal causality loss + SWA) for pure architecture comparison.

import os, time, gc, json
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F_nn
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

if 'mirror_raw_torch' not in globals():   # only defined in notebook training cells (26+); same def as colab_multiseed_s18_ema.py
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

if 'RAW_T' not in globals():
    RAW_T = torch.from_numpy(RAW).to(DEVICE)
if 'X2_T' not in globals():
    X2_T = torch.from_numpy(X2).to(DEVICE)

if 'N_FOLDS' not in globals():
    N_FOLDS = 5
if 'FOLDS_A' not in globals():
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
        af_incs = sorted(df.loc[df.group.isin(['G3', 'G4', 'G4_KE']), 'incident'].unique())
        af_map = {inc: i % N_FOLDS for i, inc in enumerate(af_incs)}
        m_af = df.group.isin(['G3', 'G4', 'G4_KE']).values
        folds[m_af] = df.loc[m_af, 'incident'].map(af_map).values
        return folds
    FOLDS_A = assign_track_a_folds(DF)

# --- Reuse exact helper functions if not already defined in namespace ---
def _calibrate_thresholds_exact_val(val_df, val_scores, val_hours, budgets=(50, 20, 10)):
    vdf = val_df.reset_index(drop=True)
    by_vid = {n: g.index.values for n, g in vdf.groupby('video')}
    t_ends = vdf.t_end.values
    cands = np.unique(np.quantile(val_scores, np.r_[np.linspace(0.3, 0.99, 200), np.linspace(0.99, 0.99999, 1300)]))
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

def _smooth_3tap_fast(arr, mask):
    m = mask
    while m.ndim < arr.ndim:
        m = m.unsqueeze(-1)
    zm, za = torch.zeros_like(m[:, :1]), torch.zeros_like(arr[:, :1])
    m_l, m_r = torch.cat([zm, m[:, :-1]], dim=1), torch.cat([m[:, 1:], zm], dim=1)
    a_l, a_r = torch.cat([za, arr[:, :-1]], dim=1), torch.cat([arr[:, 1:], za], dim=1)
    num = 0.50 * m * arr + 0.25 * m_l * a_l + 0.25 * m_r * a_r
    den = 0.50 * m + 0.25 * m_l + 0.25 * m_r
    return torch.where(m > 0.5, num / den.clamp_min(1e-6), torch.zeros_like(arr))

def _vel_causal_fast(arr, mask):
    m = mask > 0.5
    z0 = torch.zeros_like(arr[:, :1])
    mv1 = m[:, 1:2] & m[:, 0:1]
    while mv1.ndim < arr.ndim:
        mv1 = mv1.unsqueeze(-1)
    v1 = torch.where(mv1, arr[:, 1:2] - arr[:, 0:1], z0)
    m2 = m[:, 2:] & m[:, :-2]
    m1 = m[:, 2:] & m[:, 1:-1] & (~m2)
    while m2.ndim < arr.ndim:
        m2 = m2.unsqueeze(-1); m1 = m1.unsqueeze(-1)
    v2 = torch.where(m2, 0.5 * (arr[:, 2:] - arr[:, :-2]), torch.where(m1, arr[:, 2:] - arr[:, 1:-1], torch.zeros_like(arr[:, 2:])))
    return torch.cat([z0, v1, v2], dim=1)

_J_VEL_IDX = [F2.K_LWRI, F2.K_RWRI, F2.K_LELB, F2.K_RELB]
_W_IDX = [F2.K_LWRI, F2.K_RWRI]

def _recompute_derived_fast(pts_raw, vis, anc_rel, step_valid, has_hips):
    B, S = pts_raw.shape[:2]
    pts_s = _smooth_3tap_fast(pts_raw, vis)
    anc_s = _smooth_3tap_fast(anc_rel, step_valid)
    v_j = _vel_causal_fast(pts_s[:, :, _J_VEL_IDX], vis[:, :, _J_VEL_IDX]).reshape(B, S, 8)
    v_an = _vel_causal_fast(anc_s, step_valid)
    wv = vis[:, :, _W_IDX]
    wx, wy = pts_s[:, :, _W_IDX, 0], pts_s[:, :, _W_IDX, 1]
    d_torso = torch.sqrt(wx * wx + (wy - wy.clamp(0.0, 1.0)) ** 2 + 1e-12) * wv
    d_hip = torch.sqrt(wx * wx + wy * wy + 1e-12) * wv
    v_rad = _vel_causal_fast(d_torso, wv)
    y_sh = (wy - 1.0) * wv
    wb = torch.stack([d_torso, d_hip, v_rad, y_sh], dim=-1).reshape(B, S, 8)
    return torch.cat([
        pts_s.reshape(B, S, F2.N_KP * 2),
        vis, anc_s, v_j, v_an, wb,
        has_hips.unsqueeze(-1), step_valid.unsqueeze(-1)
    ], dim=-1)

def _augment_v2_fast(raw_b, db=None, alp_only_rtm_aug=True):
    B, S = raw_b.shape[:2]
    dev = raw_b.device
    pts, vis, anc, step_valid, has_hips = unpack_raw_torch(raw_b)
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
    occ = (torch.rand(B, 1, device=dev) < 0.10)
    if alp_only_rtm_aug and db is not None:
        is_alp = (db < 0.5).view(B, 1)
        step_drop = is_alp & (torch.rand(B, 1, device=dev) < 0.25) & (torch.rand(B, S, device=dev) < 0.15)
        sv_new = step_valid * (~step_drop).float()
        ok_sv = (sv_new.sum(dim=1, keepdim=True) >= (S // 2))
        step_valid = torch.where(ok_sv, sv_new, step_valid)
        leg_occ = is_alp.unsqueeze(-1) & (torch.rand(B, 1, 1, device=dev) < 0.35)
        keep_mask[:, :, 9:13] = torch.where(leg_occ, torch.zeros_like(keep_mask[:, :, 9:13]), keep_mask[:, :, 9:13])
        occ = occ | (is_alp & (torch.rand(B, 1, device=dev) < 0.12))
    vis = vis * keep_mask * step_valid.unsqueeze(-1)
    vis = torch.cat([
        vis[:, :, :7],
        torch.where(occ.unsqueeze(-1), torch.zeros_like(vis[:, :, 7:9]), vis[:, :, 7:9]),
        vis[:, :, 9:]
    ], dim=2)
    has_hips = torch.where(occ, torch.zeros_like(has_hips), has_hips) * step_valid
    pts = pts * vis.unsqueeze(-1)
    anc = anc * step_valid.unsqueeze(-1)
    return _recompute_derived_fast(pts, vis, anc, step_valid, has_hips)

def _reverse_from_raw_fast(raw_b):
    pts, vis, anc, step_valid, has_hips = unpack_raw_torch(torch.flip(raw_b, dims=[1]))
    return _recompute_derived_fast(pts, vis, anc, step_valid, has_hips)

class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)
    @staticmethod
    def backward(ctx, grad_out):
        return -ctx.lam * grad_out, None


# ==============================================================================
# Standard Spatial-Temporal Graph Convolutional Network (ST-GCN, Yan et al. 2018)
# Graph over F2.KEEP_KP (13 joints):
#   0: nose, 1: L_sh, 2: R_sh, 3: L_elb, 4: R_elb, 5: L_wri, 6: R_wri,
#   7: L_hip, 8: R_hip, 9: L_knee, 10: R_knee, 11: L_ank, 12: R_ank
# ==============================================================================
def build_stgcn_adjacency():
    V = F2.N_KP  # 13
    edges = [
        (0, 1), (0, 2), (1, 2),
        (1, 3), (3, 5),
        (2, 4), (4, 6),
        (1, 7), (2, 8), (7, 8),
        (7, 9), (9, 11),
        (8, 10), (10, 12),
    ]
    # Hop distance from torso center (L_hip=7, R_hip=8, L_sh=1, R_sh=2 -> dist 0/1)
    dist_center = {1: 1, 2: 1, 7: 1, 8: 1, 0: 2, 3: 2, 4: 2, 9: 2, 10: 2, 5: 3, 6: 3, 11: 3, 12: 3}

    def norm_adj(mat):
        deg = mat.sum(axis=1)
        d_inv = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-8)), 0.0)
        return (d_inv[:, None] * mat * d_inv[None, :]).astype(np.float32)

    A_self = np.eye(V, dtype=np.float32)
    A_in = np.zeros((V, V), dtype=np.float32)   # neighbor closer to torso center
    A_out = np.zeros((V, V), dtype=np.float32)  # neighbor farther from torso center
    for u, v in edges:
        for a, b in ((u, v), (v, u)):
            if dist_center[b] < dist_center[a]:
                A_in[a, b] = 1.0
            elif dist_center[b] > dist_center[a]:
                A_out[a, b] = 1.0
            else:
                A_in[a, b] = 0.5
                A_out[a, b] = 0.5
    return np.stack([norm_adj(A_self), norm_adj(A_in), norm_adj(A_out)], axis=0)  # (3, 13, 13)


class STGCNBlock(nn.Module):
    def __init__(self, in_c, out_c, A, t_kernel=5, dropout=0.15):
        super().__init__()
        K = A.shape[0]
        self.K = K
        self.gcn_conv = nn.Conv2d(in_c, out_c * K, kernel_size=1)
        self.edge_imp = nn.Parameter(torch.ones_like(A))
        self.bn1 = nn.BatchNorm2d(out_c)
        pad_t = (t_kernel - 1) // 2
        self.tcn = nn.Sequential(
            nn.Conv2d(out_c, out_c, kernel_size=(t_kernel, 1), padding=(pad_t, 0)),
            nn.BatchNorm2d(out_c),
            nn.Dropout(dropout),
        )
        self.res = nn.Identity() if in_c == out_c else nn.Sequential(
            nn.Conv2d(in_c, out_c, kernel_size=1),
            nn.BatchNorm2d(out_c),
        )
        self.act = nn.GELU()

    def forward(self, x, A):
        # x: (B, C, T, V)
        B, _, T, V = x.shape
        g = self.gcn_conv(x).view(B, self.K, -1, T, V)
        A_eff = A * self.edge_imp  # (K, V, V)
        # Sum over K spatial partitions: (B, C_out, T, V)
        y = torch.einsum('bkctv,kvw->bctw', g, A_eff)
        y = self.act(self.bn1(y))
        y = self.tcn(y)
        return self.act(y + self.res(x))


class NetSTGCN(nn.Module):
    # Standard 3-layer ST-GCN operating on (x, y, vis) per joint from X2[:, :, 0:39]
    def __init__(self, emb_dim=24):
        super().__init__()
        A_np = build_stgcn_adjacency()
        self.register_buffer('A', torch.from_numpy(A_np))
        self.bn_in = nn.BatchNorm2d(3)
        self.b1 = STGCNBlock(3, 48, self.A, t_kernel=5, dropout=0.10)
        self.b2 = STGCNBlock(48, 64, self.A, t_kernel=5, dropout=0.15)
        self.b3 = STGCNBlock(64, 64, self.A, t_kernel=5, dropout=0.15)
        # Pool across joints & time (mean + max -> 128)
        self.emb_head = nn.Sequential(nn.Linear(128, emb_dim), nn.GELU())
        self.drop = nn.Dropout(0.25)
        self.clf = nn.Linear(emb_dim, 1)

    def encode(self, x):
        # x: (B, T=16, 61) -> extract (side, up, vis) for 13 joints -> (B, 3, 16, 13)
        B, T, _ = x.shape
        pts = x[:, :, :26].view(B, T, 13, 2)
        vis = x[:, :, 26:39].view(B, T, 13, 1)
        g = torch.cat([pts, vis], dim=-1).permute(0, 3, 1, 2).contiguous()  # (B, 3, T, 13)
        h = self.bn_in(g)
        h = self.b1(h, self.A)
        h = self.b2(h, self.A)
        h = self.b3(h, self.A)
        h_mean = h.mean(dim=(2, 3))
        h_max = h.amax(dim=(2, 3))
        z = self.emb_head(torch.cat([h_mean, h_max], dim=1))
        return z, self.clf(self.drop(z)).squeeze(1)

    def forward(self, x):
        return torch.sigmoid(self.encode(x)[1])


def _balanced_incident_weights(df_sub, pl_share=0.45, stg_share=0.25, rtm_share=0.30):
    y = df_sub.label.values
    w = np.ones(len(df_sub), np.float32)
    pos_m = (y == 1)
    if not pos_m.any():
        return w
    counts = df_sub.loc[pos_m].groupby('incident').size().to_dict()
    w_pos = np.array([1.0 / max(1, counts[inc]) for inc in df_sub.loc[pos_m, 'incident']], np.float32)
    sub_pos = df_sub.iloc[pos_m]
    m_pl = (sub_pos.source.values == 'poselift-test')
    m_stg = (sub_pos.source.values == 'retails-staged')
    m_rtm = (sub_pos.domain.values == 'RTMPose')
    buckets = [(m_pl, pl_share), (m_stg, stg_share), (m_rtm, rtm_share)]
    active_share = sum(sh for bm, sh in buckets if bm.any())
    if active_share > 0:
        for bm, sh in buckets:
            if bm.any():
                w_pos[bm] *= (sh / active_share) / max(1e-8, w_pos[bm].sum())
    w_pos = w_pos / max(1e-8, w_pos.mean())
    w[pos_m] = w_pos
    return w


def _coral_loss_4d(z_a, z_b):
    if z_a.shape[0] < 8 or z_b.shape[0] < 8:
        return z_a.sum() * 0.0
    mu_a, mu_b = z_a.mean(0), z_b.mean(0)
    ca, cb = z_a - mu_a, z_b - mu_b
    cov_a = (ca.T @ ca) / (z_a.shape[0] - 1)
    cov_b = (cb.T @ cb) / (z_b.shape[0] - 1)
    return ((mu_a - mu_b) ** 2).mean() + ((cov_a - cov_b) ** 2).sum() / (4.0 * z_a.shape[1])


def _predict_fast(net, mask_np, return_z=False, X_override_t=None):
    net.eval()
    Xt = X_override_t if X_override_t is not None else X2_T[torch.from_numpy(mask_np).to(DEVICE)]
    probs, zs = [], []
    with torch.no_grad():
        for i in range(0, len(Xt), 8192):
            z, logit = net.encode(Xt[i:i + 8192])
            probs.append(torch.sigmoid(logit).cpu().numpy())
            if return_z:
                zs.append(z.cpu().numpy())
    p = np.concatenate(probs) if probs else np.zeros(0, np.float32)
    return (p, np.concatenate(zs)) if return_z else p


IS_VAL_MASK = (DF.source.values == 'retails-val')
DF_VAL = DF.iloc[IS_VAL_MASK]


def train_and_cal_stgcn(tr_mask, cfg, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    is_tr = tr_mask & (~DF.source.isin(['retails-val', 'retails-eval']).values) & (DF.label.values >= 0)
    df_tr = DF.iloc[is_tr]
    w_inc = _balanced_incident_weights(df_tr, *cfg['shares']) if cfg['use_inc_w'] else np.ones(len(df_tr), np.float32)
    is_rtm = (df_tr.domain.values == 'RTMPose').astype(np.float32)

    idx_t = torch.from_numpy(np.flatnonzero(is_tr)).to(DEVICE)
    r_tr = RAW_T[idx_t]
    Rt = torch.cat([r_tr, mirror_raw_torch(r_tr)], dim=0)
    yt = torch.from_numpy(np.r_[df_tr.label.values, df_tr.label.values].astype(np.float32)).to(DEVICE)
    wt = torch.from_numpy(np.r_[w_inc, w_inc].astype(np.float32)).to(DEVICE)
    dt = torch.from_numpy(np.r_[is_rtm, is_rtm].astype(np.float32)).to(DEVICE)

    pos_rep = cfg.get('pos_repeat', 1)
    if pos_rep > 1:
        pm = torch.nonzero(yt > 0.5, as_tuple=True)[0]
        Rt = torch.cat([Rt] + [Rt[pm]] * (pos_rep - 1), dim=0)
        yt = torch.cat([yt] + [yt[pm]] * (pos_rep - 1), dim=0)
        wt = torch.cat([wt] + [wt[pm]] * (pos_rep - 1), dim=0)
        dt = torch.cat([dt] + [dt[pm]] * (pos_rep - 1), dim=0)

    rtm0_pool = torch.nonzero((yt < 0.5) & (dt > 0.5), as_tuple=True)[0]
    alp0_pool = torch.nonzero((yt < 0.5) & (dt < 0.5), as_tuple=True)[0]
    pos_w = min(cfg.get('pos_w_cap', 20.0), float((yt == 0).sum().item()) / max(1.0, float((yt == 1).sum().item())))

    net = NetSTGCN(emb_dim=cfg['emb_dim']).to(DEVICE)
    dom_head = nn.Sequential(nn.Linear(cfg['emb_dim'], 24), nn.GELU(), nn.Linear(24, 1)).to(DEVICE)
    params = list(net.parameters()) + (list(dom_head.parameters()) if cfg['use_dom'] else [])
    opt = torch.optim.AdamW(params, lr=cfg['lr'], weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg['epochs'])

    bs = cfg['bs']
    swa_state, swa_n = None, 0
    for ep in range(cfg['epochs']):
        net.train(); dom_head.train()
        lam_grl = cfg['lam_grl'] * min(1.0, (ep + 1) / max(1.0, 0.35 * cfg['epochs']))
        perm = torch.randperm(len(yt), device=DEVICE)
        for idx in perm.split(bs):
            rb, yb, wb, db = Rt[idx], yt[idx], wt[idx], dt[idx]
            xb = _augment_v2_fast(rb, db=db, alp_only_rtm_aug=True)
            z, logit = net.encode(xb)

            neg_w = torch.sigmoid(logit.detach()).pow(cfg['neg_focal']) if cfg['neg_focal'] > 0 else torch.ones_like(wb)
            sample_w = torch.where(yb > 0.5, pos_w * wb, neg_w)
            loss = (F_nn.binary_cross_entropy_with_logits(logit, yb, reduction='none') * sample_w).mean()

            if cfg['use_dom'] and len(rtm0_pool) >= 16 and len(alp0_pool) >= 16:
                r_idx = rtm0_pool[torch.randint(0, len(rtm0_pool), (128,), device=DEVICE)]
                a_idx = alp0_pool[torch.randint(0, len(alp0_pool), (128,), device=DEVICE)]
                zr, _ = net.encode(_augment_v2_fast(Rt[r_idx], db=dt[r_idx], alp_only_rtm_aug=True))
                za, _ = net.encode(_augment_v2_fast(Rt[a_idx], db=dt[a_idx], alp_only_rtm_aug=True))
                loss = loss + cfg['w_dom'] * _coral_loss_4d(zr, za)
                z_cat = torch.cat([zr, za], dim=0)
                d_tgt = torch.cat([torch.ones(128, device=DEVICE), torch.zeros(128, device=DEVICE)], dim=0)
                d_log = dom_head(_GradReverse.apply(z_cat, lam_grl)).squeeze(1)
                loss = loss + cfg['w_dann'] * F_nn.binary_cross_entropy_with_logits(d_log, d_tgt)

            if cfg['w_rev'] > 0:
                m_pos_idx = torch.nonzero(yb > 0.5, as_tuple=True)[0]
                if len(m_pos_idx) >= 2:
                    if len(m_pos_idx) > 96:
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
        if cfg.get('swa_start', 999) <= ep:
            if swa_state is None:
                swa_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                swa_n = 1
            else:
                for k, v in net.state_dict().items():
                    if k in swa_state and swa_state[k].is_floating_point():
                        swa_state[k].add_(v.detach())
                swa_n += 1

    if swa_state is not None and swa_n > 0:
        for k in swa_state:
            if swa_state[k].is_floating_point():
                swa_state[k] = swa_state[k] / float(swa_n)
        net.load_state_dict(swa_state)

    val_s = _predict_fast(net, IS_VAL_MASK)
    val_thrs = _calibrate_thresholds_exact_val(DF_VAL, val_s, val_hours=EV['val_hours'])
    return net, val_thrs


def eval_stgcn(name, cfg, seed=0):
    t0 = time.time()
    oof_s = np.zeros(len(DF), np.float32)
    thr20_vec = np.zeros(len(DF), np.float32)
    thr10_vec = np.zeros(len(DF), np.float32)
    nets = {}

    for k in range(N_FOLDS):
        tr_m = ((FOLDS_A != k) | DF.group.isin(['G2', 'G5']).values)
        net, thrs = train_and_cal_stgcn(tr_m, cfg, seed=seed)
        te_m = (FOLDS_A == k)
        oof_s[te_m] = _predict_fast(net, te_m)
        thr20_vec[te_m], thr10_vec[te_m] = thrs[20], thrs[10]
        nets[k] = net

    m_pl = (DF.source.values == 'poselift-test')
    m_stg = (DF.source.values == 'retails-staged')
    m_ev = (DF.source.values == 'retails-eval')
    m_af = DF.group.isin(['G3', 'G4']).values

    auc_pl, ap_pl = weighted_aucs(DF.iloc[m_pl], oof_s[m_pl])
    auc_stg, _ = weighted_aucs(DF.iloc[m_stg], oof_s[m_stg])
    auc_af_cv, _ = weighted_aucs(DF.iloc[m_af], oof_s[m_af])
    fa20 = eval_event_metrics(DF.iloc[m_ev], oof_s[m_ev], thr20_vec[m_ev], [], 0, normal_only=True) / EV['eval_hours']
    fa10 = eval_event_metrics(DF.iloc[m_ev], oof_s[m_ev], thr10_vec[m_ev], [], 0, normal_only=True) / EV['eval_hours']
    pl20 = eval_event_metrics(DF.iloc[m_pl], oof_s[m_pl], thr20_vec[m_pl], EV['pl_events'], PAD_S)
    pl10 = eval_event_metrics(DF.iloc[m_pl], oof_s[m_pl], thr10_vec[m_pl], EV['pl_events'], PAD_S)
    stg20 = eval_event_metrics(DF.iloc[m_stg], oof_s[m_stg], thr20_vec[m_stg], EV['stg_events'], STG_PAD_S)

    af_evs = [ev for ev in EV['manifest_events'] if ev[4] in ('G3', 'G4')]
    ev_map = defaultdict(list)
    for vid, a, b, _, _ in af_evs:
        ev_map[vid].append((a, b))
    dur_map = {v: EV['manifest_min'][v] for v in DF.loc[m_af, 'video'].unique()}
    af_fa_cv, _ = eval_clip_false_rates(DF.iloc[m_af], oof_s[m_af], thr20_vec[m_af], ev_map, dur_map)

    net_b1, thr_b1 = train_and_cal_stgcn(DF.group.isin(['G1', 'G2', 'G5']).values, cfg, seed=seed)
    s_b1 = _predict_fast(net_b1, m_af)
    b1_auc, _ = weighted_aucs(DF.iloc[m_af], s_b1)
    b1_catch = eval_event_metrics(DF.iloc[m_af], s_b1, thr_b1[20], af_evs, PAD_S)
    b1_fa, _ = eval_clip_false_rates(DF.iloc[m_af], s_b1, thr_b1[20], ev_map, dur_map)

    net_b2, thr_b2 = train_and_cal_stgcn(DF.group.isin(['G1', 'G3', 'G4', 'G4_KE', 'G5']).values, cfg, seed=seed)
    m_g2 = (DF.group.values == 'G2')
    s_b2 = _predict_fast(net_b2, m_g2)
    b2_auc, _ = weighted_aucs(DF.iloc[m_g2], s_b2)
    b2_catch = eval_event_metrics(DF.iloc[m_g2], s_b2, thr_b2[20], [ev for ev in EV['manifest_events'] if ev[4] == 'G2'], PAD_S)

    m_tr_b3 = (DF.group.isin(['G2', 'G3', 'G4', 'G4_KE', 'G5']).values | DF.source.isin(['poselift-train', 'retails-pool']).values)
    net_b3, thr_b3 = train_and_cal_stgcn(m_tr_b3, cfg, seed=seed)
    s_b3 = _predict_fast(net_b3, m_pl)
    b3_auc, _ = weighted_aucs(DF.iloc[m_pl], s_b3)
    b3_cat = eval_event_metrics(DF.iloc[m_pl], s_b3, thr_b3[20], EV['pl_events'], PAD_S)

    m_pos_ta = (DF.label.values == 1) & (FOLDS_A >= 0)
    s_pos_ta = oof_s[m_pos_ta]
    X_rev_t = _reverse_from_raw_fast(RAW_T[torch.nonzero(torch.from_numpy(m_pos_ta), as_tuple=True)[0].to(DEVICE)])
    s_rev_ta = np.zeros_like(s_pos_ta)
    f_ta = FOLDS_A[m_pos_ta]
    for k in range(N_FOLDS):
        mk = (f_ta == k)
        if mk.any():
            s_rev_ta[mk] = _predict_fast(nets[k], None, X_override_t=X_rev_t[torch.from_numpy(mk).to(DEVICE)])
    s1_auc = float(roc_auc_score(np.r_[np.ones(len(s_pos_ta)), np.zeros(len(s_rev_ta))], np.r_[s_pos_ta, s_rev_ta]))
    s1_delta = float(s_pos_ta.mean() - s_rev_ta.mean())

    n_params = sum(p.numel() for p in nets[0].parameters())
    del nets, net_b1, net_b2, net_b3; gc.collect()
    return dict(
        cfg=name, params=int(n_params), wall_s=round(time.time() - t0, 1),
        auc_pl=round(auc_pl, 3), ap_pl=round(ap_pl, 3),
        pl20=round(pl20, 3), pl10=round(pl10, 3), fa20=round(fa20, 1), fa10=round(fa10, 1),
        auc_stg=round(auc_stg, 3), stg20=round(stg20, 3),
        af_cv=round(auc_af_cv, 3), af_fa=round(af_fa_cv, 2),
        b1_auc=round(b1_auc, 3), b1_cat=round(b1_catch, 3), b1_fa=round(b1_fa, 2),
        b2_auc=round(b2_auc, 3), b2_cat=round(b2_catch, 3),
        b3_auc=round(b3_auc, 3), b3_cat=round(b3_cat, 3),
        s1_auc=round(s1_auc, 3), s1_d=round(s1_delta, 3),
    )


VANILLA_STGCN_CFG = dict(
    emb_dim=24, bs=512, pos_repeat=1, shares=(0.45, 0.25, 0.30),
    use_inc_w=False, pos_w_cap=20.0, neg_focal=0.0,
    lr=1e-3, epochs=16, swa_start=999,
    use_dom=False, w_dom=0.0, w_dann=0.0, lam_grl=0.0,
    w_rev=0.0, rev_margin=0.0,
)

S18_STGCN_CFG = dict(
    emb_dim=24, bs=512, pos_repeat=2, shares=(0.45, 0.25, 0.30),
    use_inc_w=True, pos_w_cap=20.0, neg_focal=0.5,
    lr=9e-4, epochs=16, swa_start=10,
    use_dom=True, w_dom=1.2, w_dann=1.6, lam_grl=1.6,
    w_rev=0.18, rev_margin=0.90,
)

out_path = '/content/drive/MyDrive/Olopa/stgcn_baseline_results.json'
results = []
if os.path.exists(out_path):
    try:
        results = json.load(open(out_path))
    except Exception:
        results = []

done_cfgs = {r.get('cfg') for r in results if isinstance(r, dict)}

for cfg_name, cfg_obj in [('STGCN_Vanilla_seed0', VANILLA_STGCN_CFG), ('STGCN_S18Recipe_seed0', S18_STGCN_CFG)]:
    if cfg_name in done_cfgs:
        print(f'Skipping {cfg_name} (already done)', flush=True)
        continue
    print(f'=== Running {cfg_name} ===', flush=True)
    res = eval_stgcn(cfg_name, cfg_obj, seed=0)
    results.append(res)
    print(json.dumps(res, indent=2), flush=True)
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)

print('=== ST-GCN BASELINE COMPLETE ===', flush=True)
