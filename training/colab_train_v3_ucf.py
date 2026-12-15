# === OLOPA V3 TRAINING & EVALUATION (v2 Dataset + Verified UCF-Crime Shoplifting Train) ===
# Runs in Colab after the cells of 08_olopa_v2_pipeline.py (opened as a notebook) are loaded in memory
# (expects DF, RAW, X2, EV, DEVICE, F2, FOLDS_A, count_alerts, eval_event_metrics,
#  weighted_aucs, eval_clip_false_rates, PAD_S, STG_PAD_S, unpack_raw_torch, mirror_raw_torch).
#
# Required files in /content/drive/MyDrive/Olopa (or /content):
#   - ucf_train_manifest.json   (29 verified Anomaly_Train.txt clips + thief_rois)
#
# Outputs saved incrementally to /content/drive/MyDrive/Olopa/:
#   - ucf_train_poses_10fps.pkl          (10fps RTMPose tracks extracted on T4 GPU)
#   - ucf_thief_check/ucf_thief_check_sheet_*.jpg + ucf_thief_ids_used.json
#   - ucf_train_windows_v2.npz + ucf_train_windows_meta.parquet
#   - v3_ucf_results.json                (Seed 0, 1, 2 + Mean/Std + Track C UCF-Crime Test!)
#   - olopa_v3_bundle/olopa_theft_v3.onnx + olopa_theft_v3.json + olopa_features_v2.py

import os, sys, gc, json, time, shutil, pickle, hashlib, subprocess, urllib.request, ssl
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F_nn
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression

for mod, pkg in [('remotezip', 'remotezip'), ('rtmlib', 'rtmlib'), ('cv2', 'opencv-python-headless'), ('onnxruntime', 'onnxruntime-gpu')]:
    try:
        __import__(mod)
    except ImportError:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', pkg])

import cv2
import requests, urllib3
import onnxruntime as ort
from remotezip import RemoteZip
from rtmlib import Body

urllib3.disable_warnings()

DRIVE_DIR = Path('/content/drive/MyDrive/Olopa')
BUNDLE_V3 = DRIVE_DIR / 'olopa_v3_bundle'
BUNDLE_V3.mkdir(parents=True, exist_ok=True)
TC_DIR = DRIVE_DIR / 'ucf_thief_check'
TC_DIR.mkdir(parents=True, exist_ok=True)

def _find_file(name):
    for p in [DRIVE_DIR / name, DRIVE_DIR / 'data_sourcing' / name, Path('/content') / name]:
        if p.exists():
            return p
    raise FileNotFoundError(f'{name} not found in {DRIVE_DIR} or /content')

MANIFEST_PATH = _find_file('ucf_train_manifest.json')
UCF_MAN = json.loads(MANIFEST_PATH.read_text(encoding='utf-8'))
UCF_ALL_CLIPS = UCF_MAN['clips']
UCF_CLIPS = [c for c in UCF_ALL_CLIPS if not c.get('exclude_from_dataset') and c.get('review_status') != 'drop']
print(f'Loaded UCF-Crime Train manifest: {len(UCF_CLIPS)}/{len(UCF_ALL_CLIPS)} active clips (overlap with Test: {UCF_MAN["summary"]["overlap_with_ucf_test"]})', flush=True)
assert not UCF_MAN['summary']['overlap_with_ucf_test'], 'Test overlap detected!'

# ==============================================================================
# PART 1: Download & Extract 10fps RTMPose (T4 GPU, DET_EVERY=5) for UCF Train
# ==============================================================================
POSE_CACHE = DRIVE_DIR / 'ucf_train_poses_10fps.pkl'
MP4_DIR = Path('/content/ucf_train_mp4')
MP4_DIR.mkdir(parents=True, exist_ok=True)

PROC_FPS = 10.0
DET_EVERY = 5
STRIDE_S = 0.25

def _kp_box(kp, shape, conf_min=0.3, grow=0.25):
    pts = kp[kp[:, 2] >= conf_min, :2]
    if len(pts) < 3:
        pts = kp[:, :2]
    (x1, y1), (x2, y2) = pts.min(0), pts.max(0)
    dx, dy = (x2 - x1) * grow + 10, (y2 - y1) * grow + 10
    return [max(0, x1 - dx), max(0, y1 - dy), min(shape[1] - 1, x2 + dx), min(shape[0] - 1, y2 + dy)]

def _iou_box(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)

def _active_extract_windows(clip_entry):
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

def _extract_rtmpose_video(mp4_path, body, keep_spans=None):
    cap = cv2.VideoCapture(str(mp4_path))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W_img = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 320)
    H_img = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 240)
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
                prev = []; tracks = {}
            was_in = False
            n_proc += 1
            continue
        was_in = True

        if n_proc % DET_EVERY == 0 or not prev:
            boxes = np.asarray(body.det_model(img)).reshape(-1, 4)
        else:
            boxes = np.array([_kp_box(p['kpts'], img.shape, F2.CONF_MIN) for p in prev]).reshape(-1, 4)
        people, frames[n_proc] = [], []
        if len(boxes):
            kps, confs = body.pose_model(img, bboxes=boxes)
            live = {pid: tb for pid, tb in tracks.items() if now - tb[1] <= 1.0}
            pairs = sorted(((_iou_box(b, live[pid][0]), k, pid) for k, b in enumerate(boxes) for pid in live), reverse=True)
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
                frames[n_proc].append({'pid': int(assigned[k]), 'bbox': np.array([b[0], b[1], b[2]-b[0], b[3]-b[1]], np.float32), 'kpts': kp})
        prev, n_proc = people, n_proc + 1
    cap.release()
    return {'name': mp4_path.stem, 'fps': src_fps / step, 'width': W_img, 'height': H_img, 'frames': frames, 'source': 'ucf_crime_train'}

ucf_poses = pickle.load(open(POSE_CACHE, 'rb')) if POSE_CACHE.exists() else {}
need_clips = [c for c in UCF_CLIPS if c['clip_id'] not in ucf_poses]
if need_clips:
    print(f'Need RTMPose for {len(need_clips)}/{len(UCF_CLIPS)} UCF-Crime Train clips...', flush=True)
    need_dl = [c for c in need_clips if not (MP4_DIR / Path(c['local_mp4_path']).name).exists()]
    if need_dl:
        print(f'Downloading {len(need_dl)} UCF-Crime Train mp4s via RemoteZip...', flush=True)
        sess = requests.Session(); sess.headers.update({'User-Agent': 'Mozilla/5.0'})
        with RemoteZip('https://www.crcv.ucf.edu/data1/chenchen/UCF_Crimes.zip', session=sess, verify=False) as rz:
            name_map = {os.path.basename(m.filename): m for m in rz.infolist() if not m.is_dir()}
            for i, c in enumerate(need_dl, 1):
                fn = Path(c['local_mp4_path']).name
                tmp = (MP4_DIR / fn).with_suffix('.part')
                with rz.open(name_map[fn].filename) as src, open(tmp, 'wb') as dst:
                    while True:
                        ch = src.read(1024 * 1024)
                        if not ch: break
                        dst.write(ch)
                os.replace(tmp, MP4_DIR / fn)
                if i % 5 == 0 or i == len(need_dl):
                    print(f'  Downloaded {i}/{len(need_dl)} ({fn})', flush=True)

    rtm_dev = 'cuda' if (torch.cuda.is_available() and 'CUDAExecutionProvider' in ort.get_available_providers()) else 'cpu'
    print(f'Extracting RTMPose on {len(need_clips)} clips (device={rtm_dev})...', flush=True)
    body = Body(mode='balanced', backend='onnxruntime', device=rtm_dev)
    t0_ex = time.time()
    for i, c in enumerate(need_clips, 1):
        cid = c['clip_id']
        fn = Path(c['local_mp4_path']).name
        ucf_poses[cid] = _extract_rtmpose_video(MP4_DIR / fn, body, keep_spans=_active_extract_windows(c))
        if i % 5 == 0 or i == len(need_clips):
            pickle.dump(ucf_poses, open(POSE_CACHE, 'wb'))
            print(f'  RTMPose {i}/{len(need_clips)} ({time.time() - t0_ex:.1f}s)', flush=True)
    del body; gc.collect()
else:
    print(f'Loaded cached RTMPose for all {len(ucf_poses)} UCF-Crime Train clips.', flush=True)

# ==============================================================================
# PART 2: ROI-Constrained + Reach-Tuck Subspan Thief-PID Selection & Sheets
# ==============================================================================
def _body_coords_quick(kp):
    seen = kp[:, 2] >= 0.3
    if not seen[[5, 6]].all(): return None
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

def _select_ucf_thief_pids():
    manual_p = DRIVE_DIR / 'ucf_thief_ids.json'
    manual_ids = json.loads(manual_p.read_text(encoding='utf-8')) if manual_p.exists() else {}
    used_pids = {}
    tiles = []
    for c in UCF_CLIPS:
        cid = c['clip_id']
        v = ucf_poses[cid]
        if cid in manual_ids:
            used_pids[cid] = [set(int(x) for x in manual_ids[cid])] * len(c['theft_subspans'])
            continue
        W_img = float(v.get('width', c.get('width', 320)))
        H_img = float(v.get('height', c.get('height', 240)))
        fps = v['fps']
        subs = c['theft_subspans']
        rois = c.get('thief_rois') or [[0.0, 0.0, 1.0, 1.0]] * len(subs)
        style = c.get('theft_style', 'concealment')
        per_sub_pids = []
        mp4 = MP4_DIR / Path(c['local_mp4_path']).name
        cap = cv2.VideoCapture(str(mp4)) if mp4.exists() else None
        for s_idx, ((sa, sb), roi) in enumerate(zip(subs, rois)):
            x1n, y1n, x2n, y2n = roi
            obs_by_pid = defaultdict(list)
            ctrs_by_pid = defaultdict(list)
            for t_idx, people in v['frames'].items():
                sec = t_idx / fps
                if sa - 1.0 <= sec <= sb + 1.0:
                    for p in people:
                        bc = _body_coords_quick(p['kpts'])
                        obs_by_pid[p['pid']].append((sec, bc))
                        bx, by, bw, bh = p['bbox']
                        ctrs_by_pid[p['pid']].append(((bx + 0.5 * bw) / W_img, (by + 0.5 * bh) / H_img))
            scores, in_roi_pids = {}, set()
            for pid, obs in obs_by_pid.items():
                in_sub = sum(1 for s, _ in obs if sa <= s <= sb)
                if in_sub == 0:
                    continue
                dists = [max(sv for sv, _ in bc) for _, bc in obs if bc]
                reach_var = (max(dists) - min(dists)) if len(dists) >= 3 else 0.0
                has_away = any(d >= 0.55 for d in dists)
                has_tuck = any(d <= 0.45 for d in dists)
                sc = float(in_sub) + 15.0 * reach_var + (20.0 if (has_away and has_tuck) else 0.0)
                mx, my = np.mean([c[0] for c in ctrs_by_pid[pid]]), np.mean([c[1] for c in ctrs_by_pid[pid]])
                if (x1n - 0.05) <= mx <= (x2n + 0.05) and (y1n - 0.05) <= my <= (y2n + 0.05):
                    in_roi_pids.add(pid)
                scores[pid] = sc
            cands = sorted(in_roi_pids if in_roi_pids else scores.keys(), key=lambda p: scores[p], reverse=True)
            if style == 'crowd_grab' and len(cands) > 1:
                chosen = set(int(p) for p in cands[:4])
            elif cands:
                chosen = {int(cands[0])}
            else:
                chosen = set()
            per_sub_pids.append(chosen)

            if cap is not None:
                mid_s = 0.5 * (sa + sb)
                cap.set(cv2.CAP_PROP_POS_MSEC, mid_s * 1000.0)
                ok, img = cap.read()
                if ok and v['frames']:
                    t_near = min(v['frames'], key=lambda f: abs(f / fps - mid_s))
                    for p in v['frames'][t_near]:
                        x, y, w, h = p['bbox'].astype(int)
                        is_sel = int(p['pid']) in chosen
                        col = (0, 0, 255) if is_sel else (180, 180, 180)
                        cv2.rectangle(img, (x, y), (x + w, y + h), col, 2 if is_sel else 1)
                        cv2.putText(img, f"{p['pid']}{'*' if is_sel else ''}", (x, max(14, y - 4)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, col, 2)
                    cv2.rectangle(img, (int(x1n * W_img), int(y1n * H_img)), (int(x2n * W_img), int(y2n * H_img)), (0, 255, 0), 1)
                    cv2.putText(img, f"{cid}#{s_idx+1} @{mid_s:.0f}s sel={sorted(chosen)}", (6, 18),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
                    tiles.append(cv2.resize(img, (480, 360)))
        if cap is not None:
            cap.release()
        used_pids[cid] = per_sub_pids

    if tiles:
        for pg in range(0, len(tiles), 12):
            b = tiles[pg:pg + 12]
            while len(b) < 12:
                b.append(np.zeros((360, 480, 3), np.uint8))
            grid = np.vstack([np.hstack(b[r:r + 4]) for r in range(0, 12, 4)])
            cv2.imwrite(str(TC_DIR / f'ucf_thief_check_sheet_{pg // 12:02d}.jpg'), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
    serializable = {cid: [sorted(list(s)) for s in lst] for cid, lst in used_pids.items()}
    (DRIVE_DIR / 'ucf_thief_ids_used.json').write_text(json.dumps(serializable, indent=2), encoding='utf-8')
    print(f'Verified ROI-constrained thief IDs for {len(used_pids)} UCF Train clips ({len(tiles)} check tiles saved).', flush=True)
    return used_pids

# ==============================================================================
# PART 3: Build Clean UCF-Crime Train 2.0s Windows (X2_ucf, RAW_ucf, DF_ucf)
# ==============================================================================
UCF_WIN_NPZ = DRIVE_DIR / 'ucf_train_windows_v2.npz'
UCF_META_PQ = DRIVE_DIR / 'ucf_train_windows_meta.parquet'
UCF_THIEF_HASH = hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest()[:16]

def build_or_load_ucf_windows():
    if UCF_WIN_NPZ.exists() and UCF_META_PQ.exists():
        data = np.load(UCF_WIN_NPZ, allow_pickle=False)
        if str(data['hash']) == UCF_THIEF_HASH:
            df_u = pd.read_parquet(UCF_META_PQ)
            print(f'Loaded cached UCF Train windows: {len(df_u)} (pos={(df_u.label==1).sum()}, neg={(df_u.label==0).sum()})', flush=True)
            return data['X2'].astype(np.float32), data['RAW'].astype(np.float32), df_u

    used_pids = _select_ucf_thief_pids()
    X2_l, RAW_l, meta_l = [], [], []
    for c in UCF_CLIPS:
        cid = c['clip_id']
        v = ucf_poses[cid]
        cuts = c.get('all_scene_cuts') or []
        subs = c.get('theft_subspans') or []
        igns = c.get('ignore_spans') or []
        hn_spans = c.get('hard_normal_spans') or []
        sub_pids_list = used_pids[cid]

        tr_map = defaultdict(list)
        for t in sorted(v['frames']):
            sec = t / v['fps']
            for p in v['frames'][t]:
                tr_map[p['pid']].append((sec, p['kpts']))

        t_max = float(c.get('duration_sec') or 1e6)
        cut_pts = sorted({0.0, t_max} | {float(ct) for ct in cuts if 0.0 < ct < t_max})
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
            for sa, sb in clean_segs:
                seg_tr = [(sec, kp) for sec, kp in tr if sa - 1e-4 <= sec <= sb + 1e-4]
                if not seg_tr or seg_tr[-1][0] - seg_tr[0][0] < 1.0:
                    continue
                if sb - sa < F2.WINDOW_S:
                    continue
                t_lo = max(sa + F2.WINDOW_S, seg_tr[0][0] + F2.WINDOW_S)
                t_hi = min(sb, seg_tr[-1][0])
                for t_end in np.arange(t_lo, t_hi + 1e-6, STRIDE_S):
                    w_start, w_end = t_end - F2.WINDOW_S, t_end
                    mid = t_end - F2.WINDOW_S / 2.0
                    hit_subs = [si for si, (a, b) in enumerate(subs) if a <= mid <= b]
                    if hit_subs:
                        allowed = set()
                        for si in hit_subs:
                            allowed |= sub_pids_list[si]
                        y = 1 if int(pid) in allowed else -1
                    else:
                        near_bad = any(a - 2.0 <= mid <= b + 2.0 for a, b in subs) or any(a - 2.0 <= mid <= b + 2.0 for a, b in igns)
                        if near_bad:
                            y = -1
                        elif any(ha <= w_start + 1e-4 and w_end - 1e-4 <= hb for ha, hb in hn_spans):
                            y = 0
                        else:
                            y = -1
                    if y == -1:
                        continue
                    res = F2.window_features_with_raw(seg_tr, float(t_end))
                    if res is None:
                        continue
                    x2, raw = res
                    X2_l.append(x2.astype(np.float16))
                    RAW_l.append(raw.astype(np.float16))
                    meta_l.append(dict(
                        video=cid, source='ucf-crime-train', domain='RTMPose', group='G_UCF_TR',
                        source_group=c['source_group'], incident=c['incident_id'], cam=0, day=cid,
                        pid=spid, t_end=round(float(t_end), 3), label=int(y), is_eval_normal=0, v1_valid=0,
                        sample_q=(0.35 if c.get('review_status') == 'weak_label' else 1.0)
                    ))

    X2_ucf = np.stack(X2_l, axis=0).astype(np.float32)
    RAW_ucf = np.stack(RAW_l, axis=0).astype(np.float32)
    df_ucf = pd.DataFrame(meta_l)
    np.savez_compressed(UCF_WIN_NPZ, X2=X2_ucf.astype(np.float16), RAW=RAW_ucf.astype(np.float16), hash=np.array(UCF_THIEF_HASH))
    df_ucf.to_parquet(UCF_META_PQ, index=False)
    print(f'Built UCF-Crime Train windows: {len(df_ucf)} (pos={(df_ucf.label==1).sum()}, neg={(df_ucf.label==0).sum()})', flush=True)
    return X2_ucf, RAW_ucf, df_ucf

X2_ucf, RAW_ucf, DF_ucf = build_or_load_ucf_windows()

# Merge with existing v2 DF, RAW, X2 (keep original DF_base untouched index-for-index at 0..N_BASE-1)
N_BASE = len(DF)
DF_BASE = DF.copy()
DF_ALL = pd.concat([DF_BASE, DF_ucf], ignore_index=True)
RAW_ALL = np.concatenate([RAW, RAW_ucf], axis=0)
X2_ALL = np.concatenate([X2, X2_ucf], axis=0)
RAW_ALL_T = torch.from_numpy(RAW_ALL).to(DEVICE)
X2_ALL_T = torch.from_numpy(X2_ALL).to(DEVICE)
print(f'Merged dataset: v2={N_BASE} + ucf_train={len(DF_ucf)} -> total={len(DF_ALL)}', flush=True)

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
    FOLDS_BASE = assign_track_a_folds(DF_BASE)
else:
    FOLDS_BASE = FOLDS_A[:N_BASE]

# Assign -1 to UCF Train rows so they participate in all 5 Track A training folds & B1/B2/B3 without changing eval folds
FOLDS_ALL = np.concatenate([FOLDS_BASE, np.full(len(DF_ucf), -1, int)], axis=0)

# ==============================================================================
# PART 4: Olopa v3 Training (Exact S18_EMA Recipe + 4-way Balanced Domain Shares)
# ==============================================================================
def _calibrate_val(val_df, val_scores, val_hours, budgets=(50, 20, 10)):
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
    while m.ndim < arr.ndim: m = m.unsqueeze(-1)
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
    while mv1.ndim < arr.ndim: mv1 = mv1.unsqueeze(-1)
    v1 = torch.where(mv1, arr[:, 1:2] - arr[:, 0:1], z0)
    m2 = m[:, 2:] & m[:, :-2]
    m1 = m[:, 2:] & m[:, 1:-1] & (~m2)
    while m2.ndim < arr.ndim: m2 = m2.unsqueeze(-1); m1 = m1.unsqueeze(-1)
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
    return torch.cat([pts_s.reshape(B, S, F2.N_KP * 2), vis, anc_s, v_j, v_an, wb, has_hips.unsqueeze(-1), step_valid.unsqueeze(-1)], dim=-1)

def _augment_v2_fast(raw_b, db=None, alp_only_rtm_aug=True):
    B, S = raw_b.shape[:2]; dev = raw_b.device
    pts, vis, anc, step_valid, has_hips = unpack_raw_torch(raw_b)
    a = (torch.rand(B, 1, 1, device=dev) - 0.5) * 0.5
    ca, sa = torch.cos(a), torch.sin(a)
    sc = 1.0 + (torch.rand(B, 1, 1, 1, device=dev) - 0.5) * 0.24
    px, py = pts[..., 0], pts[..., 1]
    pts = torch.stack([ca * px - sa * py, sa * px + ca * py], -1) * sc
    ax, ay = anc[..., 0], anc[..., 1]; a2, sc2 = a.squeeze(-1), sc.squeeze(-1)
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
    vis = torch.cat([vis[:, :, :7], torch.where(occ.unsqueeze(-1), torch.zeros_like(vis[:, :, 7:9]), vis[:, :, 7:9]), vis[:, :, 9:]], dim=2)
    has_hips = torch.where(occ, torch.zeros_like(has_hips), has_hips) * step_valid
    return _recompute_derived_fast(pts * vis.unsqueeze(-1), vis, anc * step_valid.unsqueeze(-1), step_valid, has_hips)

def _reverse_from_raw_fast(raw_b):
    pts, vis, anc, step_valid, has_hips = unpack_raw_torch(torch.flip(raw_b, dims=[1]))
    return _recompute_derived_fast(pts, vis, anc, step_valid, has_hips)

class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam): ctx.lam = lam; return x.view_as(x)
    @staticmethod
    def backward(ctx, grad_out): return -ctx.lam * grad_out, None

class NetV2DualS10(nn.Module):
    def __init__(self, in_feat=F2.N_FEAT, d=64, emb_dim=24, leg_w=0.25, vel_scale=1.5):
        super().__init__()
        sc = torch.ones(1, 1, in_feat)
        sc[:, :, [14, 16]] = 0.0
        sc[:, :, [18, 19, 20, 21, 22, 23, 24, 25, 35, 36, 37, 38]] = leg_w
        if vel_scale != 1.0:
            sc[:, :, 41:51] = vel_scale; sc[:, :, 53] = vel_scale; sc[:, :, 57] = vel_scale
        self.register_buffer('in_scale', sc)
        self.proj = nn.Sequential(nn.Conv1d(in_feat, d, 3, padding=1), nn.GELU(), nn.Dropout(0.15))
        self.t1 = nn.Sequential(nn.Conv1d(d, d, 3, padding=1), nn.GELU(), nn.Dropout(0.10))
        self.t2 = nn.Sequential(nn.Conv1d(d, d, 3, padding=2, dilation=2), nn.GELU())
        self.gru = nn.GRU(d, d, num_layers=1, batch_first=True)
        self.emb_head = nn.Sequential(nn.Linear(12 * d, emb_dim), nn.GELU())
        self.drop = nn.Dropout(0.25)
        self.clf = nn.Linear(emb_dim, 1)

    def _pool(self, f):
        return torch.cat([
            f[:, :, 0:4].mean(2), f[:, :, 4:8].mean(2), f[:, :, 8:12].mean(2), f[:, :, 12:16].mean(2),
            f.amax(dim=2), f[:, :, 12:16].mean(2) - f[:, :, 0:4].mean(2)
        ], dim=1)

    def encode(self, x):
        h0 = self.proj((x * self.in_scale).transpose(1, 2))
        ht = h0 + self.t1(h0); ht = ht + self.t2(ht)
        hg, _ = self.gru(h0.transpose(1, 2))
        hg = (h0.transpose(1, 2) + hg).transpose(1, 2)
        z = self.emb_head(torch.cat([self._pool(ht), self._pool(hg)], dim=1))
        return z, self.clf(self.drop(z)).squeeze(1)

    def forward(self, x):
        return torch.sigmoid(self.encode(x)[1])

def balanced_incident_weights_v3(df_sub, pl_sh=0.38, stg_sh=0.20, rtm_sh=0.24, ucf_sh=0.18):
    y = df_sub.label.values
    w = np.ones(len(df_sub), np.float32)
    pos_m = (y == 1)
    if not pos_m.any(): return w
    counts = df_sub.loc[pos_m].groupby('incident').size().to_dict()
    sq = df_sub.loc[pos_m, 'sample_q'].fillna(1.0).values.astype(np.float32) if 'sample_q' in df_sub.columns else np.ones(int(pos_m.sum()), np.float32)
    w_pos = np.array([1.0 / max(1, counts[inc]) for inc in df_sub.loc[pos_m, 'incident']], np.float32) * sq
    sp = df_sub.iloc[pos_m]
    m_pl = (sp.source.values == 'poselift-test')
    m_stg = (sp.source.values == 'retails-staged')
    m_ucf = (sp.source.values == 'ucf-crime-train')
    m_rtm = (sp.domain.values == 'RTMPose') & (~m_ucf)
    buckets = [(m_pl, pl_sh), (m_stg, stg_sh), (m_rtm, rtm_sh), (m_ucf, ucf_sh)]
    active_sh = sum(sh for bm, sh in buckets if bm.any())
    if active_sh > 0:
        for bm, sh in buckets:
            if bm.any():
                w_pos[bm] *= (sh / active_sh) / max(1e-8, w_pos[bm].sum())
    w_pos = w_pos / max(1e-8, w_pos.mean())
    w[pos_m] = w_pos
    return w

def _coral_loss_4d(z_a, z_b):
    if z_a.shape[0] < 8 or z_b.shape[0] < 8: return z_a.sum() * 0.0
    mu_a, mu_b = z_a.mean(0), z_b.mean(0)
    ca, cb = z_a - mu_a, z_b - mu_b
    cov_a = (ca.T @ ca) / (z_a.shape[0] - 1)
    cov_b = (cb.T @ cb) / (z_b.shape[0] - 1)
    return ((mu_a - mu_b) ** 2).mean() + ((cov_a - cov_b) ** 2).sum() / (4.0 * z_a.shape[1])

def _predict_fast(net, mask_np, return_z=False, X_override_t=None):
    net.eval()
    Xt = X_override_t if X_override_t is not None else X2_ALL_T[torch.from_numpy(mask_np).to(DEVICE)]
    probs, zs = [], []
    with torch.no_grad():
        for i in range(0, len(Xt), 8192):
            z, logit = net.encode(Xt[i:i + 8192])
            probs.append(torch.sigmoid(logit).cpu().numpy())
            if return_z: zs.append(z.cpu().numpy())
    p = np.concatenate(probs) if probs else np.zeros(0, np.float32)
    return (p, np.concatenate(zs)) if return_z else p

IS_VAL_MASK = (DF_ALL.source.values == 'retails-val')
DF_VAL = DF_ALL.iloc[IS_VAL_MASK]

def train_and_cal_v3(tr_mask, cfg, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    is_tr = tr_mask & (~DF_ALL.source.isin(['retails-val', 'retails-eval']).values) & (DF_ALL.label.values >= 0)
    df_tr = DF_ALL.iloc[is_tr]
    w_inc = balanced_incident_weights_v3(df_tr, *cfg['shares'])
    is_rtm = (df_tr.domain.values == 'RTMPose').astype(np.float32)

    idx_t = torch.from_numpy(np.flatnonzero(is_tr)).to(DEVICE)
    r_tr = RAW_ALL_T[idx_t]
    Rt = torch.cat([r_tr, mirror_raw_torch(r_tr)], dim=0)
    yt = torch.from_numpy(np.r_[df_tr.label.values, df_tr.label.values].astype(np.float32)).to(DEVICE)
    wt = torch.from_numpy(np.r_[w_inc, w_inc].astype(np.float32)).to(DEVICE)
    dt = torch.from_numpy(np.r_[is_rtm, is_rtm].astype(np.float32)).to(DEVICE)

    if cfg['pos_repeat'] > 1:
        pm = torch.nonzero(yt > 0.5, as_tuple=True)[0]
        Rt = torch.cat([Rt] + [Rt[pm]] * (cfg['pos_repeat'] - 1), dim=0)
        yt = torch.cat([yt] + [yt[pm]] * (cfg['pos_repeat'] - 1), dim=0)
        wt = torch.cat([wt] + [wt[pm]] * (cfg['pos_repeat'] - 1), dim=0)
        dt = torch.cat([dt] + [dt[pm]] * (cfg['pos_repeat'] - 1), dim=0)

    rtm0_pool = torch.nonzero((yt < 0.5) & (dt > 0.5), as_tuple=True)[0]
    alp0_pool = torch.nonzero((yt < 0.5) & (dt < 0.5), as_tuple=True)[0]
    pos_w = min(cfg['pos_w_cap'], float((yt == 0).sum().item()) / max(1.0, float((yt == 1).sum().item())))

    net = NetV2DualS10(d=64, emb_dim=24, leg_w=0.25, vel_scale=1.5).to(DEVICE)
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

    val_s = _predict_fast(net, IS_VAL_MASK)
    val_thrs = _calibrate_val(DF_VAL, val_s, val_hours=EV['val_hours'])
    return net, val_thrs

# ==============================================================================
# PART 5: Export Helper + Track C (UCF-Crime Test Zero-Shot) Evaluation Helper
# ==============================================================================
def _fetch_ucf_test_ann():
    urls = [
        'https://huggingface.co/datasets/jinmang2/ucf_crime/raw/main/UCF_Crimes-Train-Test-Split/Temporal_Anomaly_Annotation_for_Testing_Videos.txt',
        'https://huggingface.co/datasets/skywalker290/Anomoly-Dataset/raw/main/Temporal_Anomaly_Annotation_for_Testing_Videos.txt',
        'https://raw.githubusercontent.com/WaqasSultani/AnomalyDetectionCVPR2018/master/Temporal_Anomaly_Annotation_for_Testing_Videos.txt',
    ]
    local_cands = [
        DRIVE_DIR / 'Temporal_Anomaly_Annotation_for_Testing_Videos.txt',
        Path('/content/ucf_crime_track_c/Temporal_Anomaly_Annotation_for_Testing_Videos.txt'),
    ]
    for lp in local_cands:
        if lp.exists(): return lp.read_text(encoding='utf-8')
    ctx = ssl.create_default_context(); ctx.check_hostname = False; ctx.verify_mode = ssl.CERT_NONE
    for u in urls:
        try:
            txt = urllib.request.urlopen(u, context=ctx, timeout=20).read().decode('utf-8')
            (DRIVE_DIR / 'Temporal_Anomaly_Annotation_for_Testing_Videos.txt').write_text(txt, encoding='utf-8')
            return txt
        except Exception as e:
            print('Ann URL failed:', u, e, flush=True)
    raise RuntimeError('Could not fetch Temporal_Anomaly_Annotation_for_Testing_Videos.txt')

def eval_track_c_onnx(onnx_path, thrs_dict):
    track_pkl = DRIVE_DIR / 'ucf_crime_tracks_trackc.pkl'
    if not track_pkl.exists():
        print('[WARN] ucf_crime_tracks_trackc.pkl not found on Drive; skipping Track C.')
        return None
    tracks_db = pickle.load(open(track_pkl, 'rb'))
    ann_txt = _fetch_ucf_test_ann()
    shoplift_ann, normal_vids = {}, []
    for line in ann_txt.splitlines():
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

    sess = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
    in_name = sess.get_inputs()[0].name
    thr50, thr20, thr10 = float(thrs_dict[50]), float(thrs_dict[20]), float(thrs_dict[10])

    win_y, win_s = [], []
    h50 = h20 = h10 = total_evs = 0
    fa50 = fa20 = fa10 = norm_h = 0
    norm_hours = 0.0

    for vid, fspans in sorted(shoplift_ann.items()):
        if vid not in tracks_db: continue
        info = tracks_db[vid]
        fps = info['nat_fps']
        sec_spans = [(sf / fps, ef / fps) for sf, ef in fspans]
        vt, vs = [], []
        for pid, tr in info['tracks'].items():
            if len(tr) < 8: continue
            t_grid = np.arange(max(F2.WINDOW_S, tr[0][0] + F2.WINDOW_S / 2.0), tr[-1][0] + 0.01, 0.25)
            batch, tends = [], []
            for te in t_grid:
                w = F2.window_features(tr, float(te))
                if w is not None: batch.append(w); tends.append(float(te))
            if not batch: continue
            probs = sess.run(None, {in_name: np.stack(batch, 0).astype(np.float32)})[0].reshape(-1)
            for te, p in zip(tends, probs):
                mid = te - F2.WINDOW_S / 2.0
                if any(a <= mid <= b for a, b in sec_spans):
                    win_y.append(1); win_s.append(float(p))
                elif not any((a - 2.0) <= mid <= (b + 2.0) for a, b in sec_spans):
                    win_y.append(0); win_s.append(float(p))
                vt.append(te); vs.append(float(p))
        vt, vs = np.array(vt), np.array(vs)
        for a, b in sec_spans:
            total_evs += 1
            if len(vt):
                m_e = (vt - F2.WINDOW_S / 2.0 >= a - 2.0) & (vt - F2.WINDOW_S / 2.0 <= b + 2.0)
                if m_e.any():
                    mx = vs[m_e].max()
                    if mx >= thr50: h50 += 1
                    if mx >= thr20: h20 += 1
                    if mx >= thr10: h10 += 1

    for vid in normal_vids:
        if vid not in tracks_db: continue
        info = tracks_db[vid]
        norm_hours += info['dur_s'] / 3600.0
        vt, vs = [], []
        for pid, tr in info['tracks'].items():
            if len(tr) < 8: continue
            t_grid = np.arange(max(F2.WINDOW_S, tr[0][0] + F2.WINDOW_S / 2.0), tr[-1][0] + 0.01, 0.25)
            batch, tends = [], []
            for te in t_grid:
                w = F2.window_features(tr, float(te))
                if w is not None: batch.append(w); tends.append(float(te))
            if not batch: continue
            probs = sess.run(None, {in_name: np.stack(batch, 0).astype(np.float32)})[0].reshape(-1)
            vt.extend(tends); vs.extend(probs.tolist())
            for p in probs: win_y.append(0); win_s.append(float(p))
        vt, vs = np.array(vt), np.array(vs)
        if len(vt):
            fa50 += count_alerts(vt[vs >= thr50])
            fa20 += count_alerts(vt[vs >= thr20])
            fa10 += count_alerts(vt[vs >= thr10])

    return dict(
        n_shoplift_events=total_evs, normal_hours=round(norm_hours, 3),
        window_roc_auc=round(float(roc_auc_score(win_y, win_s)), 4),
        window_pr_auc=round(float(average_precision_score(win_y, win_s)), 4),
        catch_at_50=round(h50 / max(1, total_evs), 4),
        catch_at_20=round(h20 / max(1, total_evs), 4),
        catch_at_10=round(h10 / max(1, total_evs), 4),
        ucf_norm_fa_at_50=round(fa50 / max(1e-6, norm_hours), 2),
        ucf_norm_fa_at_20=round(fa20 / max(1e-6, norm_hours), 2),
        ucf_norm_fa_at_10=round(fa10 / max(1e-6, norm_hours), 2),
    )

def export_v3_bundle(cfg, seed=0):
    net, thrs = train_and_cal_v3(np.ones(len(DF_ALL), dtype=bool), cfg, seed=seed)
    net_cpu = net.cpu().eval()
    onnx_p = BUNDLE_V3 / 'olopa_theft_v3.onnx'
    kw = dict(input_names=['windows'], output_names=['theft_prob'], dynamic_axes={'windows': {0: 'n'}, 'theft_prob': {0: 'n'}}, opset_version=17)
    try:
        torch.onnx.export(net_cpu, torch.zeros(1, F2.STEPS, F2.N_FEAT), str(onnx_p), dynamo=False, **kw)
    except TypeError:
        torch.onnx.export(net_cpu, torch.zeros(1, F2.STEPS, F2.N_FEAT), str(onnx_p), **kw)
    sess = ort.InferenceSession(str(onnx_p), providers=['CPUExecutionProvider'])
    max_diff = 0.0
    m_rtm = np.flatnonzero(DF_ALL.domain.values == 'RTMPose')[:7]
    for b in [X2_ALL[:1], X2_ALL[:7], X2_ALL[:512], X2_ALL[m_rtm], np.zeros((7, F2.STEPS, F2.N_FEAT), np.float32)]:
        if len(b) == 0: continue
        max_diff = max(max_diff, float(np.abs(net_cpu(torch.from_numpy(b)).detach().numpy() - sess.run(None, {'windows': b})[0]).max()))

    track_c = eval_track_c_onnx(onnx_p, thrs)
    meta_out = {
        'name': 'Olopa theft model v3 (v2 + 29 UCF-Crime Shoplifting Train clips)',
        'seed': int(seed),
        'thief_hash': UCF_THIEF_HASH,
        'thresholds': {'50_per_cam_hr': float(thrs[50]), '20_per_cam_hr': float(thrs[20]), '10_per_cam_hr': float(thrs[10])},
        'default_threshold': float(thrs[20]),
        'onnx_parity_max_diff': float(f'{max_diff:.2e}'),
        'track_c_ucf_test': track_c,
    }
    (BUNDLE_V3 / 'olopa_theft_v3.json').write_text(json.dumps(meta_out, indent=2), encoding='utf-8')
    f2_src = Path(F2.__file__)
    if f2_src.exists(): shutil.copy(f2_src, BUNDLE_V3 / 'olopa_features_v2.py')
    print(f'Exported v3 bundle (seed={seed}, parity={max_diff:.2e}) -> {BUNDLE_V3}', flush=True)
    print('=== TRACK C (UCF-CRIME TEST ZERO-SHOT) FOR V3 ===', json.dumps(track_c, indent=2), flush=True)
    return meta_out

# ==============================================================================
# PART 6: Full Evaluation Loop (Seeds 0, 1, 2 — saves after each seed)
# ==============================================================================
def eval_v3_seed(name, cfg, seed=0):
    t0 = time.time()
    oof_s = np.zeros(len(DF_ALL), np.float32)
    oof_z = np.zeros((len(DF_ALL), cfg['emb_dim']), np.float32)
    thr20_v = np.zeros(len(DF_ALL), np.float32)
    thr10_v = np.zeros(len(DF_ALL), np.float32)
    nets = {}

    for k in range(N_FOLDS):
        # All G_UCF_TR have FOLDS_ALL == -1 != k, so they join every training fold cleanly!
        tr_m = ((FOLDS_ALL != k) | DF_ALL.group.isin(['G2', 'G5', 'G_UCF_TR']).values)
        net, thrs = train_and_cal_v3(tr_m, cfg, seed=seed)
        te_m = (FOLDS_ALL == k)
        s_k, z_k = _predict_fast(net, te_m, return_z=True)
        oof_s[te_m], oof_z[te_m] = s_k, z_k
        thr20_v[te_m], thr10_v[te_m] = thrs[20], thrs[10]
        nets[k] = net

    m_pl = (DF_ALL.source.values == 'poselift-test')
    m_stg = (DF_ALL.source.values == 'retails-staged')
    m_ev = (DF_ALL.source.values == 'retails-eval')
    m_af = DF_ALL.group.isin(['G3', 'G4']).values

    auc_pl, ap_pl = weighted_aucs(DF_ALL.iloc[m_pl], oof_s[m_pl])
    auc_stg, _ = weighted_aucs(DF_ALL.iloc[m_stg], oof_s[m_stg])
    auc_af_cv, _ = weighted_aucs(DF_ALL.iloc[m_af], oof_s[m_af])
    fa20 = eval_event_metrics(DF_ALL.iloc[m_ev], oof_s[m_ev], thr20_v[m_ev], [], 0, normal_only=True) / EV['eval_hours']
    fa10 = eval_event_metrics(DF_ALL.iloc[m_ev], oof_s[m_ev], thr10_v[m_ev], [], 0, normal_only=True) / EV['eval_hours']
    pl20 = eval_event_metrics(DF_ALL.iloc[m_pl], oof_s[m_pl], thr20_v[m_pl], EV['pl_events'], PAD_S)
    pl10 = eval_event_metrics(DF_ALL.iloc[m_pl], oof_s[m_pl], thr10_v[m_pl], EV['pl_events'], PAD_S)
    stg20 = eval_event_metrics(DF_ALL.iloc[m_stg], oof_s[m_stg], thr20_v[m_stg], EV['stg_events'], STG_PAD_S)

    af_evs = [ev for ev in EV['manifest_events'] if ev[4] in ('G3', 'G4')]
    ev_map = defaultdict(list)
    for vid, a, b, _, _ in af_evs: ev_map[vid].append((a, b))
    dur_map = {v: EV['manifest_min'][v] for v in DF_ALL.loc[m_af, 'video'].unique()}
    af_fa_cv, _ = eval_clip_false_rates(DF_ALL.iloc[m_af], oof_s[m_af], thr20_v[m_af], ev_map, dur_map)

    # B1 (African Zero-Shot, includes G_UCF_TR)
    net_b1, thr_b1 = train_and_cal_v3(DF_ALL.group.isin(['G1', 'G2', 'G5', 'G_UCF_TR']).values, cfg, seed=seed)
    s_b1 = _predict_fast(net_b1, m_af)
    b1_auc, _ = weighted_aucs(DF_ALL.iloc[m_af], s_b1)
    b1_cat = eval_event_metrics(DF_ALL.iloc[m_af], s_b1, thr_b1[20], af_evs, PAD_S)
    b1_fa, _ = eval_clip_false_rates(DF_ALL.iloc[m_af], s_b1, thr_b1[20], ev_map, dur_map)

    # B2 (US-chain Holdout, includes G_UCF_TR)
    net_b2, thr_b2 = train_and_cal_v3(DF_ALL.group.isin(['G1', 'G3', 'G4', 'G4_KE', 'G5', 'G_UCF_TR']).values, cfg, seed=seed)
    m_g2 = (DF_ALL.group.values == 'G2')
    s_b2 = _predict_fast(net_b2, m_g2)
    b2_auc, _ = weighted_aucs(DF_ALL.iloc[m_g2], s_b2)
    b2_cat = eval_event_metrics(DF_ALL.iloc[m_g2], s_b2, thr_b2[20], [ev for ev in EV['manifest_events'] if ev[4] == 'G2'], PAD_S)

    # B3 (Zero-Shot PoseLift Holdout — NO PoseLift/RetailS theft labels, WITH Gold+African+UCF_Train!)
    m_tr_b3 = (DF_ALL.group.isin(['G2', 'G3', 'G4', 'G4_KE', 'G5', 'G_UCF_TR']).values | DF_ALL.source.isin(['poselift-train', 'retails-pool']).values)
    net_b3, thr_b3 = train_and_cal_v3(m_tr_b3, cfg, seed=seed)
    s_b3 = _predict_fast(net_b3, m_pl)
    b3_auc, _ = weighted_aucs(DF_ALL.iloc[m_pl], s_b3)
    b3_cat = eval_event_metrics(DF_ALL.iloc[m_pl], s_b3, thr_b3[20], EV['pl_events'], PAD_S)

    # S1 & S2
    m_pos_ta = (DF_ALL.label.values == 1) & (FOLDS_ALL >= 0)
    s_pos_ta = oof_s[m_pos_ta]
    X_rev_t = _reverse_from_raw_fast(RAW_ALL_T[torch.nonzero(torch.from_numpy(m_pos_ta), as_tuple=True)[0].to(DEVICE)])
    s_rev_ta = np.zeros_like(s_pos_ta)
    f_ta = FOLDS_ALL[m_pos_ta]
    for k in range(N_FOLDS):
        mk = (f_ta == k)
        if mk.any(): s_rev_ta[mk] = _predict_fast(nets[k], None, X_override_t=X_rev_t[torch.from_numpy(mk).to(DEVICE)])
    s1_auc = float(roc_auc_score(np.r_[np.ones(len(s_pos_ta)), np.zeros(len(s_rev_ta))], np.r_[s_pos_ta, s_rev_ta]))
    s1_d = float(s_pos_ta.mean() - s_rev_ta.mean())

    m_norm = (DF_ALL.label.values == 0) & (FOLDS_ALL >= 0)
    z_norm, d_norm = oof_z[m_norm], (DF_ALL.domain.values[m_norm] == 'RTMPose').astype(int)
    s2_pr = np.nan
    if len(np.unique(d_norm)) == 2 and d_norm.sum() >= 20:
        rng = np.random.default_rng(0); idx = np.arange(len(d_norm)); rng.shuffle(idx); sp = int(0.7 * len(idx))
        clf = LogisticRegression(max_iter=500, class_weight='balanced').fit(z_norm[idx[:sp]], d_norm[idx[:sp]])
        s2_pr = float(roc_auc_score(d_norm[idx[sp:]], clf.predict_proba(z_norm[idx[sp:]])[:, 1]))

    del nets, net_b1, net_b2, net_b3; gc.collect()
    return dict(
        cfg=name, seed=seed, wall_s=round(time.time() - t0, 1),
        auc_pl=round(auc_pl, 3), ap_pl=round(ap_pl, 3),
        pl20=round(pl20, 3), pl10=round(pl10, 3), fa20=round(fa20, 1), fa10=round(fa10, 1),
        auc_stg=round(auc_stg, 3), stg20=round(stg20, 3),
        af_cv=round(auc_af_cv, 3), af_fa=round(af_fa_cv, 2),
        b1_auc=round(b1_auc, 3), b1_cat=round(b1_cat, 3), b1_fa=round(b1_fa, 2),
        b2_auc=round(b2_auc, 3), b2_cat=round(b2_cat, 3),
        b3_auc=round(b3_auc, 3), b3_cat=round(b3_cat, 3),
        s1_auc=round(s1_auc, 3), s1_d=round(s1_d, 3), s2_pr=round(s2_pr, 3),
    )

V3_CFG = dict(
    emb_dim=24, bs=512, pos_repeat=2,
    shares=(0.38, 0.20, 0.24, 0.18),  # pl, stg, rtm_base, ucf_train
    pos_w_cap=20.0, neg_focal=0.5, lr=9e-4, epochs=16, swa_start=10,
    w_dom=1.2, w_dann=1.6, lam_grl=1.6, w_rev=0.18, rev_margin=0.90,
)

OUT_RES = DRIVE_DIR / 'v3_ucf_results.json'
ms_rows = json.loads(OUT_RES.read_text(encoding='utf-8')) if OUT_RES.exists() else []
ms_rows = [r for r in ms_rows if isinstance(r, dict) and 'seed' in r and str(r.get('cfg', '')).startswith('V3_UCF_seed')]
done_seeds = {int(r['seed']) for r in ms_rows}

for sd in [0, 1, 2]:
    if sd not in done_seeds:
        print(f'=== Training V3_UCF seed {sd} ===', flush=True)
        r = eval_v3_seed(f'V3_UCF_seed{sd}', V3_CFG, seed=sd)
        ms_rows.append(r)
        done_seeds.add(sd)
        print(json.dumps(r, indent=2), flush=True)
        OUT_RES.write_text(json.dumps(ms_rows, indent=2), encoding='utf-8')
    # Immediately export Seed 0 bundle + Track C eval so we have full results right after Seed 0!
    if sd == 0 and not (BUNDLE_V3 / 'olopa_theft_v3.onnx').exists():
        b_meta = export_v3_bundle(V3_CFG, seed=0)
        ms_rows.append({'cfg': 'V3_UCF_TRACK_C_SEED0', **b_meta})
        OUT_RES.write_text(json.dumps(ms_rows, indent=2), encoding='utf-8')

seed_only = sorted([r for r in ms_rows if str(r.get('cfg', '')).startswith('V3_UCF_seed')], key=lambda x: x['seed'])
if len(seed_only) == 3:
    med_seed = int(sorted(seed_only, key=lambda x: x['auc_pl'])[1]['seed'])
    b_final = export_v3_bundle(V3_CFG, seed=med_seed)
    num_keys = [k for k in seed_only[0] if isinstance(seed_only[0][k], (int, float)) and k not in ('seed', 'wall_s')]
    mean_row = {'cfg': 'V3_UCF_MEAN_3SEEDS'}
    std_row = {'cfg': 'V3_UCF_STD_3SEEDS'}
    for k in num_keys:
        vals = [float(r[k]) for r in seed_only]
        mean_row[k] = round(float(np.mean(vals)), 4)
        std_row[k] = round(float(np.std(vals)), 4)
    final_out = seed_only + [mean_row, std_row, {'cfg': 'V3_UCF_FINAL_BUNDLE', **b_final}]
    OUT_RES.write_text(json.dumps(final_out, indent=2), encoding='utf-8')
    print('=== V3_UCF 3-SEED MEAN ===', json.dumps(mean_row, indent=2), flush=True)
print('=== V3 TRAINING COMPLETE ===', flush=True)
