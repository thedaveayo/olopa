"""Olopa live demo: run the theft model on a video file, a webcam, or a CCTV stream, on an ordinary PC.

    pip install rtmlib onnxruntime opencv-python numpy
    python -m olopa.live shop.mp4
    python -m olopa.live 0                                       # webcam
    python -m olopa.live rtsp://user:pass@192.168.1.10/stream    # CCTV / DVR stream
    python -m olopa.live shop.mp4 --save shop_olopa.mp4 --no-show --all-frames

People get stick figures. Anyone whose last 2 seconds of movement scores above the threshold gets a red box and "THEFT?",
and an alert line is printed. Everything runs on this PC: no internet, no per-alert cost.
The model's .json (thresholds) must sit next to the .onnx file.
"""
import argparse, json, sys, time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from rtmlib import Body

PROC_FPS = 10          # stick figures 10 times a second
DET_EVERY = 5          # find people every 5th processed frame; follow them in between (the person finder is the slow part)
SCORE_EVERY_S = 0.25   # score every quarter second, as in training
FLAG_HOLD_S = 2.0      # keep a red box up for 2 s after a high score
ALERT_GAP_S = 10.0     # print at most one alert per 10 s
EDGES = [(5, 7), (7, 9), (6, 8), (8, 10), (5, 6), (5, 11), (6, 12), (11, 12), (11, 13), (13, 15), (12, 14), (14, 16)]


def kp_box(kp, shape, conf_min, grow=0.25):
    pts = kp[kp[:, 2] >= conf_min, :2]
    if len(pts) < 3:
        pts = kp[:, :2]
    (x1, y1), (x2, y2) = pts.min(0), pts.max(0)
    dx, dy = (x2 - x1) * grow + 10, (y2 - y1) * grow + 10
    return [max(0, x1 - dx), max(0, y1 - dy), min(shape[1] - 1, x2 + dx), min(shape[0] - 1, y2 + dy)]


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0])); h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('source', help='video file, webcam number (0), or stream URL')
    ap.add_argument('--model', default=str(Path(__file__).resolve().parent.parent / 'weights' / 'olopa_theft_v4.onnx'))
    ap.add_argument('--threshold', type=float, help='theft score needed for a red box (default: from the model json)')
    ap.add_argument('--save', help='also write the annotated video here (.mp4)')
    ap.add_argument('--no-show', action='store_true', help="don't open a window (e.g. on a server)")
    ap.add_argument('--all-frames', action='store_true', help='video files: process every frame even if slower than real time')
    ap.add_argument('--pose', default='balanced', choices=['lightweight', 'balanced', 'performance'], help='pose model size: lightweight is fastest')
    args = ap.parse_args()

    model_path = Path(args.model)
    from olopa import features as F
    cfg_path = model_path.with_suffix('.json')
    if not cfg_path.exists():                                   # group models share the main model's json
        cfg_path = model_path.with_name(model_path.stem.split('_group')[0] + '.json')
    cfg = json.load(open(cfg_path)) if cfg_path.exists() else {}
    thr = args.threshold if args.threshold is not None else cfg.get('default_threshold', 0.5)
    sess = ort.InferenceSession(str(model_path), providers=['CPUExecutionProvider'])
    body = Body(mode=args.pose, backend='onnxruntime', device='cpu')

    is_file = not (args.source.isdigit() or '://' in args.source)
    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    if not cap.isOpened():
        sys.exit(f'Could not open {args.source}')
    if not is_file:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)                     # always work on the newest camera frame
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25
    step = max(1, round(src_fps / PROC_FPS))
    writer = None
    print(f'model {model_path.name}, threshold {thr:.3f}, pose {args.pose}. Press q to quit.')

    tracks, history, flagged, scores = {}, defaultdict(lambda: deque(maxlen=60)), {}, {}
    next_id, idx, n_proc, last_score, last_alert, prev = 0, 0, 0, -1.0, -1e9, []
    wall0, proc_times = time.time(), deque(maxlen=20)
    while True:
        realtime_file = is_file and not args.all_frames
        if realtime_file:                                       # play at real speed: wait if ahead, skip frames if behind
            want = max(idx + step - 1, int((time.time() - wall0) * src_fps))
            wait = want / src_fps - (time.time() - wall0)
            if wait > 0:
                time.sleep(wait)
            while idx < want and cap.grab():
                idx += 1
        ok, img = cap.read()
        if not ok:
            break
        idx += 1
        if not realtime_file and (idx - 1) % step:
            continue
        now = (idx - 1) / src_fps if is_file else time.time() - wall0
        t_start = time.time()

        if n_proc % DET_EVERY == 0 or not prev:
            boxes = np.asarray(body.det_model(img)).reshape(-1, 4)
        else:
            boxes = np.array([kp_box(p['kpts'], img.shape, F.CONF_MIN) for p in prev]).reshape(-1, 4)
        people = []
        if len(boxes):
            kps, confs = body.pose_model(img, bboxes=boxes)
            live = {pid: tb for pid, tb in tracks.items() if now - tb[1] <= 1.0}
            pairs = sorted(((iou(b, live[pid][0]), k, pid) for k, b in enumerate(boxes) for pid in live), reverse=True)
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
                history[assigned[k]].append((now, kp))
        prev, n_proc = people, n_proc + 1

        if now - last_score >= SCORE_EVERY_S:                   # score everyone in view on their last 2 seconds
            last_score = now
            batch, pids = [], []
            for p in people:
                x = F.window_features(list(history[p['pid']]), now)
                if x is not None:
                    batch.append(x); pids.append(p['pid'])
            if batch:
                probs = sess.run(None, {'windows': np.stack(batch).astype(np.float32)})[0]
                for pid, pr in zip(pids, probs):
                    scores[pid] = float(pr)
                    if pr >= thr:
                        flagged[pid] = now + FLAG_HOLD_S
                        if now - last_alert >= ALERT_GAP_S:
                            last_alert = now
                            print(f'ALERT  {now:7.1f} s  person {pid}  theft score {pr:.2f}')

        for p in people:                                        # draw
            red = flagged.get(p['pid'], -1) >= now
            c = (0, 0, 255) if red else (80, 200, 80)
            k, seen = p['kpts'], p['kpts'][:, 2] >= F.CONF_MIN
            for a, b in EDGES:
                if seen[a] and seen[b]:
                    cv2.line(img, tuple(map(int, k[a, :2])), tuple(map(int, k[b, :2])), c, 2)
            x1, y1, x2, y2 = map(int, p['box'])
            cv2.rectangle(img, (x1, y1), (x2, y2), c, 4 if red else 1)
            label = f"id {p['pid']}  {scores.get(p['pid'], 0):.2f}" + ('  THEFT?' if red else '')
            cv2.putText(img, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, .7, c, 2)
        proc_times.append(time.time() - t_start)
        speed = 1 / max(1e-6, np.mean(proc_times))
        cv2.putText(img, f'Olopa v4  {now:6.1f}s  {speed:4.1f} frames/s  (live needs {PROC_FPS})', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, .8, (255, 255, 255), 2)

        if args.save:
            if writer is None:
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*'mp4v'), src_fps / step, (img.shape[1], img.shape[0]))
            writer.write(img)
        if not args.no_show:
            cv2.imshow('Olopa', img)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
