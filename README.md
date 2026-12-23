# Olopa: pose-based shoplifting detection for low-cost CCTV

Code, evaluation protocol, data splits, held-out scores and model weights for the paper

> David Olujobi. *Olopa: Pose-Based Shoplifting Detection for Low-Cost CCTV, with a Leakage-Controlled Evaluation Protocol.* Preprint, Zenodo, 2026. [doi:10.5281/zenodo.25272529](https://doi.org/10.5281/zenodo.25272529)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25272529.svg)](https://doi.org/10.5281/zenodo.25272529)

Olopa is a 79,921-parameter network that scores two-second windows of one tracked person's body-pose keypoints for shoplifting. The released model, **Olopa-v4**, is a fixed 75/25 blend of two such networks, exported as one ONNX file that runs offline on an ordinary CPU. It works from skeletons only, so no faces or clothing are used.

**Model on Hugging Face:** [thedaveayo/olopa-v4](https://huggingface.co/thedaveayo/olopa-v4)

## Results at a glance

Three-seed means. Full tables and protocol are in the paper.

| Test | Olopa-v4 | Compared with |
|---|---|---|
| PoseLift, authors' test split, frame-level ROC-AUC (no theft labels from that store) | **0.722 ± 0.004** | Shopformer 0.692, STG-NF 0.675, TSGAD 0.634, GEPC 0.606 (published) |
| PoseLift thefts caught at a budget of 20 false alerts per camera-hour | **48.1%** | Same-size ST-GCN, same protocol: 39.5% (with our recipe), 30.2% (vanilla) |
| Zero-shot PoseLift, window ROC-AUC (store never seen with thefts) | **0.697** | Same-size ST-GCN: 0.50–0.55 |
| Telling a theft from the same motion played backwards (AUC) | **0.713** | Same-size ST-GCN: 0.54 |
| Model size | 2 × 79,921 parameters, one ONNX file, CPU | |

The published PoseLift methods learn from normal footage only, while Olopa also learns from labelled thefts in other stores. Section 7.3 of the paper discusses what that difference means for the comparison.

## Limitations

* **Unseen cameras:** on the UCF-Crime shoplifting test, window ROC-AUC is 0.561. At the default threshold it raised about 100 false alerts per hour on UCF-Crime normal video. Set thresholds on normal footage from your own cameras (see below).
* **Real shop clips:** on two hand-labelled clips it caught 1 of 8 thefts.
* **Intended use:** flagging short clips for a person to review.

## What is here

| Folder | Contents |
|---|---|
| `olopa/features.py` | The 61-feature window description (body-normalised, hip-occlusion fallback). Training and inference both use this file. |
| `olopa/metrics.py` | Every metric in the paper: frame-level AUC with the STG-NF frame mapping, incident-weighted window AUC, alert counting, validation-only thresholds at a false-alert budget, and event catch rate. |
| `olopa/live.py` | Runs the model on a video file, webcam or RTSP stream with RTMPose keypoints. |
| `weights/` | `olopa_theft_v4.onnx` and its card (`.json`): thresholds and held-out results. |
| `splits/` | The test-split files and fold assignments for every public video, plus `PROTOCOL.md`, which defines each track. |
| `results/` | Per-window scores for every frame-level run in Table 5 (3 configurations x 3 seeds), and the stored results. |
| `scripts/reproduce_table5.py` | Recomputes the frame-level rows of Table 5 from `results/` and the public PoseLift labels. |
| `training/` | The training and evaluation code exactly as it was run (Colab notebooks exported as scripts). See `training/README.md`. |
| `tests/` | Quick checks of the features and metrics. |

## Install

```
pip install -r requirements.txt
```

Python 3.10 or newer. `olopa/live.py` also needs `rtmlib` and `opencv-python`; the reproduction script does not.

## Reproduce the frame-level PoseLift results (Table 5)

1. Download PoseLift from its authors (https://github.com/TeCSAR-UNCC/PoseLift). You need the folder of test ground truth, `Pickle_files/GT/`, which holds one `.npy` of per-frame 0/1 labels per test video.
2. Run:

```
python scripts/reproduce_table5.py --gt path/to/PoseLift/Pickle_files/GT
```

The script scores all 47 test videos, prints every metric as a three-seed mean and standard deviation, and checks each number against `results/frame_eval_summary.json`. Expected headline lines:

```
Olopa-v4, no theft labels from the PoseLift store (B3)   0.722 +- 0.004   catch@20/h 23.3%
Olopa-v4, all our data except the 47 test videos         0.704 +- 0.003   catch@20/h 34.9%
```

This step reuses our saved window scores, so it checks the evaluation and not the training. To retrain the models, see `training/README.md`.

## Score your own windows

```python
import numpy as np, onnxruntime as ort
from olopa import features as F

# track: list of (time_in_seconds, keypoints) for one person, keypoints = (17, 3) COCO-17 x, y, confidence
x = F.window_features(track, t_end=12.0)          # (16, 61), or None if the person was seen too little
sess = ort.InferenceSession('weights/olopa_theft_v4.onnx', providers=['CPUExecutionProvider'])
p = sess.run(None, {'windows': x[None].astype(np.float32)})[0]   # theft probability
```

Thresholds for about 50, 20 and 10 false alerts per camera-hour are in `weights/olopa_theft_v4.json`. They were set on RetailS validation footage, so expect different alert rates on other cameras and set your own on normal footage from your cameras with `olopa.metrics.calibrate_thresholds`.

## Evaluate a new model under the same protocol

* **Frame-level on the PoseLift authors' split:** score the windows in `splits/poselift_test_windows.csv` (or your own frames) and call `olopa.metrics.frame_auc`.
* **Five-fold, window-level:** use the fold of each video in `splits/public_splits.csv`. Each fold is scored by a model trained without it.
* **Alert budget:** fix thresholds on normal validation footage with `calibrate_thresholds`, never on test data. Then report `catch_rate` on the 43 PoseLift theft events in `splits/poselift_events.json` at 20 and 10 alerts per camera-hour, as a mean over at least three seeds.

`splits/PROTOCOL.md` gives each track's training and test sets.

## What is not here

* **The West African, US-chain, UK and Kenyan clips (tracks A-African, B1, B2) are not redistributed.** They are social-media and CCTV clips used with the posters' permission for this research only. The tracks that use them cannot be rerun from this repository. Everything on PoseLift, RetailS and UCF-Crime can.
* **PoseLift, RetailS and UCF-Crime** must be downloaded from their authors, under their terms.

## Licences

* **Code:** MIT (`LICENSE`).
* **Model weights** (`weights/`) and **released scores** (`results/scores/`): CC BY-NC 4.0 (`MODEL_LICENSE.md`). They were trained on, or computed from, research datasets whose owners have not granted commercial use.

## Citation

```bibtex
@misc{olujobi2026olopa,
  author    = {Olujobi, David},
  title     = {Olopa: Pose-Based Shoplifting Detection for Low-Cost {CCTV}, with a Leakage-Controlled Evaluation Protocol},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25272529},
  url       = {https://doi.org/10.5281/zenodo.25272529},
  note      = {Preprint}
}
```

The same entry is in `CITATION.cff`.
