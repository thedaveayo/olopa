# Training and evaluation code, as run

These are the scripts that produced the paper's results, unchanged except that the names of private clip sources are replaced with neutral codes. They ran in Google Colab on a T4 GPU, with data on Google Drive under `MyDrive/Olopa` and `MyDrive/PoseLift`.

**They are published so the method can be checked, and they do not run end to end from this repository.** The pipeline reads a manifest of the private clips (`clean_gold_manifest.json`), which is not released because those clips are not redistributed. Running on public data alone (PoseLift, RetailS, UCF-Crime) would need that dependency removed. The model, losses and protocol are fully specified in the paper and in these files.

| File | Role |
|---|---|
| `08_olopa_v2_pipeline.py` | The main notebook as a script, with cells separated by `# %%` (open it as a notebook with `jupytext`). It covers data loading (PoseLift, RetailS, clips), windowing, the network (`NetV2`), training with incident weighting, CORAL/DANN alignment and the time-reversal loss, threshold calibration, folds, Tracks A/B, sanity gates S1-S5 and ONNX export. |
| `colab_train_v3_ucf.py` | Adds UCF-Crime training clips: RTMPose extraction, thief-track selection, window building, the v3 recipe, and Track C (UCF-Crime test). Parts 1-5 build the shared data used by the scripts below. |
| `colab_combo_experiments.py` | `train_gen` and the recipe configurations (`V2R_CFG`, `UCFPOS_CFG`, ...), and the blend experiments that produced Olopa-v4 (0.75 v2-recipe + 0.25 UCF-Pos). |
| `colab_poselift_frame_eval.py` | The frame-level PoseLift runs of Table 5. It writes the files in `results/`. |
| `colab_stgcn_baseline.py` | The same-size ST-GCN baseline trained under the identical protocol. |

## Order of execution in Colab

1. Code cells 0-6 and 8 of `08_olopa_v2_pipeline.py` (setup, features, data, network, metrics, folds). Cell 8 is cut before its training loop.
2. `colab_train_v3_ucf.py` up to `# PART 6:` (UCF-Crime data, merged dataset `DF_ALL`, fold assignment `FOLDS_ALL`).
3. `colab_combo_experiments.py` (trainer and configurations).
4. Any experiment script, for example `colab_poselift_frame_eval.py`, which does steps 1-3 itself.

## Seeds and hardware

Every reported configuration was trained with seeds 0, 1 and 2. One v4 training (two member networks) takes about 6 minutes on a T4. The five-fold frame-level run takes about 30 minutes per seed.
