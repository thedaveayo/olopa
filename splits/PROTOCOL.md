# Evaluation protocol

This file defines every test in the paper and which files in this folder implement them. The rules apply to every model: thresholds are fixed before any test data are scored, every reported configuration uses three seeds (0, 1, 2), and results are given as mean ± standard deviation.

## Units

* **Window:** 2 seconds of one tracked person, 16 evenly spaced steps, 61 features (`olopa/features.py`). Windows are scored every 0.25 s. A window is identified by `(video, pid, t_end)`.
* **Label:** 1 = theft, 0 = normal, -1 = ambiguous (ignored in AUC).
* **Incident:** one theft event. Window AUC weights each incident equally (`olopa.metrics.window_auc`).
* **Alert:** a window at or above threshold. Alerts within 10 s in one video count as one.

## Files

| File | What it holds |
|---|---|
| `poselift_test_videos.csv` | The 47 PoseLift test videos (the authors' split), their frame counts, and whether any full 2-s window exists (6 do not). |
| `poselift_test_windows.csv` | The 723 scored windows on those videos: `video, pid, t_end, label, incident, fold, mid_frame`. Row order matches the score files in `results/scores/`. |
| `poselift_events.json` | The 43 PoseLift theft events used for catch rates: `[video, start_s, end_s, [thief pids]]`. |
| `public_splits.csv` | Every public video (PoseLift, RetailS, UCF-Crime train) with its source, group and five-fold assignment. Fold -1 = never held out (always in training). |

## Sources and groups

| Group | Sources | Public? |
|---|---|---|
| G1 | `poselift-train`, `poselift-test` (one US store), `retails-pool`, `retails-staged`, `retails-val`, `retails-eval` (same store) | Yes, from their authors |
| G_UCF_TR | UCF-Crime training videos | Yes, from their authors |
| G2 | one US convenience-store chain | No |
| G3, G4 | West African shop clips | No |
| G4_KE | two Kenyan clips | No |
| G5 | one UK clip | No |

RetailS days are split into `retails-pool` (training), `retails-val` (threshold calibration only) and `retails-eval` (measuring realised false alerts only). Neither val nor eval days are ever used for training.

## Tracks

| Track | Train on | Score |
|---|---|---|
| A: PoseLift | Five folds by video (`public_splits.csv`); G2, G5 and UCF train are always in training | Out-of-fold PoseLift windows: AUC, catch at 20 and 10 alerts per camera-hour on the 43 events |
| A: RetailS staged | Folds by camera | Staged thefts: AUC, catch at 20/h |
| A: African CV | Folds by incident | G3+G4 (not public) |
| B1: African zero-shot | Everything except G3, G4, G4_KE | G3+G4 (not public) |
| B2: Chain holdout | Everything except G2 | G2 (not public) |
| B3: PoseLift zero-shot | G2, G3, G4, G4_KE, G5, UCF train, plus **normal-only** PoseLift train and RetailS pool footage. No theft labels from the PoseLift/RetailS store. | PoseLift test |
| C: UCF-Crime test | Anything (UCF test is never used for training or selection) | 25 shoplifting events in 21 UCF-Crime test videos + 25 normal test videos |

## Frame-level PoseLift (Table 5)

Frame-level ROC-AUC on the authors' 47-video test split, with the frame mapping of the STG-NF evaluation code (`olopa.metrics.frame_scores`):

1. Each window's score goes to the frames within 2 frames (at 15 fps) of its middle frame.
2. Each frame keeps the highest score of anyone in it.
3. Frames covered by no window get the lowest score seen.
4. Each video is smoothed with Gaussian filters of sigma 1 to 6 in turn.
5. AUC is taken over all 4,846 test frames together.

This "stride" mapping was chosen before the run. The `mid` (0 frames) and `span` (±15 frames) mappings and the unsmoothed result are reported as checks.

Configurations in `results/`:

* `store_zero_shot`: the B3 training set above. This is the fair comparison with unsupervised methods, which train on that store's normal footage.
* `official_split`: all training data except the 47 test videos. Includes RetailS staged thefts from the same store.
* `our_folds`: the five-fold models of Track A, scored frame by frame (a check on the change of unit).

## Thresholds

For each model, thresholds for 50, 20 and 10 alerts per camera-hour are set on `retails-val` days only, with `olopa.metrics.calibrate_thresholds` (1,500 score quantiles, 10 s cooldown). They are frozen before any test footage is scored.
