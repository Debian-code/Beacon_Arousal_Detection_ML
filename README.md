# Sleep arousal detection (Beacon Biosignals challenge 2026)

Per-second detection of arousals in overnight polysomnography (12 channels at 250 Hz).
Training: nights 0-9 (labelled), test: nights 10-14. Metric: per-second F1 of the arousal class.

**Best result:** blend of a 1D U-Net on raw signals (0.4) and XGBoost on spectral context
features (0.6): nested cross-validation F1 **0.777**, public leaderboard **0.815**.

The full story (exploration, baseline, features, best XGBoost, error analysis, summary of every
experiment) is in [notebooks/Exploratory_notebook.ipynb](notebooks/Exploratory_notebook.ipynb).

## Folder layout

```
arousal/                  feature pipeline (Python package)
  config.py               every parameter and path; CONFIG["best_xgb"] = the best XGBoost
  features.py             per-second EEG spectral features, EMG RMS, sleep stage (cached)
  context.py              past / future / contrast windows, per-night z-score
  extra.py                heart rate (ECG) and EOG features (tested, not kept)
  models.py               model factory (logistic regression, tree, RF, XGBoost, SMOTE)
  evaluate.py             post-processing, thresholds, per-second and event metrics
  experiment.py           helpers of the first benchmarks
  keepawake.py            keeps Windows awake during long runs
deep_learning/
  cnn_arousal.py          1D U-Net (one logit per second)
  preprocessing.py        centring / padding, quantile normalisation, random crops
scripts/                  one script per experiment (run from anywhere)
  train_best_xgb.py       BEST XGBOOST: leave-one-night-out evaluation + submission
  run_quick_test.py       first benchmark, night 0 -> night 8 (models x features)
  run_followup.py         checks of the first benchmark (both directions, feature selection)
  run_scaled.py           leave-one-night-out on the 10 nights (options: --families, --tag, N2 weights)
  make_submission.py      final XGBoost on 10 nights -> test predictions
  blend_unet_xgb.py       U-Net + XGBoost blend (nested evaluation) -> submission
  run_event_filter.py     false-alarm filter (did not transfer to the test set)
  make_filtered_submission.py
notebooks/
  Exploratory_notebook.ipynb    main notebook (start here)
  kaggle_unet_arousal.ipynb     U-Net training, runs on a Kaggle GPU (mode "cv" or "full")
  arousals-walkthrough-notebook.ipynb   walkthrough provided by the competition
  archive/                      previous version of the exploratory notebook
tests/                    unit tests of the context features
data/                     competition files (not versioned, never modified)
cache/                    per-night feature tables (not versioned, rebuilt automatically)
models/unet/              U-Net probabilities downloaded from Kaggle (unet_probs.npz, unet_full_probs.npz)
results/
  benchmarks/             night 0 -> 8 benchmark, permutation importance
  lono/                   leave-one-night-out results (*.csv) and predictions (*.pkl) per variant
  event_filter/           false-alarm filter experiments
  blend/                  blend reports
  submissions/            Kaggle submission files (+ test probabilities)
  logs/                   logs of the long runs
```

## Reproducing

```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
kaggle competitions download -c beacon-biosignals-arousal-detection-challenge-2026 -p data   # then unzip

# best XGBoost: evaluation (~1.5 h on CPU) + submission
python scripts/train_best_xgb.py               # or --skip-lono to reuse the saved evaluation

# U-Net: run notebooks/kaggle_unet_arousal.ipynb on Kaggle (GPU), download unet_probs.npz
# (and unet_full_probs.npz in mode "full") into models/unet/, then:
python scripts/blend_unet_xgb.py               # -> results/submissions/submission_blend_unet_xgb.csv
```

Submissions are never uploaded by the scripts: upload the CSV to Kaggle by hand.

## Main results (per-second F1)

| model | evaluation | F1 |
|---|---|---|
| per-second amplitude statistics + LR / RF / XGBoost | night 0 -> 8 | 0.10-0.16 |
| spectral + context features + XGBoost | night 0 -> 8 | 0.78 |
| XGBoost, beta + EMG | leave-one-night-out | 0.716 |
| **XGBoost variant A** (+ fast/slow, alpha, sigma) | leave-one-night-out | **0.754** |
| 1D U-Net on raw signals | leave-one-night-out | 0.705 |
| **blend U-Net + XGBoost A** | nested leave-one-night-out / **public LB** | 0.777 / **0.815** |

Tried without gain: SMOTE instead of class weights, a second-stage false-alarm filter (worse on the
leaderboard), heavier loss weights on N2 false alarms, heart-rate and EOG features.
