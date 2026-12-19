"""Best XGBoost model ("variant A") from start to finish: evaluation + submission.

Model
  Per-second EEG/EMG features of the 8 EEG derivations + chin EMG (arousal/features.py):
    beta power (log, relative), (alpha+beta)/(delta+theta) "fast_slow", alpha and sigma relative
    power, EMG log-RMS; each with 3 s and 10 s context windows (past mean, future mean,
    contrast with the 10 s before), z-scored within each night, + sleep stage one-hot
    -> 292 features.
  XGBoost: 400 trees, depth 5, learning rate 0.05, subsample 0.8, colsample 0.5,
    scale_pos_weight = (#non-arousal / #arousal) of the training nights.
  Wake gate: P(arousal) = 0 in Wake epochs.
  Post-processing: 3 s median -> threshold -> merge gaps < 2 s -> drop events < 3 s.

Steps
  1. Leave-one-night-out on the 10 labelled nights (scripts/run_scaled.py): each night is
     predicted by a model trained on the 9 others, its threshold tuned on those 9 only.
     -> results/lono/scaled_lono_{nights,predictions}_A_freqshift.*   (about 1.5 h on CPU)
     Reference: pooled per-second F1 0.754, AUPRC 0.831.
  2. Submission (scripts/make_submission.py): global threshold from step 1, final model on
     all 10 nights, test nights 10-14.
     -> results/submissions/submission_xgb_selected_A_freqshift{.csv,_probs.pkl}  (a few min)
     Public leaderboard: see the README (the blend with the U-Net scored 0.815).

Usage
  python scripts/train_best_xgb.py               # steps 1 and 2
  python scripts/train_best_xgb.py --skip-lono   # step 2 only, reuses the saved step-1 predictions
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root: makes `arousal` importable

import argparse
import copy

from arousal.config import CONFIG


def best_config():
    cfg = copy.deepcopy(CONFIG)
    cfg["selection"]["families"] = list(CONFIG["best_xgb"]["families"])
    cfg["selection"]["windows"] = list(CONFIG["best_xgb"]["windows"])
    return cfg, CONFIG["best_xgb"]["tag"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--skip-lono", action="store_true",
                    help="reuse results/lono/scaled_lono_predictions_<tag>.pkl (no 1.5 h evaluation)")
    args = ap.parse_args()

    import make_submission
    import run_scaled

    cfg, tag = best_config()
    if not args.skip_lono:
        run_scaled.main(cfg, tag)
    make_submission.main(cfg, tag)
