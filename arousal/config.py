"""All tunable parameters of the arousal pipeline in one place.

Paths are absolute (built from the project root), so scripts and notebooks work from any
working directory.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # project root
RESULTS = ROOT / "results"

CONFIG = {
    # --- paths
    "data_dir": str(ROOT / "data"),                  # competition files (never modified)
    "cache_dir": str(ROOT / "cache"),                # per-record feature tables (pickle)
    "results_dir": str(RESULTS),
    "benchmarks_dir": str(RESULTS / "benchmarks"),   # first single-night benchmarks (0 -> 8)
    "lono_dir": str(RESULTS / "lono"),               # leave-one-night-out runs (10 nights)
    "filter_dir": str(RESULTS / "event_filter"),     # false-alarm filter experiments
    "blend_dir": str(RESULTS / "blend"),             # U-Net + XGBoost blend reports
    "submissions_dir": str(RESULTS / "submissions"), # Kaggle submission files + test probabilities
    "models_dir": str(ROOT / "models"),              # U-Net probabilities downloaded from Kaggle

    # --- recordings
    "fs": 250,                     # Hz
    "epoch_s": 30,                 # hypnogram epoch length
    "train_records": [0],
    "test_records": [8],
    "eeg_channels": ["C3_M2", "C4_M1", "F3_F4", "F3_M2", "F3_O1", "F4_O2", "O1_M2", "O2_M1"],
    "emg_channel": "EMG",

    # --- per-second spectral features
    "spec_win_s": 2,               # window centred on each second, 1 s hop
    "bands": {
        "delta": (0.5, 4),
        "theta": (4, 8),
        "alpha": (8, 12),
        "sigma": (12, 16),
        "beta": (16, 30),
    },
    "total_band": (0.5, 30),
    "sef_quantile": 0.95,

    # --- context features
    "windows": [3, 10, 20],        # seconds
    "baseline_s": 10,              # length of the "stable sleep" window before each past window

    # --- validation / threshold tuning (inside the training night(s))
    "inner_blocks": 3,             # contiguous blocks of the training night used as inner folds
    "inner_gap_s": 30,             # training rows this close to the validation block are dropped
    "inner_group_folds": 3,        # multi-night runs: training nights split into this many folds

    # --- models and imbalance strategies
    "models": ["logreg", "tree", "rf", "xgb"],
    "strategies": ["weight", "bsmote_0.2", "bsmote_0.5"],

    # --- post-processing (applied to probabilities, per recording)
    "post": {
        "median_s": 3,             # rolling-median smoothing
        "merge_gap_s": 2,          # merge events separated by fewer seconds
        "min_event_s": 3,          # then drop events shorter than this
    },
    "event_iou": 0.3,

    # --- feature selection (from the permutation importance of the first benchmark)
    "selection": {
        "families": ["beta", "EMG"],   # feature families kept (+ sleep stage)
        "windows": [3, 10],            # context windows kept
    },
    "wake_gate": True,                 # also report results with P(arousal) forced to 0 in Wake

    # --- best XGBoost found ("variant A"): leave-one-night-out pooled F1 0.754, AUPRC 0.831
    "best_xgb": {
        "families": ["beta", "EMG", "fast_slow", "alpha_rel", "sigma_rel"],
        "windows": [3, 10],
        "tag": "A_freqshift",          # suffix of its result files
    },

    "seed": 0,
}
