"""Follow-up experiments, in both directions (train 0 -> test 8 and train 8 -> test 0):

1. checks: effect of the sleep-stage columns, and raw vs per-night z-scored features
2. Wake gate: every run is also scored with P(arousal) forced to 0 in Wake epochs
3. feature selection: beta + EMG + stage with 3 and 10 s windows ("selected"), and all
   families with 3 and 10 s windows only ("context_3_10")
4. importance re-check on held-out blocks of the TRAINING night (no test-night bias)

Outputs: results/benchmarks/followup.csv, results/benchmarks/importance_inner.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root: makes `arousal` importable

import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from arousal.config import CONFIG
from arousal.keepawake import keep_awake
from arousal.evaluate import grouped_permutation_importance
from arousal.experiment import build_tables, feature_sets, inner_splits, run_config
from arousal.models import make_model

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("followup")

DIRECTIONS = [([0], [8]), ([8], [0])]
# (feature set, table, model, strategy)
RUNS = [
    # checks: z-scoring and stage
    ("stats_1s", "raw", "xgb", "weight"), ("stats_1s", "z", "xgb", "weight"),
    ("stats_1s", "raw", "logreg", "weight"), ("stats_1s", "z", "logreg", "weight"),
    ("spectral_1s", "raw", "xgb", "weight"), ("spectral_1s", "z", "xgb", "weight"),
    ("spectral_1s", "z", "logreg", "weight"),
    ("spectral_1s_nostage", "z", "xgb", "weight"), ("spectral_1s_nostage", "z", "logreg", "weight"),
    # full context (reference) and without stage
    ("context", "z", "xgb", "weight"), ("context", "z", "rf", "bsmote_0.2"),
    ("context_nostage", "z", "xgb", "weight"),
    # feature selection
    ("context_3_10", "z", "xgb", "weight"), ("context_3_10", "z", "logreg", "weight"),
    ("selected", "z", "xgb", "weight"), ("selected", "z", "logreg", "weight"),
    ("selected", "z", "rf", "bsmote_0.2"),
]


def importance_groups(cols, cfg):
    base, ctx, stage = cols["base"], cols["ctx"], cols["stage"]
    by_type = {"1 s (no context)": base, "stage": stage}
    for w in cfg["windows"]:
        for kind in ("past", "fut", "con"):
            by_type[f"{kind}{w}"] = [c for c in ctx if c.endswith(f"__{kind}{w}")]
    fams = list(cfg["bands"]) + ["centroid", "sef95", "fast_slow", "EMG"]
    by_family = {f: [c for c in base + ctx
                     if (f == "EMG" and c.startswith("EMG")) or f"_{f}_" in c.split("__")[0] + "_"]
                 for f in fams}
    return by_type, by_family


def inner_importance(train, cols, sets, cfg, direction):
    """XGB trained on the first blocks of the training night, permuted on its last block."""
    tr, va = list(inner_splits(len(train), cfg["inner_blocks"], cfg["inner_gap_s"]))[-1]
    X, y = train[sets["context"]], train.target.to_numpy()
    mdl = make_model("xgb", "weight", (y[tr] == 0).sum() / y[tr].sum(), cfg["seed"])
    mdl.fit(X.iloc[tr], y[tr])
    by_type, by_family = importance_groups(cols, cfg)
    ref, a = grouped_permutation_importance(mdl, X.iloc[va], y[va], by_type, 3, cfg["seed"])
    _, b = grouped_permutation_importance(mdl, X.iloc[va], y[va], by_family, 3, cfg["seed"])
    out = pd.concat([pd.DataFrame({"group": list(a), "auprc_drop": list(a.values()),
                                   "grouping": "window/type"}),
                     pd.DataFrame({"group": list(b), "auprc_drop": list(b.values()),
                                   "grouping": "feature family"})])
    out["direction"], out["ref_auprc"] = direction, ref
    log.info("%s inner-validation importance (AUPRC %.3f):\n%s", direction, ref,
             out[["grouping", "group", "auprc_drop"]].round(4).to_string(index=False))
    return out


def main(cfg=CONFIG):
    keep_awake()
    np.random.seed(cfg["seed"])
    res = Path(cfg["benchmarks_dir"]); res.mkdir(parents=True, exist_ok=True)
    df_raw, df_z, cols = build_tables([0, 8], cfg)
    tables = {"raw": df_raw, "z": df_z}
    sets = feature_sets(cols, cfg)
    log.info("feature set sizes: %s", {k: len(v) for k, v in sets.items()})

    # resume: keep finished runs / importances from a previous (interrupted) execution
    key_cols = ["direction", "feature_set", "table", "model", "strategy"]
    rows, imps, done, imp_done = [], [], set(), set()
    if (res / "followup.csv").exists():
        prev = pd.read_csv(res / "followup.csv")
        rows = prev.to_dict("records")
        done = set(map(tuple, prev[key_cols].astype(str).to_numpy()))
    if (res / "importance_inner.csv").exists():
        prev_imp = pd.read_csv(res / "importance_inner.csv")
        imps, imp_done = [prev_imp], set(prev_imp["direction"])
    if done:
        log.info("resuming: %d runs already done", len(done))

    for train_r, test_r in DIRECTIONS:
        direction = f"{train_r[0]}->{test_r[0]}"
        if direction not in imp_done:
            imps.append(inner_importance(df_z[df_z.record.isin(train_r)].reset_index(drop=True),
                                         cols, sets, cfg, direction))
            pd.concat(imps).to_csv(res / "importance_inner.csv", index=False)
        for fs, table, model, strat in RUNS:
            if (direction, fs, table, model, strat) in done:
                continue
            t = tables[table]
            train = t[t.record.isin(train_r)].reset_index(drop=True)
            test = t[t.record.isin(test_r)].reset_index(drop=True)
            tag = {"direction": direction, "feature_set": fs, "table": table}
            row, _, _ = run_config(train, test, sets[fs], model, strat, cfg, tag)
            rows.append(row)
            pd.DataFrame(rows).to_csv(res / "followup.csv", index=False)
    log.info("done -> %s", res)


if __name__ == "__main__":
    main()
