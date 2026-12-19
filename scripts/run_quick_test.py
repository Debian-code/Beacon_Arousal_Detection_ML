"""Quick benchmark: train on the training night(s), test on the test night(s) (config).

Feature sets compared
* stats_1s     : old baseline, min/max/mean/std of every channel per second (no context)
* spectral_1s  : per-second EEG spectral features + EMG log-RMS + sleep stage (no context)
* context      : spectral_1s + past / future / contrast windows
The thresholds are chosen on out-of-fold predictions of the training night (contiguous
blocks), never on the test night.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root: makes `arousal` importable

import logging
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from arousal.config import CONFIG
from arousal.keepawake import keep_awake
from arousal.context import add_context, zscore_per_record
from arousal.evaluate import (best_threshold_post, best_threshold_pr, event_metrics,
                              grouped_permutation_importance, plot_probability, postprocess,
                              second_metrics)
from arousal.features import base_columns, record_features
from arousal.models import make_model

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("bench")


def inner_splits(n: int, k: int, gap: int):
    """Contiguous blocks of one night; training rows within `gap` s of the block are dropped."""
    edges = np.linspace(0, n, k + 1).astype(int)
    idx = np.arange(n)
    for a, b in zip(edges[:-1], edges[1:]):
        yield idx[(idx < a - gap) | (idx >= b + gap)], idx[a:b]


def main(cfg=CONFIG):
    keep_awake()
    np.random.seed(cfg["seed"])
    res_dir = Path(cfg["benchmarks_dir"]); res_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ features
    records = cfg["train_records"] + cfg["test_records"]
    df = pd.concat([record_features(r, cfg) for r in records], ignore_index=True)
    base = base_columns(df)
    df = add_context(df, base, cfg["windows"], cfg["baseline_s"])
    stage = [c for c in df.columns if c.startswith("stage_")]
    stats = [c for c in df.columns if c.startswith("stat_")]
    ctx = [c for c in df.columns if "__" in c]
    df = zscore_per_record(df, base + ctx + stats)
    feature_sets = {"stats_1s": stats, "spectral_1s": base + stage, "context": base + ctx + stage}
    log.info("features: %d base, %d context, %d stage, %d stats", len(base), len(ctx),
             len(stage), len(stats))

    train = df[df.record.isin(cfg["train_records"])].reset_index(drop=True)
    test = df[df.record.isin(cfg["test_records"])].reset_index(drop=True)
    y_tr, y_te = train.target.to_numpy(), test.target.to_numpy()
    pos_weight = (y_tr == 0).sum() / y_tr.sum()
    splits = list(inner_splits(len(train), cfg["inner_blocks"], cfg["inner_gap_s"]))
    post = cfg["post"]

    runs = [(fs, m, "weight") for fs in ("stats_1s", "spectral_1s") for m in cfg["models"]]
    runs += [("context", m, s) for m in cfg["models"] for s in cfg["strategies"]]

    rows, fitted = [], {}
    for fs, m, strat in runs:
        t0 = time.time()
        cols = feature_sets[fs]
        X_tr, X_te = train[cols], test[cols]

        oof = np.zeros(len(train))                       # threshold tuning on the training night
        for tr, va in splits:
            mdl = make_model(m, strat, pos_weight, cfg["seed"]).fit(X_tr.iloc[tr], y_tr[tr])
            oof[va] = mdl.predict_proba(X_tr.iloc[va])[:, 1]
        thr_raw = best_threshold_pr(y_tr, oof)
        thr_post = best_threshold_post(y_tr, oof, post)

        mdl = make_model(m, strat, pos_weight, cfg["seed"]).fit(X_tr, y_tr)
        prob = mdl.predict_proba(X_te)[:, 1]
        pred_raw = (prob >= thr_raw).astype(int)
        pred_post = postprocess(prob, thr_post, **post)

        row = {"feature_set": fs, "model": m, "strategy": strat, "n_features": len(cols),
               "thr_raw": thr_raw, "thr_post": thr_post}
        row.update({f"raw_{k}": v for k, v in second_metrics(y_te, pred_raw, prob).items()})
        row.update({f"raw_{k}": v for k, v in event_metrics(y_te, pred_raw, cfg["event_iou"]).items()})
        row.update({f"post_{k}": v for k, v in second_metrics(y_te, pred_post).items()})
        row.update({f"post_{k}": v for k, v in event_metrics(y_te, pred_post, cfg["event_iou"]).items()})
        row["fit_s"] = round(time.time() - t0, 1)
        rows.append(row)
        fitted[(fs, m, strat)] = (mdl, prob, pred_post, thr_post)
        log.info("%-11s %-6s %-10s AUPRC %.3f | F1 raw %.3f post %.3f | event F1 post %.3f (%.0fs)",
                 fs, m, strat, row["raw_auprc"], row["raw_f1"], row["post_f1"],
                 row["post_ev_f1"], row["fit_s"])
        pd.DataFrame(rows).to_csv(res_dir / "benchmark_quick.csv", index=False)

    table = pd.DataFrame(rows)

    # ------------------------------------------------------------------ best model analysis
    # Chosen by out-of-sample AUPRC among the context runs (only one test night: indicative).
    best = table[table.feature_set == "context"].sort_values("raw_auprc").iloc[-1]
    key = (best.feature_set, best.model, best.strategy)
    mdl, prob, pred_post, thr_post = fitted[key]
    log.info("best context model: %s", key)

    cols = feature_sets["context"]
    by_type = {"1 s (no context)": base, "stage": stage}
    for w in cfg["windows"]:
        for kind in ("past", "fut", "con"):
            by_type[f"{kind}{w}"] = [c for c in ctx if c.endswith(f"__{kind}{w}")]
    families = list(cfg["bands"]) + ["centroid", "sef95", "fast_slow", "EMG"]
    by_family = {f: [c for c in base + ctx if f"_{f}_" in c or c.split("__")[0].endswith(f"_{f}")
                     or (f == "EMG" and c.startswith("EMG"))] for f in families}
    ref, imp_type = grouped_permutation_importance(mdl, test[cols], y_te, by_type, 3, cfg["seed"])
    _, imp_family = grouped_permutation_importance(mdl, test[cols], y_te, by_family, 3, cfg["seed"])
    imp = pd.concat([pd.Series(imp_type, name="auprc_drop").to_frame().assign(grouping="window/type"),
                     pd.Series(imp_family, name="auprc_drop").to_frame().assign(grouping="feature family")])
    imp.index.name = "group"
    imp.to_csv(res_dir / "importance_quick.csv")
    log.info("permutation importance (AUPRC %.3f):\n%s", ref, imp.round(4).to_string())

    # ------------------------------------------------------------------ plot
    win = 300
    dense = np.convolve(y_te, np.ones(win), mode="valid").argmax()
    plot_probability(prob, y_te, pred_post, thr_post, int(dense), win,
                     f"{key[1]} / {key[2]} on record {cfg['test_records'][0]} "
                     f"(trained on record {cfg['train_records'][0]})",
                     res_dir / "probability_quick.png")
    log.info("done -> %s", res_dir)
    return table


if __name__ == "__main__":
    import argparse
    argparse.ArgumentParser(description="First benchmark: train on night 0, test on night 8 "
                            "(about 3 h; overwrites results/benchmarks/).").parse_args()
    main()
