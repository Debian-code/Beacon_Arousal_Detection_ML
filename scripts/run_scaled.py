"""Best model so far on every labelled night available, with leave-one-night-out CV.

Model: XGBoost (scale_pos_weight) on the selected features (beta + EMG + stage, 3 and 10 s
context windows), per-night z-scoring, Wake gate, post-processing.
Outer loop: each night is tested once by a model trained on all the other nights.
Inner loop: the thresholds are tuned on leave-one-night-out predictions of the training
nights only (the test night is never used for any choice).

Optional N2 false-alarm penalty (--n2-weight-mode, --n2-weight W): extra loss weight W on
  n2neg   : every non-arousal second in N2
  hardneg : the non-arousal N2 seconds inside FALSE-ALARM events (predicted events overlapping no
            arousal) of an unweighted inner leave-one-night-out run on the training nights.
  The threshold is then tuned on inner predictions of the weighted model. Default: no penalty.

Outputs: results/lono/scaled_lono_nights.csv (one row per test night + pooled row),
         results/lono/scaled_lono_predictions.pkl (probabilities and predictions per second).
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
                              postprocess, second_metrics, to_events)
from arousal.extra import extra_features
from arousal.features import base_columns, record_features
from arousal.models import make_model

warnings.filterwarnings("ignore", category=UserWarning)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("scaled")
MODEL, STRATEGY = "xgb", "weight"


def labelled_records(cfg) -> list[int]:
    d = Path(cfg["data_dir"])
    return sorted(int(p.stem.split("_")[1]) for p in d.glob("target_*.npy")
                  if (d / f"signal_{p.stem.split('_')[1]}.npy").exists())


def selected_table(records, cfg):
    """Per-second table with only the selected columns (context computed only for them)."""
    sel = cfg["selection"]
    fams = sel["families"]
    frames = []
    for r in records:
        df = record_features(r, cfg)
        if any(f in fams for f in ("HR", "EOG")):        # heart rate / eye-movement features
            ex = extra_features(r, cfg)
            assert len(ex) == len(df), f"record {r}: extra features length mismatch"
            df = pd.concat([df.reset_index(drop=True), ex.drop(columns="second")], axis=1)
        # a family matches a column that starts with it (EMG_, HR_, EOG_) or contains _family_
        base = [c for c in base_columns(df)
                if any(c.startswith(f) or f"_{f}_" in c + "_" for f in fams)]
        stage = [c for c in df.columns if c.startswith("stage_")]
        frames.append(df[["record", "second", "target"] + base + stage])
    df = pd.concat(frames, ignore_index=True)
    df = add_context(df, base, sel["windows"], cfg["baseline_s"]).reset_index(drop=True)
    ctx = [c for c in df.columns if "__" in c]
    df = zscore_per_record(df, base + ctx)
    return df, base + ctx + stage


def lono_oof(df, cols, records, cfg, weights=None):
    """Leave-one-night-out out-of-fold probabilities on `records`.
    With many nights, nights are grouped into `inner_group_folds` folds (fewer fits).
    weights: optional per-row loss weights (aligned with df)."""
    oof = np.zeros(len(df))
    k = min(cfg.get("inner_group_folds", len(records)), len(records))
    folds = [records[i::k] for i in range(k)]
    for fold in folds:
        tr, va = ~df.record.isin(fold), df.record.isin(fold)
        y = df.target[tr].to_numpy()
        mdl = make_model(MODEL, STRATEGY, (y == 0).sum() / y.sum(), cfg["seed"])
        fit_kw = {} if weights is None else {"clf__sample_weight": weights[tr.to_numpy()]}
        mdl.fit(df.loc[tr, cols], y, **fit_kw)
        oof[va.to_numpy()] = mdl.predict_proba(df.loc[va, cols])[:, 1]
    return oof


def false_alarm_mask(df, pred):
    """True on seconds inside predicted events that overlap no true arousal (per night)."""
    mask = np.zeros(len(df), dtype=bool)
    y = df.target.to_numpy()
    for r in df.record.unique():
        idx = np.flatnonzero((df.record == r).to_numpy())
        for s, e in to_events(pred[idx]):
            if not (y[idx[s:e]] == 1).any():
                mask[idx[s:e]] = True
    return mask


def n2_weights(df, cfg, hard=None):
    """Per-row loss weights: W on non-arousal N2 seconds (all of them, or only `hard` ones)."""
    mode, w = cfg.get("n2_weight_mode", "none"), cfg.get("n2_weight", 1.0)
    weights = np.ones(len(df))
    if mode == "none":
        return None
    neg_n2 = (df.target.to_numpy() == 0) & (df.stage_N2.to_numpy() > 0.5)
    if mode == "hardneg":
        neg_n2 &= hard
    weights[neg_n2] = w
    return weights


def tune_post(oof, train, cfg):
    y = train.target.to_numpy()
    grid = np.linspace(0.02, 0.98, 49)
    f1s = [second_metrics(y, post_per_night(oof, train, t, cfg))["f1"] for t in grid]
    return float(grid[int(np.argmax(f1s))])


def gate(prob, df):
    return np.where(df["stage_wake"].to_numpy() > 0.5, 0.0, prob)


def post_per_night(prob, df, thr, cfg):
    out = np.zeros(len(df), dtype=np.int8)
    for r in df.record.unique():
        m = (df.record == r).to_numpy()
        out[m] = postprocess(prob[m], thr, **cfg["post"])
    return out


def main(cfg=CONFIG, tag: str = ""):
    keep_awake()
    np.random.seed(cfg["seed"])
    res = Path(cfg["lono_dir"]); res.mkdir(parents=True, exist_ok=True)
    suffix = f"_{tag}" if tag else ""
    records = labelled_records(cfg)
    log.info("labelled nights: %s | families %s | windows %s", records,
             cfg["selection"]["families"], cfg["selection"]["windows"])
    df, cols = selected_table(records, cfg)
    log.info("%d seconds, %d features, arousal rate %.3f", len(df), len(cols), df.target.mean())

    preds = []
    for test_r in records:
        t0 = time.time()
        train_recs = [r for r in records if r != test_r]
        train = df[df.record.isin(train_recs)].reset_index(drop=True)
        test = df[df.record == test_r].reset_index(drop=True)
        y_tr = train.target.to_numpy()

        mode = cfg.get("n2_weight_mode", "none")
        hard = None
        if mode == "hardneg":       # false alarms of an unweighted inner run (training nights only)
            oof0 = gate(lono_oof(train, cols, train_recs, cfg), train)
            hard = false_alarm_mask(train, post_per_night(oof0, train, tune_post(oof0, train, cfg), cfg))
            log.info("   hard negatives: %d N2 false-alarm seconds weighted x%g",
                     int((hard & (train.stage_N2.to_numpy() > 0.5)).sum()), cfg["n2_weight"])
        weights = n2_weights(train, cfg, hard)

        oof = gate(lono_oof(train, cols, train_recs, cfg, weights), train)  # inner LONO
        thr_raw = best_threshold_pr(y_tr, oof)
        # post-processing threshold: maximise pooled F1 over the training nights
        thr_post = tune_post(oof, train, cfg)

        mdl = make_model(MODEL, STRATEGY, (y_tr == 0).sum() / y_tr.sum(), cfg["seed"])
        mdl.fit(train[cols], y_tr, **({} if weights is None else {"clf__sample_weight": weights}))
        prob = gate(mdl.predict_proba(test[cols])[:, 1], test)
        preds.append(pd.DataFrame({
            "record": test_r, "second": test.second, "target": test.target, "prob": prob,
            "pred_raw": (prob >= thr_raw).astype(np.int8),
            "pred_post": postprocess(prob, thr_post, **cfg["post"]),
            "thr_raw": thr_raw, "thr_post": thr_post}))
        p = preds[-1]
        m = second_metrics(p.target, p.pred_post, p.prob)
        log.info("test night %d (trained on %s): AUPRC %.3f | post P %.3f R %.3f F1 %.3f | "
                 "thr %.2f (%.0fs)", test_r, train_recs, m["auprc"], m["precision"],
                 m["recall"], m["f1"], thr_post, time.time() - t0)

    allp = pd.concat(preds, ignore_index=True)
    allp.to_pickle(res / f"scaled_lono_predictions{suffix}.pkl")

    rows = []
    for name, g in list(allp.groupby("record")) + [("pooled", allp)]:
        row = {"test_night": name, "seconds": len(g), "arousal_rate": g.target.mean()}
        row.update({f"raw_{k}": v for k, v in second_metrics(g.target, g.pred_raw, g.prob).items()})
        row.update({f"post_{k}": v for k, v in second_metrics(g.target, g.pred_post).items()})
        if name == "pooled":   # event counts summed over nights
            ev = [event_metrics(h.target.to_numpy(), h.pred_post.to_numpy(), cfg["event_iou"])
                  for _, h in g.groupby("record")]
            tp_p = sum(e["ev_precision"] * e["n_pred_events"] for e in ev)
            tp_t = sum(e["ev_recall"] * e["n_true_events"] for e in ev)
            n_p, n_t = sum(e["n_pred_events"] for e in ev), sum(e["n_true_events"] for e in ev)
            pr, rc = tp_p / max(n_p, 1), tp_t / max(n_t, 1)
            row.update({"ev_precision": pr, "ev_recall": rc,
                        "ev_f1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0})
        else:
            e = event_metrics(g.target.to_numpy(), g.pred_post.to_numpy(), cfg["event_iou"])
            row.update({k: e[k] for k in ("ev_precision", "ev_recall", "ev_f1")})
        row["thr_post"] = g.thr_post.iloc[0] if name != "pooled" else np.nan
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(res / f"scaled_lono_nights{suffix}.csv", index=False)
    log.info("results:\n%s", table.round(3).to_string(index=False))


if __name__ == "__main__":
    import argparse
    import copy
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="+", default=None,
                    help="feature families, e.g. beta EMG fast_slow alpha_rel sigma_rel")
    ap.add_argument("--tag", default="", help="suffix of the output files (keeps runs apart)")
    ap.add_argument("--n2-weight-mode", choices=["none", "n2neg", "hardneg"], default="none",
                    help="extra loss weight on N2 non-arousal seconds (all, or past false alarms)")
    ap.add_argument("--n2-weight", type=float, default=3.0, help="weight W of those seconds")
    args = ap.parse_args()
    cfg = copy.deepcopy(CONFIG)
    cfg["n2_weight_mode"], cfg["n2_weight"] = args.n2_weight_mode, args.n2_weight
    if args.families:
        cfg["selection"]["families"] = args.families
    main(cfg, args.tag)
