"""Shared experiment helpers: build the feature table, define feature sets, run one
model configuration (out-of-fold threshold tuning on the training night, scoring on the
test night, with and without the Wake gate)."""
import logging
import time

import numpy as np
import pandas as pd

from .context import add_context, zscore_per_record
from .evaluate import (best_threshold_post, best_threshold_pr, event_metrics,
                       postprocess, second_metrics)
from .features import base_columns, record_features
from .models import make_model

log = logging.getLogger(__name__)
WAKE_COL = "stage_wake"


def build_tables(records: list[int], cfg: dict):
    """Feature table with context columns, raw and z-scored per recording."""
    df = pd.concat([record_features(r, cfg) for r in records], ignore_index=True)
    base = base_columns(df)
    df = add_context(df, base, cfg["windows"], cfg["baseline_s"]).reset_index(drop=True)
    cols = {
        "base": base,
        "ctx": [c for c in df.columns if "__" in c],
        "stage": [c for c in df.columns if c.startswith("stage_")],
        "stats": [c for c in df.columns if c.startswith("stat_")],
    }
    df_z = zscore_per_record(df, cols["base"] + cols["ctx"] + cols["stats"])
    return df, df_z, cols


def _family_of(col: str, families) -> bool:
    root = col.split("__")[0]
    return any((f == "EMG" and root.startswith("EMG")) or f"_{f}_" in root + "_" for f in families)


def _window_of(col: str) -> int | None:
    if "__" not in col:
        return None
    return int("".join(ch for ch in col.split("__")[1] if ch.isdigit()))


def feature_sets(cols: dict, cfg: dict) -> dict:
    base, ctx, stage, stats = cols["base"], cols["ctx"], cols["stage"], cols["stats"]
    sel = cfg["selection"]
    ctx_3_10 = [c for c in ctx if _window_of(c) in sel["windows"]]
    sel_base = [c for c in base if _family_of(c, sel["families"])]
    sel_ctx = [c for c in ctx_3_10 if _family_of(c, sel["families"])]
    return {
        "stats_1s": stats,
        "spectral_1s": base + stage,
        "spectral_1s_nostage": base,
        "context": base + ctx + stage,
        "context_nostage": base + ctx,
        "context_3_10": base + ctx_3_10 + stage,
        "selected": sel_base + sel_ctx + stage,
    }


def inner_splits(n: int, k: int, gap: int):
    """Contiguous blocks of one night; training rows within `gap` s of the block are dropped."""
    edges = np.linspace(0, n, k + 1).astype(int)
    idx = np.arange(n)
    for a, b in zip(edges[:-1], edges[1:]):
        yield idx[(idx < a - gap) | (idx >= b + gap)], idx[a:b]


def _score(prefix: str, y, prob, thr_raw, thr_post, cfg) -> dict:
    post = postprocess(prob, thr_post, **cfg["post"])
    out = {f"{prefix}auprc": second_metrics(y, prob >= thr_raw, prob)["auprc"],
           f"{prefix}roc_auc": second_metrics(y, prob >= thr_raw, prob)["roc_auc"],
           f"{prefix}raw_f1": second_metrics(y, prob >= thr_raw)["f1"]}
    m = second_metrics(y, post)
    out.update({f"{prefix}post_precision": m["precision"], f"{prefix}post_recall": m["recall"],
                f"{prefix}post_f1": m["f1"]})
    e = event_metrics(y, post, cfg["event_iou"])
    out.update({f"{prefix}ev_precision": e["ev_precision"], f"{prefix}ev_recall": e["ev_recall"],
                f"{prefix}ev_f1": e["ev_f1"]})
    return out


def run_config(train: pd.DataFrame, test: pd.DataFrame, cols: list[str], model: str,
               strategy: str, cfg: dict, tag: dict):
    """Fit on `train` (thresholds from out-of-fold predictions), score on `test`."""
    t0 = time.time()
    y_tr, y_te = train.target.to_numpy(), test.target.to_numpy()
    X_tr, X_te = train[cols], test[cols]
    wake_tr = train[WAKE_COL].to_numpy() > 0.5
    wake_te = test[WAKE_COL].to_numpy() > 0.5
    pos_weight = (y_tr == 0).sum() / y_tr.sum()

    oof = np.zeros(len(train))
    for tr, va in inner_splits(len(train), cfg["inner_blocks"], cfg["inner_gap_s"]):
        mdl = make_model(model, strategy, pos_weight, cfg["seed"]).fit(X_tr.iloc[tr], y_tr[tr])
        oof[va] = mdl.predict_proba(X_tr.iloc[va])[:, 1]
    mdl = make_model(model, strategy, pos_weight, cfg["seed"]).fit(X_tr, y_tr)
    prob = mdl.predict_proba(X_te)[:, 1]

    row = dict(tag, model=model, strategy=strategy, n_features=len(cols))
    thr_raw, thr_post = best_threshold_pr(y_tr, oof), best_threshold_post(y_tr, oof, cfg["post"])
    row.update(_score("", y_te, prob, thr_raw, thr_post, cfg))
    if cfg.get("wake_gate"):
        oof_g, prob_g = np.where(wake_tr, 0.0, oof), np.where(wake_te, 0.0, prob)
        thr_raw_g = best_threshold_pr(y_tr, oof_g)
        thr_post_g = best_threshold_post(y_tr, oof_g, cfg["post"])
        row.update(_score("gate_", y_te, prob_g, thr_raw_g, thr_post_g, cfg))
    row["fit_s"] = round(time.time() - t0, 1)
    log.info("%s | %-19s %-6s %-10s n=%4d | AUPRC %.3f F1post %.3f evF1 %.3f | gated: AUPRC %.3f "
             "F1post %.3f evF1 %.3f (%.0fs)", tag.get("direction", ""), tag.get("feature_set", ""),
             model, strategy, len(cols), row["auprc"], row["post_f1"], row["ev_f1"],
             row.get("gate_auprc", np.nan), row.get("gate_post_f1", np.nan),
             row.get("gate_ev_f1", np.nan), row["fit_s"])
    return row, mdl, prob
