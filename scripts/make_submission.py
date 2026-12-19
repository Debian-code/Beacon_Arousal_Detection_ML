"""Final model + submission file for the competition test nights.

1. Threshold: chosen on the leave-one-night-out predictions of run_scaled.py
   (results/lono/scaled_lono_predictions<_tag>.pkl), to maximise the pooled per-second F1 after
   post-processing over all labelled nights (= the competition metric).
2. Model: XGBoost (scale_pos_weight) on the selected features, trained on ALL labelled nights.
3. Test nights (no target file): Wake gate + post-processing per night, written in the
   order of sample.csv (identifier = record * 100000 + second).

Output: results/submissions/submission_xgb_selected<_tag>.csv (+ _probs.pkl with the test
probabilities). Nothing is submitted: uploading to Kaggle is done by hand.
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
from arousal.evaluate import postprocess, second_metrics
from arousal.keepawake import keep_awake
from arousal.models import make_model
from run_scaled import MODEL, STRATEGY, gate, labelled_records, post_per_night, selected_table

warnings.filterwarnings("ignore", category=UserWarning)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("submission")
ID_FACTOR = 100_000


def main(cfg=CONFIG, tag: str = ""):
    keep_awake()
    lono, d = Path(cfg["lono_dir"]), Path(cfg["data_dir"])
    res = Path(cfg["submissions_dir"]); res.mkdir(parents=True, exist_ok=True)
    suffix = f"_{tag}" if tag else ""
    name = f"submission_xgb_selected{suffix}"
    train_recs = labelled_records(cfg)
    test_recs = sorted(int(p.stem.split("_")[1]) for p in d.glob("signal_*.npy")
                       if int(p.stem.split("_")[1]) not in train_recs)
    log.info("train nights %s | test nights %s | families %s", train_recs, test_recs,
             cfg["selection"]["families"])

    # 1. threshold from the cross-validation predictions of the SAME feature set
    oof = pd.read_pickle(lono / f"scaled_lono_predictions{suffix}.pkl")
    assert sorted(oof.record.unique()) == train_recs, "rerun run_scaled.py on all labelled nights"
    grid = np.linspace(0.02, 0.98, 49)
    f1s = [second_metrics(oof.target, post_per_night(oof.prob.to_numpy(), oof, t, cfg))["f1"]
           for t in grid]
    thr = float(grid[int(np.argmax(f1s))])
    log.info("threshold %.2f -> pooled CV F1 %.3f", thr, max(f1s))

    # 2. final model on all labelled nights
    df, cols = selected_table(train_recs + test_recs, cfg)
    train = df[df.record.isin(train_recs)]
    y = train.target.to_numpy()
    mdl = make_model(MODEL, STRATEGY, (y == 0).sum() / y.sum(), cfg["seed"]).fit(train[cols], y)

    # 3. predict the test nights
    out = []
    for r in test_recs:
        t = df[df.record == r].reset_index(drop=True)
        prob = gate(mdl.predict_proba(t[cols])[:, 1], t)
        pred = postprocess(prob, thr, **cfg["post"])
        out.append(pd.DataFrame({"identifier": r * ID_FACTOR + t.second, "target": pred,
                                 "prob": prob}))
        log.info("night %d: %.1f h, predicted arousal rate %.3f, %d events", r, len(t) / 3600,
                 pred.mean(), int((np.diff(pred, prepend=0) == 1).sum()))
    pred_df = pd.concat(out, ignore_index=True)
    pred_df.to_pickle(res / f"{name}_probs.pkl")

    sample = pd.read_csv(d / "sample.csv")
    sub = sample[["identifier"]].merge(pred_df[["identifier", "target"]], on="identifier", how="left")
    assert sub.target.notna().all(), "some identifiers of sample.csv have no prediction"
    sub["target"] = sub.target.astype(int)
    sub.to_csv(res / f"{name}.csv", index=False)
    log.info("submission written: %d rows, predicted arousal rate %.3f -> %s", len(sub),
             sub.target.mean(), res / f"{name}.csv")


if __name__ == "__main__":
    import argparse
    import copy
    ap = argparse.ArgumentParser()
    ap.add_argument("--families", nargs="+", default=None,
                    help="feature families, must match the run_scaled.py run given by --tag")
    ap.add_argument("--tag", default="", help="tag of the run_scaled.py run to use")
    args = ap.parse_args()
    cfg = copy.deepcopy(CONFIG)
    if args.families:
        cfg["selection"]["families"] = args.families
    main(cfg, args.tag)
