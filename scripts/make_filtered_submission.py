"""Submission = XGBoost variant A + false-alarm filter (best configuration of run_event_filter.py:
logistic regression, all stages, no augmentation).

1. Filter training set: the candidate events of the 10 labelled nights (from the
   leave-one-night-out XGBoost predictions), label = false alarm (overlaps no true arousal).
2. Cut-off: chosen by leave-one-night-out over the 10 nights (filter trained on 9 nights,
   scores on the 10th), maximising the pooled per-second F1. Also reports that CV F1.
3. Filter fitted on all 10 nights, applied to the candidate events of the test nights
   (XGBoost predictions of results/submissions/submission_xgb_selected_A_freqshift_probs.pkl).

--no-emg: same filter without the EMG event features (more robust to nights with a weak EMG).

Output: results/submissions/submission_xgb_A_filtered[_noemg].csv (sample.csv order),
        results/event_filter/filtered_test_candidates[_noemg].csv
NOTE: on the Kaggle leaderboard these filtered submissions scored clearly WORSE than the
unfiltered XGBoost (the filter does not transfer to the test subjects). Kept for the record.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root: makes `arousal` importable

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from arousal.config import CONFIG
from arousal.evaluate import to_events
from run_event_filter import (best_cut, candidate_table, dist_to_change, f1_after, make,
                              night_counts, night_signals, since_wake, build)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("filtered_sub")
MODEL = "logreg"
ID_FACTOR = 100_000
EXCLUDE = ("record", "source", "start", "stop", "label_fa", "n_true", "n_false", "stage_main")


def main(no_emg=False):
    res = Path(CONFIG["submissions_dir"])
    fdir = Path(CONFIG["filter_dir"])
    nights, cands = build(CONFIG["post"])
    base = cands[cands.source == "base"].reset_index(drop=True)
    feats = [c for c in base.columns if c not in EXCLUDE]
    if no_emg:                       # robust variant: EMG response differs a lot between nights
        feats = [f for f in feats if not f.startswith("emg")]
    tag = "_noemg" if no_emg else ""
    records = sorted(nights)

    # cut-off by leave-one-night-out on the 10 labelled nights
    scores = np.zeros(len(base))
    for k in records:
        tr, te = base.record != k, base.record == k
        scores[te.to_numpy()] = make(MODEL).fit(base.loc[tr, feats], base.loc[tr, "label_fa"]) \
                                           .predict_proba(base.loc[te, feats])[:, 1]
    counts = night_counts(nights, records)
    cut = best_cut(scores, base, counts)
    log.info("cut-off P(false alarm) >= %.2f | pooled CV F1 %.4f -> %.4f (cut chosen on the same "
             "nights, slightly optimistic; nested estimates: 0.775 all features, 0.772 without EMG)", cut,
             f1_after(counts, base.iloc[:0]), f1_after(counts, base[scores >= cut]))

    final = make(MODEL).fit(base[feats], base.label_fa)

    # test nights
    test = pd.read_pickle(res / "submission_xgb_selected_A_freqshift_probs.pkl")
    test["record"] = test.identifier // ID_FACTOR
    frames, removed_rows = [], []
    for r, g in test.groupby("record"):
        g = g.sort_values("identifier")
        prob, pred = g.prob.to_numpy().astype(float), g.target.to_numpy().astype(np.int8)
        sig, stage = night_signals(r)
        assert len(stage) == len(g), f"test night {r}: length mismatch"
        dummy_y = np.zeros(len(g), dtype=np.int8)                # no labels: label columns unused
        tc = pd.DataFrame(candidate_table(r, prob, pred, dummy_y, sig, stage, dist_to_change(stage),
                                          since_wake(stage), "test"))
        new = pred.copy()
        if len(tc):
            tc["p_fa"] = final.predict_proba(tc[feats])[:, 1]
            tc["removed"] = tc.p_fa >= cut
            for s, e in tc.loc[tc.removed, ["start", "stop"]].to_numpy():
                new[s:e] = 0
            removed_rows.append(tc[["record", "start", "stop", "dur", "p_max", "stage_main",
                                    "p_fa", "removed"]])
            log.info("test night %d: %d candidates, %d removed, predicted rate %.4f -> %.4f",
                     r, len(tc), tc.removed.sum(), pred.mean(), new.mean())
        frames.append(pd.DataFrame({"identifier": g.identifier.to_numpy(), "target": new}))
        assert len(to_events(new)) == len(tc) - (tc.removed.sum() if len(tc) else 0)

    pd.concat(removed_rows).to_csv(fdir / f"filtered_test_candidates{tag}.csv", index=False)
    sample = pd.read_csv(Path(CONFIG["data_dir"]) / "sample.csv")
    sub = sample[["identifier"]].merge(pd.concat(frames), on="identifier", how="left")
    assert len(sub) == len(sample) and sub.target.notna().all()
    sub["target"] = sub.target.astype(int)
    sub.to_csv(res / f"submission_xgb_A_filtered{tag}.csv", index=False)
    log.info("written submission_xgb_A_filtered%s.csv: %d rows, predicted rate %.4f "
             "(unfiltered %.4f)", tag, len(sub), sub.target.mean(), test.target.mean())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-emg", action="store_true", help="filter without the EMG event features")
    main(ap.parse_args().no_emg)
