"""Blend the U-Net (Kaggle) and XGBoost (local) probabilities, evaluate, and build a submission.

Inputs
  models/unet/unet_probs.npz                      from the Kaggle notebook (Output panel):
                                                  oof_<r> (out-of-fold, nights 0-9), test_<r> (nights 10-14)
  results/lono/scaled_lono_predictions_A_freqshift.pkl XGBoost variant A, leave-one-night-out probabilities
                                                  (--xgb-tag picks another XGBoost run)
  results/submissions/submission_xgb_selected_A_freqshift_probs.pkl  XGBoost variant A, test probabilities

Blend: p = w * p_unet + (1 - w) * p_xgb (both already Wake-gated), then post-processing.
Evaluation is NESTED: for each night, the weight w and the threshold are chosen on the 9
other nights only, then applied to that night; the pooled F1 over the 10 nights is reported.
The final weight and threshold (chosen on all 10 nights) build the submission.

Full U-Net models (--unet-full unet_full_probs.npz, from the notebook's "full" mode, trained on all
10 nights): they have no threshold of their own, so each seed's test probabilities are put on the
scale of the cross-validation ensemble by QUANTILE MAPPING over the test seconds (pooled over the
test nights, Wake excluded): same ranking as the full model, same distribution as the ensemble the
weight and threshold were tuned for. The seeds are averaged, then mixed with the fold ensemble:
test U-Net = full_weight * full + (1 - full_weight) * ensemble.

Output: results/blend/blend_report.csv, results/submissions/submission_blend_unet_xgb.csv
(this blend scored 0.815 on the public leaderboard, our best submission)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root: makes `arousal` importable

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score

from arousal.config import CONFIG
from arousal.evaluate import postprocess

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("blend")
WEIGHTS = np.round(np.linspace(0.0, 1.0, 11), 2)          # 0 = XGBoost only, 1 = U-Net only
THRESHOLDS = np.linspace(0.02, 0.98, 49)
ID_FACTOR = 100_000


def fast_f1(y, pred):
    tp = np.count_nonzero(pred & (y == 1))
    fp = np.count_nonzero(pred) - tp
    fn = np.count_nonzero(y == 1) - tp
    return 2 * tp / max(2 * tp + fp + fn, 1)


def choose(nights, post, weights=WEIGHTS):
    """Weight and threshold maximising the pooled post-processed F1 over `nights`.
    The median smoothing does not depend on the threshold: computed once per weight."""
    y = np.concatenate([n["y"] for n in nights])
    rest = {k: v for k, v in post.items() if k != "median_s"}
    best = (-1.0, None, None)
    for w in weights:
        smooth = [median_filter(w * n["unet"] + (1 - w) * n["xgb"], size=post["median_s"], mode="nearest")
                  for n in nights]
        for t in THRESHOLDS:
            pred = np.concatenate([postprocess(s, t, median_s=1, **rest) for s in smooth]).astype(bool)
            f = fast_f1(y, pred)
            if f > best[0]:
                best = (f, float(w), float(t))
    return best


def quantile_map(src, ref):
    """Values of `src` mapped onto the distribution of `ref` (same ranks). Zeros (Wake) stay 0."""
    out = np.zeros_like(src, dtype=np.float64)
    m = src > 0
    s_sorted, r_sorted = np.sort(src[m]), np.sort(ref[ref > 0])
    q = (np.searchsorted(s_sorted, src[m], side="right") - 0.5) / len(s_sorted)
    out[m] = np.quantile(r_sorted, np.clip(q, 0, 1))
    return out


def full_unet_test(full_path, unet, test_records, full_weight):
    """{record: test U-Net probabilities} mixing the calibrated full models and the fold ensemble."""
    full = np.load(full_path)
    ens = {r: unet[f"test_{r}"].astype(np.float64) for r in test_records}
    seeds = sorted({k.split("_seed")[1] for k in full.files})
    cut = np.cumsum([len(ens[r]) for r in test_records])[:-1]
    ref = np.concatenate([ens[r] for r in test_records])
    mapped = []
    for sd in seeds:
        src = np.concatenate([full[f"test_{r}_seed{sd}"].astype(np.float64) for r in test_records])
        if len(src) != len(ref):
            raise ValueError("full-model and ensemble test lengths differ")
        mapped.append(quantile_map(src, ref))
        log.info("full model seed %s: rank correlation with the fold ensemble %.3f", sd,
                 pd.Series(src[ref > 0]).corr(pd.Series(ref[ref > 0]), method="spearman"))
    full_mean = np.split(np.mean(mapped, axis=0), cut)
    return {r: full_weight * f + (1 - full_weight) * ens[r] for r, f in zip(test_records, full_mean)}


def main(unet_path, xgb_tag="A_freqshift", full_path=None, full_weight=0.5):
    post = CONFIG["post"]
    lono, sub_dir, bdir = (Path(CONFIG[k]) for k in ("lono_dir", "submissions_dir", "blend_dir"))
    bdir.mkdir(parents=True, exist_ok=True)
    unet = np.load(unet_path)
    xgb_oof = pd.read_pickle(lono / f"scaled_lono_predictions_{xgb_tag}.pkl")
    sfx = "" if xgb_tag == "A_freqshift" else f"_{xgb_tag}"
    nights = []
    for r, g in xgb_oof.groupby("record"):
        g = g.sort_values("second")
        key = f"oof_{r}"
        if key not in unet:
            raise KeyError(f"{key} missing from {unet_path}")
        u = unet[key]
        if len(u) != len(g):
            raise ValueError(f"night {r}: {len(u)} U-Net seconds vs {len(g)} XGBoost seconds")
        nights.append(dict(r=r, y=g.target.to_numpy(), xgb=g.prob.to_numpy(), unet=u.astype(np.float64)))
    log.info("nights: %s", [n["r"] for n in nights])

    # nested evaluation: w and threshold from the 9 other nights, applied to the held-out night
    rows, preds = [], {}
    for k, n in enumerate(nights):
        f_in, w, t = choose([m for j, m in enumerate(nights) if j != k], post)
        p = w * n["unet"] + (1 - w) * n["xgb"]
        preds[n["r"]] = postprocess(p, t, **post)
        rows.append(dict(night=n["r"], w_unet=w, thr=t, auprc=average_precision_score(n["y"], p),
                         precision=precision_score(n["y"], preds[n["r"]], zero_division=0),
                         recall=recall_score(n["y"], preds[n["r"]], zero_division=0),
                         f1=f1_score(n["y"], preds[n["r"]], zero_division=0)))
        log.info("night %d: w_unet %.1f thr %.2f -> F1 %.3f", n["r"], w, t, rows[-1]["f1"])
    y_all = np.concatenate([n["y"] for n in nights])
    p_all = np.concatenate([preds[n["r"]] for n in nights])
    nested = f1_score(y_all, p_all)

    # references (same nested protocol, weight fixed at 0 or 1)
    ref = {}
    for name, ws in (("XGBoost only", [0.0]), ("U-Net only", [1.0])):
        pr = []
        for k, n in enumerate(nights):
            _, w, t = choose([m for j, m in enumerate(nights) if j != k], post, ws)
            pr.append(postprocess(w * n["unet"] + (1 - w) * n["xgb"], t, **post))
        ref[name] = f1_score(y_all, np.concatenate(pr))
    report = pd.DataFrame(rows)
    report.to_csv(bdir / f"blend_report{sfx}.csv", index=False)
    print(report.round(3).to_string(index=False))
    print(f"\npooled F1, nested evaluation: XGBoost only {ref['XGBoost only']:.3f} | "
          f"U-Net only {ref['U-Net only']:.3f} | blend {nested:.3f}")

    # final weight / threshold on all nights -> submission
    f_all, w, t = choose(nights, post)
    log.info("final blend: w_unet %.1f, threshold %.2f (pooled F1 on all nights %.3f, optimistic)", w, t, f_all)
    test_file = sub_dir / f"submission_xgb_selected_{xgb_tag}_probs.pkl"
    if not test_file.exists():
        log.info("no XGBoost test probabilities (%s): evaluation only, no submission", test_file.name)
        return
    xgb_test = pd.read_pickle(test_file)
    xgb_test["record"] = xgb_test.identifier // ID_FACTOR
    test_recs = sorted(xgb_test.record.unique())
    if full_path:
        unet_test = full_unet_test(full_path, unet, test_recs, full_weight)
        sfx += f"_full{full_weight:g}"
    else:
        unet_test = {r: unet[f"test_{r}"].astype(np.float64) for r in test_recs}
    frames = []
    for r, g in xgb_test.groupby("record"):
        g = g.sort_values("identifier")
        u = unet_test[r]
        if len(u) != len(g):
            raise ValueError(f"test night {r}: {len(u)} U-Net seconds vs {len(g)} XGBoost seconds")
        pred = postprocess(w * u + (1 - w) * g.prob.to_numpy(), t, **post)
        frames.append(pd.DataFrame({"identifier": g.identifier.to_numpy(), "target": pred}))
    sample = pd.read_csv(Path(CONFIG["data_dir"]) / "sample.csv")
    sub = sample[["identifier"]].merge(pd.concat(frames), on="identifier", how="left")
    assert sub.target.notna().all(), "some identifiers of sample.csv have no prediction"
    sub["target"] = sub.target.astype(int)
    sub.to_csv(sub_dir / f"submission_blend_unet_xgb{sfx}.csv", index=False)
    log.info("submission written: %d rows, predicted arousal rate %.3f", len(sub), sub.target.mean())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    unet_dir = Path(CONFIG["models_dir"]) / "unet"
    ap.add_argument("--unet", default=str(unet_dir / "unet_probs.npz"))
    ap.add_argument("--xgb-tag", default="A_freqshift",
                    help="XGBoost run: scaled_lono_predictions_<tag>.pkl and "
                         "submission_xgb_selected_<tag>_probs.pkl")
    ap.add_argument("--unet-full", default=None,  # e.g. models/unet/unet_full_probs.npz
                    help="unet_full_probs.npz from the notebook's full mode (models on all nights)")
    ap.add_argument("--full-weight", type=float, default=0.5,
                    help="share of the full models in the test U-Net (rest: fold ensemble)")
    a = ap.parse_args()
    main(a.unet, a.xgb_tag, a.unet_full, a.full_weight)
