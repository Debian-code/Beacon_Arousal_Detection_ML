"""Second-stage false-alarm filter on top of XGBoost variant A (candidate -> verifier cascade).

Stage 1  XGBoost variant A, leave-one-night-out probabilities (results/lono/scaled_lono_predictions_A_freqshift.pkl),
         Wake-gated and post-processed with each night's nested threshold (column pred_post).
Stage 2  every predicted event is a CANDIDATE. A small classifier sees event-level features
         (duration, probability shape, stage context, neighbouring candidates, EEG/EMG change
         vs the 10 s before) and predicts whether the candidate is a FALSE ALARM
         (= overlaps no true arousal). Candidates judged false alarms are deleted.
         Deleting a candidate that overlaps no arousal only removes wrong seconds; deleting one
         that does overlap removes correct seconds too, so the cut-off is tuned for per-second F1.

Evaluation is nested leave-one-night-out: for the held-out night, the filter is trained on the
candidates of the 9 other nights, and its cut-off is chosen by an inner leave-one-night-out on
those 9 nights (cut-off 'none' allowed, so the filter can decide to do nothing).

Scopes  n2  : only N2 candidates are filtered (and used for training); others pass unchanged.
        all : all candidates.
Augmentation (training nights only): extra candidates obtained by re-running stage-1
        post-processing at lower thresholds (thr - 0.1, thr - 0.2) -> more real borderline events
        and false alarms. The held-out night always uses its normal candidates.

Note: stage-1 probabilities of a training night come from a model that saw the held-out night
(usual stacking compromise); the held-out night's own probabilities never saw it.

Outputs  results/event_filter/: event_filter_summary.csv, event_filter_nights.csv,
         event_filter_candidates.pkl, event_filter_importance.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # project root: makes `arousal` importable

import argparse
import itertools
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from arousal.config import CONFIG
from arousal.evaluate import postprocess, to_events
from arousal.keepawake import keep_awake

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("filter")

EEG = CONFIG["eeg_channels"]
STAGES = ["wake", "N1", "N2", "N3", "REM"]
CAP = 1800                       # cap (s) for distances to the previous/next candidate etc.
CUTS = np.r_[np.linspace(0.3, 0.95, 14), 1.01]      # P(false alarm) >= cut -> delete; 1.01 = keep all
AUG_SHIFTS = (0.1, 0.2)


# ----------------------------------------------------------------------------- per-second signals
def night_signals(r):
    """Per-record z-scored summary signals (one value per second) + stage index."""
    f = pd.read_pickle(Path(CONFIG["cache_dir"]) / f"features_rec{r}.pkl").sort_values("second")
    sig = {}
    for band in ("delta", "theta", "alpha", "sigma", "beta"):
        sig[band] = f[[f"{c}_{band}_logabs" for c in EEG]].mean(axis=1).to_numpy()
    sig["fast_slow"] = f[[f"{c}_fast_slow" for c in EEG]].mean(axis=1).to_numpy()
    sig["emg"] = f["EMG_logrms"].to_numpy()
    sig["eog"] = np.log(f[["stat_EOG1_std", "stat_EOG2_std"]].to_numpy() + 1e-6).mean(axis=1)
    sig["eeg_amp"] = np.log(f[[f"stat_{c}_std" for c in EEG]].to_numpy() + 1e-6).mean(axis=1)
    for k, v in sig.items():
        sig[k] = (v - np.nanmean(v)) / (np.nanstd(v) + 1e-9)
    oh = f[[f"stage_{s}" for s in STAGES]].to_numpy()
    stage = np.where(oh.sum(1) > 0, oh.argmax(1), 5)                  # 5 = unscored
    return sig, stage


def dist_to_change(stage):
    """Seconds to the nearest stage change, for every second."""
    ch = np.flatnonzero(np.diff(stage) != 0) + 1
    if len(ch) == 0:
        return np.full(len(stage), CAP, float)
    idx = np.arange(len(stage))
    pos = np.searchsorted(ch, idx)
    left = np.where(pos > 0, idx - ch[np.maximum(pos - 1, 0)], CAP)
    right = np.where(pos < len(ch), ch[np.minimum(pos, len(ch) - 1)] - idx, CAP)
    return np.minimum(np.minimum(left, right), CAP).astype(float)


def since_wake(stage):
    """Seconds since the last Wake second (capped)."""
    out = np.empty(len(stage))
    last = -CAP
    for i, s in enumerate(stage):
        if s == 0:
            last = i
        out[i] = min(i - last, CAP)
    return out


# ----------------------------------------------------------------------------- candidates
def candidate_table(r, prob, pred, y, sig, stage, dchange, swake, source):
    ev = to_events(pred)
    n = len(prob)
    starts = ev[:, 0]
    rows = []
    for i, (s, e) in enumerate(ev):
        d = e - s
        p = prob[s:e]
        st = np.bincount(stage[s:e], minlength=6) / d
        b0 = max(0, s - 10)
        row = dict(record=r, source=source, start=s, stop=e,
                   label_fa=int(not y[s:e].any()),               # 1 = false alarm
                   n_true=int((y[s:e] == 1).sum()), n_false=int((y[s:e] == 0).sum()),
                   dur=d, p_max=p.max(), p_mean=p.mean(), p_min=p.min(),
                   p_frac90=(p >= 0.9).mean(), p_pre=prob[b0:s].mean() if s > b0 else 0.0,
                   p_post=prob[e:e + 10].mean() if e < n else 0.0,
                   stage_main=int(st.argmax()),
                   **{f"st_{k}": st[j] for j, k in enumerate(STAGES)},
                   sleep_before=np.isin(stage[b0:s], [1, 2, 3, 4]).mean() if s > b0 else 0.0,
                   d_change=dchange[s:e].min(), since_wake=swake[s],
                   gap_prev=min(s - ev[i - 1, 1], CAP) if i > 0 else CAP,
                   gap_next=min(ev[i + 1, 0] - e, CAP) if i + 1 < len(ev) else CAP,
                   n_cand_5min=int(((starts >= s - 300) & (starts <= s + 300)).sum()) - 1,
                   pos=s / n)
        for k, v in sig.items():
            base = v[b0:s].mean() if s > b0 else v[s]
            row[f"{k}_in"] = v[s:e].mean()
            row[f"{k}_max"] = v[s:e].max()
            row[f"{k}_rise"] = v[s:e].mean() - base
            row[f"{k}_after"] = (v[e:e + 10].mean() if e < n else v[e - 1]) - v[s:e].mean()
        rows.append(row)
    return rows


def build(post):
    oof = pd.read_pickle(Path(CONFIG["lono_dir"]) / "scaled_lono_predictions_A_freqshift.pkl")
    nights, cands = {}, []
    for r, g in oof.groupby("record"):
        g = g.sort_values("second")
        y, prob, pred = g.target.to_numpy(), g.prob.to_numpy().astype(float), g.pred_post.to_numpy()
        thr = float(g.thr_post.iloc[0])
        sig, stage = night_signals(r)
        assert len(stage) == len(y), f"night {r}: length mismatch"
        dch, sw = dist_to_change(stage), since_wake(stage)
        nights[r] = dict(y=y, pred=pred)
        cands += candidate_table(r, prob, pred, y, sig, stage, dch, sw, "base")
        for sh in AUG_SHIFTS:
            cands += candidate_table(r, prob, postprocess(prob, thr - sh, **post), y, sig, stage,
                                     dch, sw, f"aug{sh}")
    return nights, pd.DataFrame(cands)


# ----------------------------------------------------------------------------- filter
def make(name, seed=0):
    if name == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced",
                                                                  max_iter=2000))
    if name == "rf":
        return RandomForestClassifier(400, min_samples_leaf=5, max_features="sqrt",
                                      class_weight="balanced", n_jobs=-1, random_state=seed)
    if name == "xgb":
        return XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.6, min_child_weight=3, n_jobs=-1,
                             random_state=seed, verbosity=0)
    raise ValueError(name)


def f1_counts(tp, fp, fn):
    return 2 * tp / max(2 * tp + fp + fn, 1)


def night_counts(nights, rs):
    """Per-second TP/FP/FN of stage 1 on nights rs."""
    tp = fp = fn = 0
    for r in rs:
        y, p = nights[r]["y"], nights[r]["pred"]
        tp += int(((p == 1) & (y == 1)).sum()); fp += int(((p == 1) & (y == 0)).sum())
        fn += int(((p == 0) & (y == 1)).sum())
    return tp, fp, fn


def f1_after(counts, removed):
    """Pooled F1 after deleting the candidates in `removed` (DataFrame of base candidates)."""
    tp, fp, fn = counts
    nt, nf = removed.n_true.sum(), removed.n_false.sum()
    return f1_counts(tp - nt, fp - nf, fn + nt)


def best_cut(scores, cands, counts):
    best = (f1_after(counts, cands.iloc[:0]), 1.01)
    for c in CUTS[:-1]:
        f = f1_after(counts, cands[scores >= c])
        if f > best[0] + 1e-9:
            best = (f, float(c))
    return best[1]


def in_scope(df, scope):
    return df if scope == "all" else df[df.stage_main == 2]


def train_rows(cands, rs, scope, aug):
    src = ["base"] + ([f"aug{s}" for s in AUG_SHIFTS] if aug else [])
    return in_scope(cands[cands.record.isin(rs) & cands.source.isin(src)], scope)


def run(nights, cands, feats, model, scope, aug):
    records = sorted(nights)
    base = cands[cands.source == "base"]
    out = []
    for k in records:
        tr = [r for r in records if r != k]
        # inner LONO on the 9 training nights -> cut-off
        inner_scores, inner_c = [], []
        for j in tr:
            fit = train_rows(cands, [r for r in tr if r != j], scope, aug)
            te = in_scope(base[base.record == j], scope)
            if len(te) == 0:
                continue
            m = make(model).fit(fit[feats], fit.label_fa)
            inner_scores.append(m.predict_proba(te[feats])[:, 1]); inner_c.append(te)
        ic = pd.concat(inner_c)
        cut = best_cut(np.concatenate(inner_scores), ic, night_counts(nights, tr))
        # fit on the 9 nights, filter the held-out night
        fit = train_rows(cands, tr, scope, aug)
        m = make(model).fit(fit[feats], fit.label_fa)
        te = in_scope(base[base.record == k], scope)
        s = m.predict_proba(te[feats])[:, 1] if len(te) else np.array([])
        rem = te[s >= cut]
        counts = night_counts(nights, [k])
        out.append(dict(night=k, cut=cut, n_cand=len(te), n_fa=int(te.label_fa.sum()),
                        removed=len(rem), removed_fa=int(rem.label_fa.sum()),
                        removed_true_s=int(rem.n_true.sum()), removed_false_s=int(rem.n_false.sum()),
                        tp=counts[0], fp=counts[1], fn=counts[2],
                        f1_before=f1_counts(*counts), f1_after=f1_after(counts, rem)))
    df = pd.DataFrame(out)
    tp, fp, fn = df.tp.sum(), df.fp.sum(), df.fn.sum()
    pooled_after = f1_counts(tp - df.removed_true_s.sum(), fp - df.removed_false_s.sum(),
                             fn + df.removed_true_s.sum())
    return df, f1_counts(tp, fp, fn), pooled_after


def main(models, scopes):
    keep_awake()
    post = CONFIG["post"]
    res = Path(CONFIG["filter_dir"]); res.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    nights, cands = build(post)
    cands.to_pickle(res / "event_filter_candidates.pkl")
    feats = [c for c in cands.columns if c not in
             ("record", "source", "start", "stop", "label_fa", "n_true", "n_false", "stage_main")]
    base = cands[cands.source == "base"]
    log.info("candidates: %d base (%d false alarms, %d in N2 of which %d FA), %d augmented; %d features",
             len(base), base.label_fa.sum(), (base.stage_main == 2).sum(),
             base[base.stage_main == 2].label_fa.sum(), (cands.source != "base").sum(), len(feats))

    summary, per_night = [], []
    for scope, model, aug in itertools.product(scopes, models, (False, True)):
        t = time.time()
        df, before, after = run(nights, cands, feats, model, scope, aug)
        tag = f"{scope}|{model}|{'aug' if aug else 'noaug'}"
        summary.append(dict(scope=scope, model=model, aug=aug, f1_before=before, f1_after=after,
                            removed=df.removed.sum(), removed_fa=df.removed_fa.sum(),
                            removed_true_events=(df.removed - df.removed_fa).sum(),
                            fa_total=df.n_fa.sum()))
        per_night.append(df.assign(config=tag))
        log.info("%-22s pooled F1 %.4f -> %.4f | removed %d (%d FA, %d true) | %.0f s", tag, before,
                 after, df.removed.sum(), df.removed_fa.sum(), (df.removed - df.removed_fa).sum(),
                 time.time() - t)
    sm = pd.DataFrame(summary).sort_values("f1_after", ascending=False)
    sm.to_csv(res / "event_filter_summary.csv", index=False)
    pd.concat(per_night).to_csv(res / "event_filter_nights.csv", index=False)
    print(sm.round(4).to_string(index=False))

    # what separates false alarms from true arousals (RF on all base candidates, descriptive only)
    rf = make("rf").fit(base[feats], base.label_fa)
    imp = pd.DataFrame(dict(feature=feats, importance=rf.feature_importances_,
                            median_FA=base[base.label_fa == 1][feats].median().to_numpy(),
                            median_true=base[base.label_fa == 0][feats].median().to_numpy()))
    imp = imp.sort_values("importance", ascending=False)
    imp.to_csv(res / "event_filter_importance.csv", index=False)
    print("\n", imp.head(15).round(3).to_string(index=False))
    log.info("done in %.1f min", (time.time() - t0) / 60)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["logreg", "rf", "xgb"])
    ap.add_argument("--scopes", nargs="+", default=["n2", "all"])
    a = ap.parse_args()
    main(a.models, a.scopes)
