"""Threshold choice, post-processing, per-second and event-level metrics, importance, plots."""
import numpy as np
import matplotlib.pyplot as plt
from scipy.ndimage import median_filter
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)


# ----------------------------------------------------------------------------- events
def to_events(binary: np.ndarray) -> np.ndarray:
    """(start, stop) seconds of each run of 1s, stop excluded."""
    d = np.diff(np.asarray(binary, dtype=np.int8), prepend=0, append=0)
    return np.stack([np.flatnonzero(d == 1), np.flatnonzero(d == -1)], axis=1)


def from_events(events: np.ndarray, n: int) -> np.ndarray:
    out = np.zeros(n, dtype=np.int8)
    for s, e in events:
        out[s:e] = 1
    return out


def postprocess(prob: np.ndarray, threshold: float, median_s: int = 3,
                merge_gap_s: int = 2, min_event_s: int = 3) -> np.ndarray:
    """Smooth -> threshold -> merge events closer than `merge_gap_s` -> drop events shorter
    than `min_event_s`. (Merging first keeps a fragmented arousal from being deleted.)"""
    p = median_filter(prob, size=median_s, mode="nearest") if median_s > 1 else prob
    ev = to_events(p >= threshold)
    merged = []
    for s, e in ev:
        if merged and s - merged[-1][1] < merge_gap_s:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    merged = [(s, e) for s, e in merged if e - s >= min_event_s]
    return from_events(np.array(merged, dtype=int).reshape(-1, 2), len(prob))


# ----------------------------------------------------------------------------- metrics
def best_threshold_pr(y: np.ndarray, prob: np.ndarray) -> float:
    """Threshold maximising per-second F1 on the precision-recall curve."""
    prec, rec, thr = precision_recall_curve(y, prob)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return float(thr[np.argmax(f1)])


def best_threshold_post(y: np.ndarray, prob: np.ndarray, post: dict,
                        grid=np.linspace(0.02, 0.98, 49)) -> float:
    """Threshold maximising per-second F1 *after* post-processing."""
    scores = [f1_score(y, postprocess(prob, t, **post), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def second_metrics(y, pred, prob=None) -> dict:
    out = {"precision": precision_score(y, pred, zero_division=0),
           "recall": recall_score(y, pred, zero_division=0),
           "f1": f1_score(y, pred, zero_division=0)}
    if prob is not None:
        out["auprc"] = average_precision_score(y, prob)
        out["roc_auc"] = roc_auc_score(y, prob)
    return out


def event_metrics(y, pred, iou_min: float = 0.3) -> dict:
    """A predicted event is a hit if it overlaps a true event with IoU >= iou_min
    (one-to-one greedy matching, best IoU first)."""
    t_ev, p_ev = to_events(y), to_events(pred)
    pairs = []
    j0 = 0
    for i, (ps, pe) in enumerate(p_ev):
        while j0 < len(t_ev) and t_ev[j0][1] <= ps:
            j0 += 1
        j = j0
        while j < len(t_ev) and t_ev[j][0] < pe:
            ts, te = t_ev[j]
            inter = min(pe, te) - max(ps, ts)
            iou = inter / (max(pe, te) - min(ps, ts))
            if iou >= iou_min:
                pairs.append((iou, i, j))
            j += 1
    used_p, used_t = set(), set()
    for _, i, j in sorted(pairs, reverse=True):
        if i not in used_p and j not in used_t:
            used_p.add(i); used_t.add(j)
    tp = len(used_p)
    prec = tp / len(p_ev) if len(p_ev) else 0.0
    rec = tp / len(t_ev) if len(t_ev) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"ev_precision": prec, "ev_recall": rec, "ev_f1": f1,
            "n_true_events": len(t_ev), "n_pred_events": len(p_ev)}


# ----------------------------------------------------------------------------- importance
def grouped_permutation_importance(model, X, y, groups: dict, n_repeats: int = 3, seed: int = 0):
    """Drop in AUPRC when all columns of a group are shuffled together (rows permuted jointly)."""
    rng = np.random.default_rng(seed)
    X = X.copy()
    ref = average_precision_score(y, model.predict_proba(X)[:, 1])
    out = {}
    for name, cols in groups.items():
        if not cols:
            continue
        orig = X[cols].to_numpy().copy()
        drops = []
        for _ in range(n_repeats):
            X[cols] = orig[rng.permutation(len(X))]
            drops.append(ref - average_precision_score(y, model.predict_proba(X)[:, 1]))
        X[cols] = orig
        out[name] = float(np.mean(drops))
    return ref, dict(sorted(out.items(), key=lambda kv: -kv[1]))


# ----------------------------------------------------------------------------- plots
def plot_probability(prob, y, pred_post, threshold, start_s, length_s, title, path):
    sl = slice(start_s, start_s + length_s)
    t = np.arange(start_s, start_s + length_s) / 60
    fig, ax = plt.subplots(figsize=(14, 3.5))
    ax.fill_between(t, 0, y[sl], step="post", color="orange", alpha=0.35, label="true arousal")
    ax.fill_between(t, 0, -0.08 * pred_post[sl], step="post", color="tab:red",
                    label="predicted event (post-processed)")
    ax.plot(t, prob[sl], color="tab:blue", lw=1, label="predicted probability")
    ax.axhline(threshold, color="k", ls="--", lw=0.8, label=f"threshold {threshold:.2f}")
    ax.set_ylim(-0.12, 1.02)
    ax.set_xlabel("time in night (min)")
    ax.set_ylabel("P(arousal)")
    ax.set_title(title, loc="left", fontsize=10)
    ax.legend(loc="upper right", fontsize=8, ncol=4)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
