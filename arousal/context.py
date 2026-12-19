"""Context-window features and per-recording normalisation.

Every rolling / shift operation runs inside one recording (groupby on `record`), so no
window ever mixes the end of one night with the start of the next.

Edge handling (start / end of a night):
* past and future means use min_periods=1: near the edges they average the seconds that
  exist (a shorter window) instead of producing NaN;
* the contrast needs a full past window and a baseline before it. For the first `w` seconds
  of a night there is no baseline at all, and the contrast is set to 0 ("no change").
  Over the next `baseline_s` seconds the baseline is the shorter one available (min_periods=1).
"""
import numpy as np
import pandas as pd


def _context_one_record(X: pd.DataFrame, windows: list[int], baseline_s: int) -> pd.DataFrame:
    out = {}
    base_roll = X.rolling(baseline_s, min_periods=1).mean()      # mean over [t-b+1, t]
    for w in windows:
        past = X.rolling(w, min_periods=1).mean()                 # [t-w+1, t]
        fut = X.iloc[::-1].rolling(w, min_periods=1).mean().iloc[::-1]   # [t, t+w-1]
        baseline = base_roll.shift(w)                             # [t-w-b+1, t-w]
        contrast = (past - baseline).fillna(0.0)
        out.update({f"{c}__past{w}": past[c] for c in X.columns})
        out.update({f"{c}__fut{w}": fut[c] for c in X.columns})
        out.update({f"{c}__con{w}": contrast[c] for c in X.columns})
    return pd.DataFrame(out, index=X.index).astype(np.float32)


def add_context(df: pd.DataFrame, cols: list[str], windows: list[int], baseline_s: int,
                group: str = "record") -> pd.DataFrame:
    """Return `df` with past / future / contrast columns for every column in `cols`."""
    df = df.sort_values([group, "second"])
    ctx = pd.concat([_context_one_record(g[cols], windows, baseline_s)
                     for _, g in df.groupby(group, sort=False)])
    return pd.concat([df, ctx.loc[df.index]], axis=1)


def zscore_per_record(df: pd.DataFrame, cols: list[str], group: str = "record") -> pd.DataFrame:
    """Z-score `cols` with each recording's own mean and std (removes amplitude differences
    between subjects / nights)."""
    df = df.copy()
    g = df.groupby(group)[cols]
    mean, std = g.transform("mean"), g.transform("std")
    df[cols] = ((df[cols] - mean) / std.replace(0, 1).fillna(1)).astype(np.float32)
    return df
