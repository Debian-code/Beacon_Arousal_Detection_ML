"""Per-second features of one recording: EEG spectral features, EMG log-RMS, sleep stage
and the old 1 s summary statistics (kept as the no-context baseline)."""
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal.windows import hann

log = logging.getLogger(__name__)
EPS = 1e-6
STAGE_NAMES = {0: "wake", 1: "N1", 2: "N2", 3: "N3", 4: "REM"}


# ----------------------------------------------------------------------------- loading
def load_record(record: int, cfg: dict):
    """Signal (memory-mapped, read-only), per-second target and hypnogram of one record.
    Test nights have no target file: their target is returned as -1 everywhere."""
    d = Path(cfg["data_dir"])
    signal = np.load(d / f"signal_{record}.npy", mmap_mode="r")
    tfile = d / f"target_{record}.npy"
    target = (np.load(tfile) if tfile.exists()
              else np.full(signal.shape[1] // cfg["fs"], -1, dtype=np.int8))
    hypno = pd.read_csv(d / "hypnograms.csv")
    hypno = hypno[hypno["record"] == record]
    channels = pd.read_csv(d / "channels.csv")["name"].tolist()
    return signal, target, hypno, channels


# ----------------------------------------------------------------------------- spectra
def second_spectra(x: np.ndarray, fs: int, win_s: int):
    """Power spectrum of a `win_s` Hann window centred on each second (1 s hop).

    One FFT over all frames at once instead of one Welch call per second.
    Returns freqs (n_freq,) and power (n_seconds, n_freq).
    """
    n = len(x) // fs
    x = np.asarray(x[: n * fs], dtype=np.float32)
    win = win_s * fs
    half = (win - fs) // 2                       # window of second t = [t - 0.5 s, t + 1.5 s]
    xp = np.pad(x, (half, win - fs - half), mode="reflect")
    frames = sliding_window_view(xp, win)[::fs][:n]
    taper = hann(win, sym=False).astype(np.float32)
    power = np.empty((n, win // 2 + 1), dtype=np.float32)
    for i in range(0, n, 4096):                  # chunks keep memory low on long nights
        fr = frames[i:i + 4096]
        fr = (fr - fr.mean(axis=1, keepdims=True)) * taper
        power[i:i + 4096] = np.abs(np.fft.rfft(fr, axis=1)) ** 2
    return np.fft.rfftfreq(win, 1 / fs), power


def spectral_features(x: np.ndarray, fs: int, cfg: dict, prefix: str) -> dict:
    """Log/relative band powers, spectral centroid, SEF95 and (alpha+beta)/(delta+theta)."""
    f, p = second_spectra(x, fs, cfg["spec_win_s"])
    lo, hi = cfg["total_band"]
    tot_mask = (f >= lo) & (f < hi)
    pt, ft = p[:, tot_mask], f[tot_mask]
    total = pt.sum(axis=1) + EPS

    out, bp = {}, {}
    for band, (b_lo, b_hi) in cfg["bands"].items():
        bp[band] = p[:, (f >= b_lo) & (f < b_hi)].sum(axis=1)
        out[f"{prefix}_{band}_logabs"] = np.log10(bp[band] + EPS)
        out[f"{prefix}_{band}_rel"] = bp[band] / total
    out[f"{prefix}_centroid"] = (pt * ft).sum(axis=1) / total
    cum = np.cumsum(pt, axis=1) / total[:, None]
    out[f"{prefix}_sef95"] = ft[np.argmax(cum >= cfg["sef_quantile"], axis=1)]
    out[f"{prefix}_fast_slow"] = np.log10((bp["alpha"] + bp["beta"] + EPS) /
                                          (bp["delta"] + bp["theta"] + EPS))
    return out


def emg_log_rms(x: np.ndarray, fs: int) -> np.ndarray:
    n = len(x) // fs
    s = np.asarray(x[: n * fs], dtype=np.float32).reshape(n, fs)
    s = s - s.mean(axis=1, keepdims=True)
    return np.log10(np.sqrt((s ** 2).mean(axis=1)) + EPS)


def stats_features(signal: np.ndarray, channels: list[str], fs: int) -> dict:
    """Old baseline: min/max/mean/std of every channel over each second."""
    out = {}
    for i, ch in enumerate(channels):
        n = signal.shape[1] // fs
        s = np.asarray(signal[i, : n * fs], dtype=np.float32).reshape(n, fs)
        out[f"stat_{ch}_min"], out[f"stat_{ch}_max"] = s.min(1), s.max(1)
        out[f"stat_{ch}_mean"], out[f"stat_{ch}_std"] = s.mean(1), s.std(1)
    return out


def stage_one_hot(hypno: pd.DataFrame, n_seconds: int, epoch_s: int) -> dict:
    ep = dict(zip(hypno["epoch"], hypno["stage"]))
    idx = np.arange(n_seconds) // epoch_s
    stage = np.array([ep.get(e, -1) for e in idx])
    return {f"stage_{name}": (stage == code).astype(np.float32) for code, name in STAGE_NAMES.items()}


# ----------------------------------------------------------------------------- one record
def record_features(record: int, cfg: dict, use_cache: bool = True) -> pd.DataFrame:
    """One row per second: record, second, target, spectral/EMG/stage/stat features (cached)."""
    cache = Path(cfg["cache_dir"]) / f"features_rec{record}.pkl"
    if use_cache and cache.exists():
        log.info("record %d: features loaded from %s", record, cache)
        return pd.read_pickle(cache)

    signal, target, hypno, channels = load_record(record, cfg)
    fs = cfg["fs"]
    n = min(signal.shape[1] // fs, len(target))
    feats = {}
    for ch in cfg["eeg_channels"]:
        log.info("record %d: spectral features %s", record, ch)
        feats.update(spectral_features(signal[channels.index(ch)], fs, cfg, ch))
    feats["EMG_logrms"] = emg_log_rms(signal[channels.index(cfg["emg_channel"])], fs)
    feats.update(stage_one_hot(hypno, n, cfg["epoch_s"]))
    feats.update(stats_features(signal, channels, fs))

    df = pd.DataFrame({k: np.asarray(v[:n], dtype=np.float32) for k, v in feats.items()})
    df.insert(0, "target", target[:n].astype(np.int8))
    df.insert(0, "second", np.arange(n))
    df.insert(0, "record", record)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(cache)
    log.info("record %d: %d seconds x %d features cached", record, n, df.shape[1] - 3)
    return df


def base_columns(df: pd.DataFrame) -> list[str]:
    """Per-second spectral + EMG columns (the ones that get context features)."""
    skip = ("record", "second", "target")
    return [c for c in df.columns if c not in skip and not c.startswith(("stat_", "stage_"))]
