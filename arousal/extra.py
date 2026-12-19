"""Extra per-second features: heart rate from the ECG and eye-movement (EOG) band powers.

Heart rate (family "HR")
  An arousal is followed by a heart-rate acceleration a few seconds later. R peaks are
  detected on the band-passed ECG (polarity fixed automatically, adaptive threshold per
  30 s), implausible RR intervals are dropped, and the instantaneous HR (bpm) is
  interpolated at the centre of every second.
    HR_bpm  : heart rate
    HR_detr : heart rate minus its 61 s running median (local change, slow drifts removed)

EOG (family "EOG"), for EOG1 and EOG2, from the same 2 s Hann spectra as the EEG:
    EOG_<ch>_logslow  0.5-2 Hz   (slow eye movements, blinks)
    EOG_<ch>_logmid   2-8 Hz
    EOG_<ch>_loghigh  16-30 Hz   (muscle / EEG beta picked up by the eye electrodes)
    EOG_<ch>_logrms   log RMS over the second

Column names never contain "_beta_", "_alpha_rel_" ... so the existing feature families do
not pick them up by accident. Cached in cache/extra_rec{r}.pkl.
"""
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from scipy.signal import butter, find_peaks, sosfiltfilt

from arousal.features import EPS, emg_log_rms, load_record, second_spectra

log = logging.getLogger(__name__)
EOG_CHANNELS = ("EOG1", "EOG2")
EOG_BANDS = {"logslow": (0.5, 2.0), "logmid": (2.0, 8.0), "loghigh": (16.0, 30.0)}


def r_peaks(ecg: np.ndarray, fs: int) -> np.ndarray:
    """Sample indices of the R peaks."""
    sos = butter(3, [5, 25], btype="bandpass", fs=fs, output="sos")
    x = sosfiltfilt(sos, np.asarray(ecg, dtype=np.float64))
    if np.percentile(x, 99.9) < -np.percentile(x, 0.1):        # inverted ECG lead
        x = -x
    # adaptive height: 45 % of the 99.5th percentile of each 30 s block
    blk = 30 * fs
    n_blk = int(np.ceil(len(x) / blk))
    ref = np.array([np.percentile(x[i * blk:(i + 1) * blk], 99.5) for i in range(n_blk)])
    ref = median_filter(ref, size=5, mode="nearest")            # robust to one noisy block
    height = np.repeat(0.45 * ref, blk)[: len(x)]
    peaks, _ = find_peaks(x, height=height, distance=int(0.33 * fs))
    return peaks


def heart_rate(ecg: np.ndarray, fs: int, n_seconds: int):
    """Per-second HR (bpm) and its detrended version; also returns the share of valid beats."""
    pk = r_peaks(ecg, fs)
    rr = np.diff(pk) / fs
    t = (pk[1:] + pk[:-1]) / 2 / fs                               # time of each RR (s)
    ok = (rr > 0.33) & (rr < 2.0)
    med = median_filter(rr, size=11, mode="nearest")
    ok &= np.abs(rr - med) < 0.25 * med                           # missed / extra beats
    centres = np.arange(n_seconds) + 0.5
    if ok.sum() < 10:
        log.warning("ECG: only %d valid beats, HR set to 0", ok.sum())
        return np.zeros(n_seconds), np.zeros(n_seconds), 0.0
    hr = np.interp(centres, t[ok], 60.0 / rr[ok])
    detr = hr - median_filter(hr, size=61, mode="nearest")
    return hr, detr, float(ok.mean())


def eog_features(x: np.ndarray, fs: int, cfg: dict, ch: str) -> dict:
    f, p = second_spectra(x, fs, cfg["spec_win_s"])
    out = {f"EOG_{ch}_{name}": np.log10(p[:, (f >= lo) & (f < hi)].sum(axis=1) + EPS)
           for name, (lo, hi) in EOG_BANDS.items()}
    out[f"EOG_{ch}_logrms"] = emg_log_rms(x, fs)
    return out


def extra_features(record: int, cfg: dict, use_cache: bool = True) -> pd.DataFrame:
    """One row per second: second + HR and EOG columns (cached)."""
    cache = Path(cfg["cache_dir"]) / f"extra_rec{record}.pkl"
    if use_cache and cache.exists():
        return pd.read_pickle(cache)
    signal, target, _, channels = load_record(record, cfg)
    fs = cfg["fs"]
    n = min(signal.shape[1] // fs, len(target))
    hr, detr, valid = heart_rate(signal[channels.index("ECG")], fs, n)
    feats = {"HR_bpm": hr, "HR_detr": detr}
    for ch in EOG_CHANNELS:
        feats.update(eog_features(signal[channels.index(ch)], fs, cfg, ch))
    df = pd.DataFrame({k: np.asarray(v[:n], dtype=np.float32) for k, v in feats.items()})
    df.insert(0, "second", np.arange(n))
    df.attrs["hr_valid_beats"] = valid
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_pickle(cache)
    log.info("record %d: extra features cached (median HR %.0f bpm, %.1f %% valid beats)",
             record, np.median(hr), 100 * valid)
    return df
