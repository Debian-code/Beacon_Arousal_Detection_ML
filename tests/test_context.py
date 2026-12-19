"""Checks for the context features. Run with `python tests/test_context.py` (or pytest)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from arousal.config import CONFIG                       # noqa: E402
from arousal.context import add_context                  # noqa: E402
from arousal.features import spectral_features           # noqa: E402

WINDOWS, BASELINE = [3, 10, 20], 10


def test_windows_do_not_cross_recordings():
    """Record 0 is all 0, record 1 is all 100: no context value may mix the two."""
    n = 60
    df = pd.DataFrame({"record": [0] * n + [1] * n, "second": list(range(n)) * 2,
                       "x": [0.0] * n + [100.0] * n})
    out = add_context(df, ["x"], WINDOWS, BASELINE)
    r0, r1 = out[out.record == 0], out[out.record == 1]
    for w in WINDOWS:
        for kind in ("past", "fut", "con"):
            col = f"x__{kind}{w}"
            assert (r0[col] == 0).all(), f"{col} of record 0 sees record 1"
            expected = 0.0 if kind == "con" else 100.0       # constant signal -> no contrast
            assert np.allclose(r1[col], expected), f"{col} of record 1 sees record 0"


def test_contrast_peaks_at_alpha_burst():
    """An 8 s alpha burst after 150 s of delta-dominated noise must give the largest
    alpha contrast inside the burst."""
    fs, n_s, burst = 250, 300, (150, 158)
    rng = np.random.default_rng(0)
    t = np.arange(n_s * fs) / fs
    noise = np.cumsum(rng.normal(size=t.size)) * 0.5            # 1/f^2-like background
    noise -= np.convolve(noise, np.ones(fs) / fs, mode="same")  # remove very slow drift
    alpha = 30 * np.sin(2 * np.pi * 10 * t) * ((t >= burst[0]) & (t < burst[1]))
    feats = spectral_features(noise + alpha, fs, CONFIG, "eeg")

    df = pd.DataFrame({"record": 0, "second": np.arange(n_s), "a": feats["eeg_alpha_rel"]})
    out = add_context(df, ["a"], WINDOWS, BASELINE)
    peak = int(out["a__con3"].to_numpy().argmax())
    assert burst[0] <= peak <= burst[1] + 1, f"alpha contrast peaks at {peak} s"
    # and the 3 s contrast is clearly larger inside the burst than anywhere far from it
    far = out["a__con3"].to_numpy()[np.r_[30:130, 200:280]]
    assert out["a__con3"].iloc[peak] > 5 * np.abs(far).max()


if __name__ == "__main__":
    test_windows_do_not_cross_recordings()
    test_contrast_peaks_at_alpha_burst()
    print("all context tests passed")
