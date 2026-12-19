import numpy as np
import pandas as pd
from pathlib import Path

FS = 250          # sampling rate (Hz)
EPOCH_S = 30      # hypnogram epoch length (s)


def _load_dataset(path: Path | str, path_names: Path | str, hypnograms: Path | str,
                  out_dir: Path | str | None = None, fs: int = FS):
    """Raw signals of every night, split into train (target file present) and test.

    Returns
      X_train : dict {record: raw signal (n_channels, n_samples)}   training nights
      y_train : dict {record: labels (n_seconds,)}, one label per second
      X_test  : dict {record: raw signal (n_channels, n_samples)}   test nights (no target)
      info    : DataFrame, one row per night (record, split, n_samples, n_seconds)
      stages  : dict {record: sleep stage of each second}
      channel_names : list, the order of the signal rows
    Signals are memory-mapped (read-only, nothing copied in RAM).

    If `out_dir` is given, also writes the raw files there:
      X_train.npy (n_channels, total_train_samples), y_train.npy (total_train_seconds,),
      X_test.npy  (n_channels, total_test_samples),  index.csv (where each night starts)
    """
    path = Path(path)
    channels = pd.read_csv(path_names)
    if "index" in channels.columns:
        channels = channels.sort_values("index")
    channel_names = channels["name"].tolist()
    hypno = pd.read_csv(hypnograms)

    X_train, y_train, X_test, stages, rows = {}, {}, {}, {}, []
    for f in sorted(path.glob("signal_*.npy"), key=lambda p: int(p.stem.split("_")[1])):
        r = int(f.stem.split("_")[1])
        sig = np.load(f, mmap_mode="r")                       # (n_channels, n_samples)
        assert sig.shape[0] == len(channel_names), f"night {r}: {sig.shape[0]} channels"
        n_sec = sig.shape[1] // fs
        ep = hypno.loc[hypno["record"] == r].set_index("epoch")["stage"]
        stages[r] = pd.Series(np.arange(n_sec) // EPOCH_S).map(ep).fillna(-1).astype(int).to_numpy()
        tfile = path / f"target_{r}.npy"
        if tfile.exists():
            y = np.load(tfile)
            n_sec = min(n_sec, len(y))                        # same number of seconds
            X_train[r], y_train[r] = sig[:, : n_sec * fs], y[:n_sec]
            split = "train"
        else:
            X_test[r] = sig[:, : n_sec * fs]
            split = "test"
        rows.append(dict(record=r, split=split, n_samples=n_sec * fs, n_seconds=n_sec))
    info = pd.DataFrame(rows)
    print(info.groupby("split").agg(nights=("record", "count"), hours=("n_seconds", lambda s: s.sum() / 3600)))

    if out_dir is not None:
        _save_raw(X_train, y_train, X_test, info, Path(out_dir), fs)
    return X_train, y_train, X_test, info, stages, channel_names


def _save_raw(X_train, y_train, X_test, info, out_dir: Path, fs: int):
    """Concatenate the nights along time and write them as .npy files, night by night
    (open_memmap), so the whole dataset never sits in RAM at once."""
    out_dir.mkdir(parents=True, exist_ok=True)
    index = []
    for name, X in (("X_train", X_train), ("X_test", X_test)):
        if not X:
            continue
        n_ch = next(iter(X.values())).shape[0]
        total = sum(x.shape[1] for x in X.values())
        out = np.lib.format.open_memmap(out_dir / f"{name}.npy", mode="w+", dtype=np.float32,
                                        shape=(n_ch, total))
        pos = 0
        for r, x in X.items():
            out[:, pos:pos + x.shape[1]] = x
            index.append(dict(file=name, record=r, start_sample=pos, n_samples=x.shape[1],
                              start_second=pos // fs, n_seconds=x.shape[1] // fs))
            pos += x.shape[1]
        out.flush()
        del out
    np.save(out_dir / "y_train.npy", np.concatenate([y_train[r] for r in X_train]).astype(np.int8))
    pd.DataFrame(index).to_csv(out_dir / "index.csv", index=False)
    print(f"raw files written to {out_dir}: X_train.npy, y_train.npy, X_test.npy, index.csv")


MAX_SAMPLES = 9_097_500   # longest night (record 14: 10h06 at 250 Hz)
N_QUANTILES = 1000


# ----------------------------------------------------------------------------- quantile normalisation
def compute_quantile_reference(train_paths: list[Path | str], n_quantiles: int = N_QUANTILES):
    """Reference distribution of each channel, from the TRAINING nights only.

    For each channel and each training night, the n_quantiles quantiles of the signal are
    taken on the fixed grid levels = linspace(0, 1, n_quantiles) (nights have different
    lengths, so they are compared on this grid, never on raw sorted vectors); the reference
    of a channel is the average of these quantile vectors over the training nights.

    Returns levels (n_quantiles,) and ref (n_channels, n_quantiles), each row increasing.
    """
    levels = np.linspace(0.0, 1.0, n_quantiles)
    per_night = []
    for p in train_paths:
        sig = np.load(Path(p), mmap_mode="r")                 # (n_channels, n_samples)
        per_night.append(np.stack([np.quantile(np.asarray(sig[c], dtype=np.float64), levels)
                                   for c in range(sig.shape[0])]))
    n_ch = {q.shape[0] for q in per_night}
    if len(n_ch) != 1:
        raise ValueError(f"training nights have different numbers of channels: {n_ch}")
    ref = np.mean(per_night, axis=0)                          # (n_channels, n_quantiles)
    ref = np.maximum.accumulate(ref, axis=1)                  # guard: keep each row increasing
    return levels, ref


def save_quantile_reference(path: Path | str, levels: np.ndarray, ref: np.ndarray) -> None:
    np.savez(Path(path), levels=levels, ref=ref)


def load_quantile_reference(path: Path | str):
    d = np.load(Path(path))
    return d["levels"], d["ref"]


def quantile_normalize(signal: np.ndarray, levels: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Map each channel of one night onto the reference distribution of that channel:
    x'_i = F_ref^{-1}(F_x(x_i)). Each sample keeps its rank within the night; tied values
    (flat or clipped segments) get the same rank, hence the same output value.

    signal : (n_channels, n_samples), one night, NOT padded
    Returns  float32 array of the same shape.
    """
    from scipy.stats import rankdata
    n_ch, L = signal.shape
    if n_ch != ref.shape[0]:
        raise ValueError(f"signal has {n_ch} channels, the reference {ref.shape[0]}")
    out = np.empty((n_ch, L), dtype=np.float32)
    for c in range(n_ch):                                     # one reference per channel
        if L == 1:
            q = np.array([0.5])
        else:
            q = (rankdata(np.asarray(signal[c]), method="average") - 1.0) / (L - 1.0)
        out[c] = np.interp(q, levels, ref[c])
    return out


# ----------------------------------------------------------------------------- centred loading
def load_centered(path: Path | str, length: int = MAX_SAMPLES, pad_value: float = 0.0,
                  return_offset: bool = False, quantile_ref: tuple | None = None):
    """Load one raw signal file and centre it in a fixed-length array.

    path    : signal_<r>.npy, raw signal of shape (n_channels, n_samples)
    length  : output length in samples (default: the longest night, 9,097,500)
    quantile_ref : optional (levels, ref) from compute_quantile_reference; if given, each
              channel is quantile-normalised BEFORE the zero padding (the padding itself
              is never normalised).
    Returns : np.ndarray (n_channels, length), float32. Without quantile_ref the raw samples
              are untouched (no filtering, no pooling, no normalisation); the same number
              of `pad_value` samples is added before and after. The start is rounded down
              to a whole second, so the signal stays aligned with the per-second labels
              (the two paddings then differ by at most one second).
              With return_offset=True, also returns the index where the signal starts,
              to map predictions back to the original seconds.
    """
    sig = np.load(Path(path), mmap_mode="r")                  # (n_channels, n_samples)
    if quantile_ref is not None:
        sig = quantile_normalize(sig, *quantile_ref)          # before any padding
    n_ch, n = sig.shape
    if n > length:
        raise ValueError(f"{path}: {n} samples, longer than the target length {length}")
    start = center_offset(n, length, FS)                      # padding before, whole seconds
    out = np.full((n_ch, length), pad_value, dtype=np.float32)
    out[:, start:start + n] = sig
    return (out, start) if return_offset else out


def center_target(target: np.ndarray, start_sample: int, length: int = MAX_SAMPLES,
                  fs: int = FS, pad_value: int = -1) -> np.ndarray:
    """Centre a per-second target the same way as `load_centered` (padding marked -1,
    so it can be masked out of the loss). `start_sample` is the offset it returned."""
    n_sec = length // fs
    out = np.full(n_sec, pad_value, dtype=np.int8)
    s = start_sample // fs
    out[s:s + len(target)] = target
    return out


def center_offset(n_samples: int, length: int = MAX_SAMPLES, fs: int = FS) -> int:
    """Start index of a night of `n_samples` once centred by load_centered (whole seconds)."""
    if n_samples > length:
        raise ValueError(f"{n_samples} samples, longer than the target length {length}")
    return ((length - n_samples) // 2) // fs * fs


def load_centered_target(target_path: Path | str, signal_path: Path | str,
                         length: int = MAX_SAMPLES, fs: int = FS,
                         out_path: Path | str | None = None) -> np.ndarray:
    """Per-second labels of one night, centred exactly like its signal in load_centered:
    the padded seconds are set to -1 (masked out of the loss), the real labels are untouched.

    target_path : target_<r>.npy (one label per second)
    signal_path : signal_<r>.npy of the SAME night (only its length is read, to compute
                  the same offset as load_centered)
    out_path    : optional, saves the padded labels to this NEW file (the original target
                  file is never modified)
    Returns np.ndarray (length // fs,) int8, values in {-1, 0, 1}.
    """
    target_path, signal_path = Path(target_path), Path(signal_path)
    if out_path is not None and Path(out_path).resolve() == target_path.resolve():
        raise ValueError("out_path must differ from target_path: the original labels are kept")
    n_samples = np.load(signal_path, mmap_mode="r").shape[1]
    labels = np.load(target_path)
    n_sec = n_samples // fs
    if len(labels) != n_sec:
        log.warning("%s: %d labels but %d seconds of signal; keeping %d", target_path.name,
                    len(labels), n_sec, min(len(labels), n_sec))
        labels = labels[: min(len(labels), n_sec)]
    out = center_target(labels, center_offset(n_samples, length, fs), length, fs)
    if out_path is not None:
        np.save(Path(out_path), out)
    return out


# ----------------------------------------------------------------------------- random cropping
import logging

log = logging.getLogger(__name__)
CROP_SECONDS = 1024


def check_crop_length(crop_seconds: int, fs: int = FS, n_pool: int = 0) -> None:
    """A model that halves the time axis n_pool times needs crop_seconds * fs divisible by
    2**n_pool, otherwise the lengths no longer match after the poolings/upsamplings."""
    if crop_seconds <= 0:
        raise ValueError(f"crop_seconds must be positive, got {crop_seconds}")
    n = crop_seconds * fs
    if n % (2 ** n_pool):
        ok = [c for c in range(crop_seconds - 64, crop_seconds + 65) if c > 0 and (c * fs) % (2 ** n_pool) == 0]
        hint = f" Valid nearby values: {ok[:6]}" if ok else ""
        raise ValueError(f"crop_seconds * fs = {crop_seconds} * {fs} = {n} samples is not divisible by "
                         f"2**n_pool = {2 ** n_pool} (n_pool = {n_pool}).{hint}")


def align_night(signal: np.ndarray, labels: np.ndarray, fs: int = FS, name: str = "night"):
    """Keep only whole seconds so that signal[:, s*fs:(s+1)*fs] <-> labels[s] for every s.

    If n_samples is not a multiple of fs, the incomplete final second is dropped (warning).
    If signal and labels disagree on the number of seconds, both are cut to the shorter one
    (warning). Returns views (no copy) of signal (n_channels, n_seconds*fs) and labels (n_seconds,).
    """
    n_samples = signal.shape[1]
    n_sec = n_samples // fs
    if n_samples != n_sec * fs:
        log.warning("%s: %d samples is not a whole number of seconds at %d Hz; dropping the "
                    "incomplete final second (%d samples)", name, n_samples, fs, n_samples - n_sec * fs)
    if len(labels) != n_sec:
        log.warning("%s: %d seconds of signal but %d labels; keeping the first %d seconds of both",
                    name, n_sec, len(labels), min(n_sec, len(labels)))
        n_sec = min(n_sec, len(labels))
    return signal[:, : n_sec * fs], labels[:n_sec]


def random_crop(signal: np.ndarray, labels: np.ndarray, crop_seconds: int = CROP_SECONDS,
                fs: int = FS, n_pool: int = 0, rng: np.random.Generator | None = None):
    """Random crop of `crop_seconds` seconds, with the labels cut at exactly the same place.

    The start falls on a second boundary: start_sample = start_second * fs, so that
      signal_crop = signal[:, start_second*fs : (start_second+crop_seconds)*fs]
      labels_crop = labels[start_second : start_second+crop_seconds]
    line up second by second. `signal` and `labels` must already be aligned (align_night).
    Returns signal_crop (n_channels, crop_seconds*fs) float32, labels_crop (crop_seconds,),
    and start_second (to locate the crop in the night).
    """
    check_crop_length(crop_seconds, fs, n_pool)
    n_sec = len(labels)
    if signal.shape[1] != n_sec * fs:
        raise ValueError(f"signal ({signal.shape[1]} samples) and labels ({n_sec} s) are not "
                         f"aligned at {fs} Hz: call align_night first")
    if n_sec < crop_seconds:
        raise ValueError(f"night of {n_sec} s is shorter than crop_seconds = {crop_seconds}")
    rng = rng if rng is not None else np.random.default_rng()
    start_second = int(rng.integers(0, n_sec - crop_seconds + 1))     # every position possible
    s0, s1 = start_second * fs, (start_second + crop_seconds) * fs
    return (np.asarray(signal[:, s0:s1], dtype=np.float32),
            np.asarray(labels[start_second:start_second + crop_seconds]),
            start_second)


try:
    from torch.utils.data import Dataset as _TorchDataset
except ImportError:                        # torch not installed: plain Python class
    _TorchDataset = object


class RandomCropDataset(_TorchDataset):
    """Training dataset: item i = a NEW random crop of night i each time it is requested,
    so every epoch sees different crops of every night.

    signals : list of arrays (n_channels, n_samples), e.g. quantile-normalised nights or
              np.load(path, mmap_mode="r") (memory-mapped: only the crop is read from disk)
    labels  : list of per-second label arrays, same order
    Returns (signal_crop float32 (n_channels, crop_seconds*fs), labels_crop (crop_seconds,)).
    With crops_per_night > 1, one epoch draws several crops of each night.
    """

    def __init__(self, signals, labels, crop_seconds: int = CROP_SECONDS, fs: int = FS,
                 n_pool: int = 0, crops_per_night: int = 1, seed: int | None = None, names=None):
        if len(signals) != len(labels):
            raise ValueError(f"{len(signals)} signals but {len(labels)} label arrays")
        check_crop_length(crop_seconds, fs, n_pool)
        names = names or [f"night {i}" for i in range(len(signals))]
        self.nights = [align_night(s, y, fs, n) for s, y, n in zip(signals, labels, names)]
        for (s, y), n in zip(self.nights, names):
            if len(y) < crop_seconds:
                raise ValueError(f"{n}: {len(y)} s, shorter than crop_seconds = {crop_seconds}")
        self.crop_seconds, self.fs, self.n_pool = crop_seconds, fs, n_pool
        self.crops_per_night = crops_per_night
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.nights) * self.crops_per_night

    def __getitem__(self, i):
        s, y = self.nights[i % len(self.nights)]
        x, yc, _ = random_crop(s, y, self.crop_seconds, self.fs, self.n_pool, self.rng)
        return x, yc


if __name__ == "__main__":
    X_train, y_train, X_test, info, stages, channel_names = _load_dataset(
        "data", "data/channels.csv", "data/hypnograms.csv")