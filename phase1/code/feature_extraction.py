"""
feature_extraction.py
---------------------
Time- and frequency-domain features of the base paper (Peretti et al., iWOAR 2024).

Per sensor channel (accx, accy, accz [, gyrox, gyroy, gyroz]) we compute

  12 time-domain features : mean, min, max, median, std, npeaks, p2p, iqr,
                            autocorr (lag 1), energy, arcoeff (AR(1)), rms
  8 frequency-domain      : fftmean, fftstd, fftnpeaks, fftenergy (all on the
                            |FFT| magnitude spectrum), spectralmean, skewness,
                            kurtosis, growthfactor (the last three on the spectrum)

plus Signal Magnitude Area (SMA) once per sensor (acc_sma, gyro_sma), exactly as
in the paper. With 6 channels this is 6*20+2 = 122 features (the paper's count);
with 3 channels (WHARF, accelerometer only) it is 3*20+1 = 61.

Implementation note: everything is vectorised over windows. "Peaks" are strict
local maxima (x[i] > x[i-1] and x[i] > x[i+1]); this differs from
scipy.signal.find_peaks only on flat-topped plateaus.
"""
import os
import sys
import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis

HERE = os.path.dirname(os.path.abspath(__file__))
PROC = os.path.join(HERE, "..", "data", "processed")


def _npeaks(a):
    return np.sum((a[:, 1:-1] > a[:, :-2]) & (a[:, 1:-1] > a[:, 2:]), axis=1)


def channel_features(x):
    """x: (n_windows, T) -> dict of feature name -> (n_windows,) array"""
    n = x.shape[1]
    xc = x - x.mean(axis=1, keepdims=True)
    denom = np.sum(xc ** 2, axis=1)
    lag1 = np.sum(xc[:, :-1] * xc[:, 1:], axis=1)
    q75, q25 = np.percentile(x, [75, 25], axis=1)
    f = {
        "mean": x.mean(axis=1),
        "min": x.min(axis=1),
        "max": x.max(axis=1),
        "median": np.median(x, axis=1),
        "std": x.std(axis=1),
        "npeaks": _npeaks(x),
        "p2p": x.max(axis=1) - x.min(axis=1),
        "iqr": q75 - q25,
        "autocorr": lag1 / n,
        "energy": np.sum(x ** 2, axis=1) / n,
        "arcoeff": np.where(denom > 0, lag1 / np.where(denom > 0, denom, 1), 0.0),
        "rms": np.sqrt(np.mean(x ** 2, axis=1)),
    }
    spec = np.abs(np.fft.rfft(xc, axis=1))
    freqs = np.arange(spec.shape[1])
    p = spec ** 2
    sstd = spec.std(axis=1)
    sk = np.nan_to_num(skew(spec, axis=1))
    ku = np.nan_to_num(kurtosis(spec, axis=1))
    f.update({
        "fftmean": spec.mean(axis=1),
        "fftstd": sstd,
        "fftnpeaks": _npeaks(spec),
        "fftenergy": p.sum(axis=1) / n,
        "spectralmean": (p * freqs).sum(axis=1) / (p.sum(axis=1) + 1e-12),
        "skewness": np.where(sstd > 0, sk, 0.0),
        "kurtosis": np.where(sstd > 0, ku, 0.0),
        # peak-to-RMS ("growth") ratio of the magnitude spectrum, so that the feature
        # genuinely depends on the FFT (as the energy model assumes)
        "growthfactor": spec.max(axis=1) / (np.sqrt(np.mean(spec ** 2, axis=1)) + 1e-12),
    })
    return f


def build_feature_table(X, channels):
    """X: (n_windows, T, C) raw windows -> DataFrame (n_windows, n_features)."""
    cols = {}
    for ci, ch in enumerate(channels):
        for k, v in channel_features(X[:, :, ci]).items():
            cols[f"{ch}_{k}"] = v
    for sensor in ("acc", "gyro"):
        idx = [i for i, ch in enumerate(channels) if ch.startswith(sensor)]
        if len(idx) == 3:   # SMA needs all three axes of the sensor
            cols[f"{sensor}_sma"] = np.mean(np.sum(np.abs(X[:, :, idx]), axis=2), axis=1)
    return pd.DataFrame(cols)


def main(dataset):
    from data_loading import LOADERS
    X, y, g, info = LOADERS[dataset]()
    F = build_feature_table(X, info["channels"])
    out = F.copy()
    out["activity"] = y
    out["subject"] = g
    os.makedirs(PROC, exist_ok=True)
    path = os.path.join(PROC, f"{dataset}_features.csv.gz")
    out.to_csv(path, index=False, compression="gzip")
    print(f"[{dataset}] {F.shape[0]} windows x {F.shape[1]} features -> {path}")


if __name__ == "__main__":
    for ds in (sys.argv[1:] or ["mhealth", "wharf"]):
        main(ds)
