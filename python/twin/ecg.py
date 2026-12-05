"""Reference heart rate from the chest ECG: R peak detection and window averaging.

WESAD has no heart rate label. The reference is derived with the PPG-DaLiA definition:
8 s windows, 2 s shift, mean of the instantaneous heart rates (60 / RR) inside the window.
validate_ecg_ref.py checks the method against the ECG and the labels of PPG-DaLiA.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d, median_filter, uniform_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt


def detect_rpeaks(ecg: np.ndarray, fs: float = 700.0) -> np.ndarray:
    """Sample indices of the R peaks (band-pass, squared derivative, moving average, adaptive threshold)."""
    x = sosfiltfilt(butter(3, (5.0, 25.0), btype="bandpass", fs=fs, output="sos"), np.asarray(ecg, np.float64).ravel())
    e = uniform_filter1d(np.gradient(x) ** 2, int(0.12 * fs))
    q = int(fs // 20)
    loc = maximum_filter1d(e, int(2.0 * fs))[::q]                               # local maximum over 2 s, at 20 Hz
    thr = np.repeat(median_filter(loc, size=201, mode="nearest"), q)[:len(e)]   # median over 10 s
    pk, _ = find_peaks(e, distance=int(0.3 * fs), height=0.25 * thr)
    if len(pk) < 2:
        return pk
    h = int(0.08 * fs)                                                          # move each peak to the ECG extremum
    seg = x[(pk[:, None] + np.arange(-h, h + 1)).clip(0, len(x) - 1)]
    sign = 1.0 if np.median(seg.max(1)) >= np.median(-seg.min(1)) else -1.0     # electrode polarity
    return np.unique((pk - h + np.argmax(sign * seg, axis=1)).clip(0, len(x) - 1))


def window_hr(rpeaks_s: np.ndarray, t0: np.ndarray, win: float = 8.0, min_cov: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
    """Mean instantaneous heart rate per window (bpm) and the share of the window covered by valid RR intervals.

    An RR interval is invalid if it is outside 0.3-2.0 s or differs by more than 30% from the local
    median of 9 beats (missed or extra peak, ectopic beat). Windows with coverage below min_cov get NaN.
    """
    t = np.asarray(rpeaks_s, np.float64)
    rr = np.diff(t)
    med = median_filter(rr, size=9, mode="nearest")
    ok = (rr >= 0.3) & (rr <= 2.0) & (np.abs(rr - med) <= 0.3 * med)
    cs = lambda v: np.concatenate([[0.0], np.cumsum(np.where(ok, v, 0.0))])
    c_n, c_h, c_d = cs(np.ones_like(rr)), cs(60.0 / np.maximum(rr, 1e-3)), cs(rr)
    a, b = np.searchsorted(t[1:], t0, "left"), np.searchsorted(t[1:], t0 + win, "left")
    n = c_n[b] - c_n[a]
    hr = (c_h[b] - c_h[a]) / np.maximum(n, 1)
    cov = (c_d[b] - c_d[a]) / win
    hr[(n < 3) | (cov < min_cov)] = np.nan
    return hr.astype(np.float32), cov.astype(np.float32)
