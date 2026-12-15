"""Gogus EKG'sinden referans kalp hizi: R tepesi bulma ve pencere ortalamasi.

WESAD hazir kalp hizi etiketi vermez; referans, PPG-DaLiA'daki tanimla ayni sekilde turetilir:
8 s pencere / 2 s kaydirma, pencere icindeki anlik kalp hizlarinin (60 / RR) ortalamasi.
Yontem PPG-DaLiA'nin kendi EKG'si ve etiketleriyle dogrulanir (scripts/validate_ecg_ref.py).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d, median_filter, uniform_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt


def detect_rpeaks(ecg: np.ndarray, fs: float = 700.0) -> np.ndarray:
    """R tepesi ornek indeksleri. Pan-Tompkins benzeri: bant geciren -> turev karesi -> hareketli ortalama -> uyarlamali esik."""
    x = sosfiltfilt(butter(3, (5.0, 25.0), btype="bandpass", fs=fs, output="sos"), np.asarray(ecg, np.float64).ravel())
    e = uniform_filter1d(np.gradient(x) ** 2, int(0.12 * fs))
    q = int(fs // 20)                                                    # esik 20 Hz'de hesaplanir
    loc = maximum_filter1d(e, int(2.0 * fs))[::q]                        # 2 s'lik yerel en buyuk
    thr = np.repeat(median_filter(loc, size=201, mode="nearest"), q)[:len(e)]   # 10 s'lik ortanca: tekil sicramalara dayanikli
    pk, _ = find_peaks(e, distance=int(0.3 * fs), height=0.25 * thr)
    if len(pk) < 2:
        return pk
    h = int(0.08 * fs)                                                   # tepeyi suzulmus EKG'nin uc noktasina tasi
    seg = x[(pk[:, None] + np.arange(-h, h + 1)).clip(0, len(x) - 1)]
    sign = 1.0 if np.median(seg.max(1)) >= np.median(-seg.min(1)) else -1.0     # elektrot polaritesi
    return np.unique((pk - h + np.argmax(sign * seg, axis=1)).clip(0, len(x) - 1))


def window_hr(rpeaks_s: np.ndarray, t0: np.ndarray, win: float = 8.0, min_cov: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
    """Pencere basina ortalama anlik kalp hizi (bpm) ve gecerli RR araliklarinin pencereyi kapsama orani.

    Bir RR araligi 0.3-2.0 s disindaysa veya 9 atimlik yerel ortancadan %30'dan fazla sapiyorsa (kacan/fazla tepe,
    ektopik atim) gecersiz sayilir. Kapsama orani min_cov'un altindaki pencerelerin kalp hizi NaN'dir.
    """
    t = np.asarray(rpeaks_s, np.float64)
    rr = np.diff(t)
    med = median_filter(rr, size=9, mode="nearest")
    ok = (rr >= 0.3) & (rr <= 2.0) & (np.abs(rr - med) <= 0.3 * med)
    cs = lambda v: np.concatenate([[0.0], np.cumsum(np.where(ok, v, 0.0))])
    c_n, c_h, c_d = cs(np.ones_like(rr)), cs(60.0 / np.maximum(rr, 1e-3)), cs(rr)
    a, b = np.searchsorted(t[1:], t0, "left"), np.searchsorted(t[1:], t0 + win, "left")   # pencerede biten araliklar
    n = c_n[b] - c_n[a]
    hr = (c_h[b] - c_h[a]) / np.maximum(n, 1)
    cov = (c_d[b] - c_d[a]) / win
    hr[(n < 3) | (cov < min_cov)] = np.nan
    return hr.astype(np.float32), cov.astype(np.float32)
