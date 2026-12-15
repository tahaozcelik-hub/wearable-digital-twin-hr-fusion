"""Pencere bazli PPG hareket-artefakti olcutleri (gercek ve sentetik veriye ayni sekilde uygulanir).

Her 8 s'lik pencere icin:
  a_rms  : dinamik ivme siddeti, sqrt(eksen varyanslari toplami)  [g]
  snr_db : referans kalp hizi ve 2. harmonigi cevresindeki (+-0.2 Hz) PPG gucunun,
           0.5-4 Hz bandindaki geri kalan guce orani  [dB]
  err    : en buyuk spektral tepeden kestirilen kalp hizinin mutlak hatasi  [bpm]
  p_acc  : PPG bant gucunun, ivmenin baskin frekansi ve 2. harmonigi cevresindeki payi  [0-1]
  f_acc  : ivmenin baskin frekansi  [Hz]
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt

DF = 0.01            # ortak frekans cozunurlugu (Hz)
BAND = (0.5, 4.0)
HALF_BW = 0.2        # tepe cevresi yari genislik (Hz)


COH_STEP = 5         # tutarlilik icin frekans seyreltme (0.05 Hz)


def _cspec(x: np.ndarray, fs: float) -> np.ndarray:
    """x: [n_pencere, n_ornek] -> 0..4 Hz araliginda DF cozunurluklu karmasik spektrum."""
    x = x - x.mean(axis=1, keepdims=True)
    x = x * np.hanning(x.shape[1])[None, :]
    nfft = int(round(fs / DF))
    return np.fft.rfft(x, nfft, axis=1)[:, : int(round(BAND[1] / DF)) + 1] / fs


def _spec(x: np.ndarray, fs: float) -> np.ndarray:
    return np.abs(_cspec(x, fs)) ** 2


def multiple_coherence(Xc: np.ndarray, Ac: np.ndarray) -> float:
    """PPG bant gucunun, 3 eksen ivmeden DOGRUSAL olarak ongorulebilen payi (0-1).

    Xc: [n, F] PPG spektrumlari, Ac: [n, 3, F] ivme spektrumlari (ayni pencereler).
    Capraz spektrumlar pencereler uzerinden ortalanir; sonuc PPG gucuyle agirliklanir.
    """
    n = len(Xc)
    Syy = (np.abs(Xc) ** 2).mean(axis=0)
    Sxy = (Ac.conj() * Xc[:, None, :]).mean(axis=0)                 # [3, F]
    Sxx = np.einsum("nif,njf->fij", Ac.conj(), Ac) / n              # [F, 3, 3]
    Sxx = Sxx + 1e-9 * np.trace(Sxx, axis1=1, axis2=2).real[:, None, None] * np.eye(3)[None]
    H = np.linalg.solve(Sxx, Sxy.T[:, :, None])[:, :, 0]            # [F, 3]
    coh_pow = np.real((Sxy.T.conj() * H).sum(axis=1))
    return float(coh_pow.sum() / Syy.sum())


def window_metrics(ppg: np.ndarray, fs_ppg: float, acc_g: np.ndarray, fs_acc: float,
                   t0: np.ndarray, hr: np.ndarray, win_s: float = 8.0) -> dict:
    sos = butter(2, BAND, btype="bandpass", fs=fs_ppg, output="sos")
    p = sosfiltfilt(sos, ppg.astype(np.float64))
    f = np.arange(int(round(BAND[1] / DF)) + 1) * DF
    band = f >= BAND[0]

    n = int(round(win_s * fs_ppg))
    ip = np.round(t0 * fs_ppg).astype(int)[:, None] + np.arange(n)[None, :]
    Xc = _cspec(p[ip], fs_ppg)
    P = np.abs(Xc) ** 2

    na = int(round(win_s * fs_acc))
    ia = np.round(t0 * fs_acc).astype(int)[:, None] + np.arange(na)[None, :]
    A = acc_g[ia]                                              # [n, na, 3]
    a_rms = np.sqrt(A.var(axis=1).sum(axis=1))
    Ac = np.stack([_cspec(A[:, :, k], fs_acc) for k in range(3)], axis=1)   # [n, 3, F]
    Pa = (np.abs(Ac) ** 2).sum(axis=1)
    sel = np.flatnonzero(band)[::COH_STEP]

    fh = (hr / 60.0)[:, None]
    near = lambda fc: np.abs(f[None, :] - fc) <= HALF_BW
    Pb = (P * band).sum(axis=1)
    Ps = (P * (band & (near(fh) | near(2 * fh)))).sum(axis=1)
    snr = 10 * np.log10(Ps / np.maximum(Pb - Ps, 1e-12 * Pb))

    pk = (f >= 0.5) & (f <= 3.5)
    f_hat = f[pk][np.argmax(P[:, pk], axis=1)]
    fa = f[band][np.argmax(Pa[:, band], axis=1)][:, None]
    p_acc = (P * (band & (near(fa) | near(2 * fa)))).sum(axis=1) / Pb
    return {
        "a_rms": a_rms, "snr_db": snr, "err": np.abs(60 * f_hat - hr),
        "p_acc": p_acc, "f_acc": fa[:, 0], "hr": hr.astype(np.float64),
        "Xc": Xc[:, sel].astype(np.complex64), "Ac": Ac[:, :, sel].astype(np.complex64),
    }
