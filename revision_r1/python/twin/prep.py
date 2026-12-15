"""Simulasyon ve PPG-DaLiA verisini ortak bir pencere onbellegine donusturur.

Ortak bicim (npz) -- cihaz hizlarinda surekli sinyaller + pencere baslangic indeksleri:
  ppg  [Np]    yesil PPG, 0.5-4 Hz bant geciren, 100 Hz
  acc  [Na,3]  ivme (g), 50 Hz
  eda  [Ns]    deri iletkenligi (uS), 4 Hz
  temp [Ns]    deri sicakligi (degC), 4 Hz
  i_ppg, i_acc, i_slow [W]  her pencerenin sinyal dizilerindeki baslangic indeksi
  hr [W] referans kalp hizi (bpm), act [W] etkinlik kodu, subj [W] denek
Pencere: 8 s (800 / 400 / 32 ornek), 2 s kaydirma.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from .ecg import detect_rpeaks, window_hr
from .real_io import dalia_ids, load_dalia, load_wesad, wesad_ids
from .sim_io import load_sim_record, make_windows

FS = {"ppg": 100.0, "acc": 50.0, "slow": 4.0}
WIN = {"ppg": 800, "acc": 400, "slow": 32}
WIN_S = [8.0]                                        # pencere suresi (s); set_window ile degisir


def set_window(win_s: float) -> None:
    """Pencere suresini degistirir (pencere ablasyonu). WIN sozlugu yerinde guncellenir; WindowSet olusturulmadan once cagrilir."""
    WIN_S[0] = float(win_s)
    WIN.update({k: int(round(win_s * FS[k])) for k in WIN})


def win_tag() -> str:
    return "" if WIN_S[0] == 8.0 else f"_w{WIN_S[0]:g}"
_SOS = butter(2, (0.5, 4.0), btype="bandpass", fs=FS["ppg"], output="sos")


class _Acc:
    def __init__(self):
        self.sig = {k: [] for k in ("ppg", "acc", "eda", "temp")}
        self.off = {"ppg": 0, "acc": 0, "slow": 0}
        self.win = {k: [] for k in ("i_ppg", "i_acc", "i_slow", "hr", "act", "subj", "rr", "spo2")}

    def add(self, ppg, acc, eda, temp, t0, hr, act, subj, rr=None, spo2=None):
        n_slow = min(len(eda), len(temp))
        eda, temp = eda[:n_slow], temp[:n_slow]
        ok = ((np.round(t0 * FS["ppg"]).astype(int) + WIN["ppg"] <= len(ppg))
              & (np.round(t0 * FS["acc"]).astype(int) + WIN["acc"] <= len(acc))
              & (np.round(t0 * FS["slow"]).astype(int) + WIN["slow"] <= n_slow) & np.isfinite(hr))
        t0 = t0[ok]
        self.win["i_ppg"].append(self.off["ppg"] + np.round(t0 * FS["ppg"]).astype(np.int64))
        self.win["i_acc"].append(self.off["acc"] + np.round(t0 * FS["acc"]).astype(np.int64))
        self.win["i_slow"].append(self.off["slow"] + np.round(t0 * FS["slow"]).astype(np.int64))
        self.win["hr"].append(hr[ok].astype(np.float32))
        self.win["act"].append(act[ok].astype(np.int16))
        self.win["subj"].append(np.full(ok.sum(), subj, dtype=np.int32))
        nan = np.full(ok.sum(), np.nan, dtype=np.float32)
        self.win["rr"].append(nan if rr is None else rr[ok].astype(np.float32))
        self.win["spo2"].append(nan if spo2 is None else spo2[ok].astype(np.float32))
        self.sig["ppg"].append(ppg.astype(np.float32)); self.sig["acc"].append(acc.astype(np.float32))
        self.sig["eda"].append(eda.astype(np.float32)); self.sig["temp"].append(temp.astype(np.float32))
        self.off["ppg"] += len(ppg); self.off["acc"] += len(acc); self.off["slow"] += n_slow

    def save(self, out: Path):
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, **{k: np.concatenate(v) for k, v in self.sig.items()},
                 **{k: np.concatenate(v) for k, v in self.win.items()})


def build_sim_cache(sim_dir: Path, out: Path) -> None:
    acc_ = _Acc()
    files = sorted(Path(sim_dir).glob("sim_s*_r*.mat"))
    for i, f in enumerate(files):
        r = load_sim_record(f)
        w = make_windows(r, win_s=WIN_S[0])
        acc_.add(ppg=sosfiltfilt(_SOS, r["ppg"][:, 0].astype(np.float64)),
                 acc=r["acc"] / 4096.0,                               # +-8 g, 16 bit
                 eda=r["eda"][:, 0] * (100.0 / 65536.0),              # 100 uS tam olcek, 16 bit
                 temp=r["temp"][:, 0] * 0.0078125,
                 t0=w["t0"], hr=w["hr"], act=w["act"], subj=r["subject"], rr=w["rr"], spo2=w["spo2"])
        if (i + 1) % 400 == 0:
            print(f"  sim {i + 1}/{len(files)}", flush=True)
    acc_.save(out)


def build_dalia_cache(root: Path, out: Path) -> None:
    acc_ = _Acc()
    for s in dalia_ids(root):
        r = load_dalia(root, s)
        ppg = sosfiltfilt(_SOS, resample_poly(r["ppg"][:, 0].astype(np.float64), 25, 16))     # 64 -> 100 Hz
        a = r["acc"].astype(np.float64)
        if np.median(np.linalg.norm(a, axis=1)) > 8:                                           # ham E4 birimi 1/64 g
            a = a / 64.0
        a = resample_poly(a, 25, 16, axis=0)                                                   # 32 -> 50 Hz
        win = WIN_S[0]
        if win == 8.0:                                   # veri setinin kendi etiketi (8 s pencere, 2 s kaydirma)
            t0 = 2.0 * np.arange(len(r["hr"]))
            hr = r["hr"].astype(np.float32)
        else:                                            # diger pencere sureleri: veri setinin R tepelerinden, WESAD ile ayni yontem
            dur = len(r["ecg"]) / 700.0
            t0 = 2.0 * np.arange(int((dur - win) // 2.0) + 1)
            hr, _ = window_hr(np.sort(r["rpeaks"].astype(np.float64)) / 700.0, t0, win)
        ai = np.round((t0 + win / 2) * 4.0).astype(int).clip(0, len(r["activity"]) - 1)
        acc_.add(ppg=ppg, acc=a, eda=r["eda"][:, 0], temp=r["temp"][:, 0], t0=t0,
                 hr=hr, act=r["activity"][ai], subj=s)
        print(f"  DaLiA S{s}", flush=True)
    acc_.save(out)


def build_wesad_cache(root: Path, out: Path) -> None:
    """WESAD: bileklik sinyalleri DaLiA ile ayni on islemeden gecer; referans kalp hizi gogus EKG'sinden turetilir."""
    acc_ = _Acc()
    for s in wesad_ids(root):
        r = load_wesad(root, s)
        ppg = sosfiltfilt(_SOS, resample_poly(r["ppg"][:, 0].astype(np.float64), 25, 16))     # 64 -> 100 Hz
        a = r["acc"].astype(np.float64)
        if np.median(np.linalg.norm(a, axis=1)) > 8:                                           # ham E4 birimi 1/64 g
            a = a / 64.0
        a = resample_poly(a, 25, 16, axis=0)                                                   # 32 -> 50 Hz
        dur = len(r["ecg"]) / 700.0
        win = WIN_S[0]
        t0 = 2.0 * np.arange(int((dur - win) // 2.0) + 1)
        hr, _ = window_hr(detect_rpeaks(r["ecg"], 700.0) / 700.0, t0, win)
        lab = r["label"][np.round((t0 + win / 2) * 700.0).astype(int).clip(0, len(r["label"]) - 1)].clip(max=5)
        acc_.add(ppg=ppg, acc=a, eda=r["eda"][:, 0], temp=r["temp"][:, 0], t0=t0, hr=hr, act=lab, subj=s)
        ok = np.isfinite(hr)
        print(f"  WESAD S{s}: {dur / 60:5.1f} dk | gecerli pencere {ok.mean():6.1%} | HR ort. {np.nanmean(hr):5.1f} "
              f"(%1-%99: {np.nanpercentile(hr, 1):.0f}-{np.nanpercentile(hr, 99):.0f}) bpm", flush=True)
    acc_.save(out)
