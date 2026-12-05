"""Convert the simulated and the real data to one window cache format.

Cache format (npz): continuous signals at the device rates and the start index of each window.
  ppg  [Np]     green PPG, band-pass 0.5-4 Hz, 100 Hz
  acc  [Na, 3]  acceleration (g), 50 Hz
  eda  [Ns]     skin conductance (uS), 4 Hz
  temp [Ns]     skin temperature (degC), 4 Hz
  i_ppg, i_acc, i_slow [W]  start index of each window in the signal arrays
  hr [W] reference heart rate (bpm), act [W] activity code, subj [W] subject
Window: 8 s (800 / 400 / 32 samples), 2 s shift.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from .ecg import detect_rpeaks, window_hr
from .real_io import load_dalia, load_wesad, subject_ids
from .sim_io import load_sim_record, make_windows

FS = {"ppg": 100.0, "acc": 50.0, "slow": 4.0}
WIN = {"ppg": 800, "acc": 400, "slow": 32}
_SOS = butter(2, (0.5, 4.0), btype="bandpass", fs=FS["ppg"], output="sos")


class _Cache:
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
        self.sig["ppg"].append(ppg.astype(np.float32))
        self.sig["acc"].append(acc.astype(np.float32))
        self.sig["eda"].append(eda.astype(np.float32))
        self.sig["temp"].append(temp.astype(np.float32))
        self.off["ppg"] += len(ppg)
        self.off["acc"] += len(acc)
        self.off["slow"] += n_slow

    def save(self, out: Path):
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out, **{k: np.concatenate(v) for k, v in self.sig.items()},
                 **{k: np.concatenate(v) for k, v in self.win.items()})


def ensure_cache(npz: Path, build, source: Path) -> Path:
    """Build the cache file with build(source, npz) if it does not exist."""
    if not npz.exists():
        print(f"Building {npz.name} from {source} ...", flush=True)
        build(source, npz)
    return npz


def _e4_signals(r: dict) -> tuple[np.ndarray, np.ndarray]:
    """Resample the Empatica E4 PPG (64 Hz) and acceleration (32 Hz) to the device rates."""
    ppg = sosfiltfilt(_SOS, resample_poly(r["ppg"][:, 0].astype(np.float64), 25, 16))
    a = r["acc"].astype(np.float64)
    if np.median(np.linalg.norm(a, axis=1)) > 8:              # raw E4 unit is 1/64 g
        a = a / 64.0
    return ppg, resample_poly(a, 25, 16, axis=0)


def build_sim_cache(sim_dir: Path, out: Path) -> None:
    cache = _Cache()
    files = sorted(Path(sim_dir).glob("sim_s*_r*.mat"))
    if not files:
        raise FileNotFoundError(f"no simulated records in {sim_dir}")
    for i, f in enumerate(files):
        r = load_sim_record(f)
        w = make_windows(r)
        cache.add(ppg=sosfiltfilt(_SOS, r["ppg"][:, 0].astype(np.float64)),
                  acc=r["acc"] / 4096.0,                               # +-8 g, 16 bit
                  eda=r["eda"][:, 0] * (100.0 / 65536.0),              # 100 uS full scale, 16 bit
                  temp=r["temp"][:, 0] * 0.0078125,
                  t0=w["t0"], hr=w["hr"], act=w["act"], subj=r["subject"], rr=w["rr"], spo2=w["spo2"])
        if (i + 1) % 400 == 0:
            print(f"  simulation {i + 1}/{len(files)}", flush=True)
    cache.save(out)


def build_dalia_cache(root: Path, out: Path) -> None:
    cache = _Cache()
    for s in subject_ids(root):
        r = load_dalia(root, s)
        ppg, a = _e4_signals(r)
        t0 = 2.0 * np.arange(len(r["hr"]))
        ai = np.round((t0 + 4.0) * 4.0).astype(int).clip(0, len(r["activity"]) - 1)
        cache.add(ppg=ppg, acc=a, eda=r["eda"][:, 0], temp=r["temp"][:, 0], t0=t0,
                  hr=r["hr"].astype(np.float32), act=r["activity"][ai], subj=s)
        print(f"  PPG-DaLiA S{s}", flush=True)
    cache.save(out)


def build_wesad_cache(root: Path, out: Path) -> None:
    """Wrist signals get the PPG-DaLiA preprocessing; the reference heart rate comes from the chest ECG."""
    cache = _Cache()
    for s in subject_ids(root):
        r = load_wesad(root, s)
        ppg, a = _e4_signals(r)
        dur = len(r["ecg"]) / 700.0
        t0 = 2.0 * np.arange(int((dur - 8.0) // 2.0) + 1)
        hr, _ = window_hr(detect_rpeaks(r["ecg"], 700.0) / 700.0, t0)
        lab = r["label"][np.round((t0 + 4.0) * 700.0).astype(int).clip(0, len(r["label"]) - 1)].clip(max=5)
        cache.add(ppg=ppg, acc=a, eda=r["eda"][:, 0], temp=r["temp"][:, 0], t0=t0, hr=hr, act=lab, subj=s)
        ok = np.isfinite(hr)
        print(f"  WESAD S{s}: {dur / 60:5.1f} min | valid windows {ok.mean():6.1%} | mean HR {np.nanmean(hr):5.1f} bpm", flush=True)
    cache.save(out)
