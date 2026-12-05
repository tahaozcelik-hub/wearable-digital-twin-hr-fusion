"""Read and window the records produced by the Simulink device model.

The record format is defined in matlab/collect_record.m. Windowing follows the PPG-DaLiA
protocol: 8 s windows with a 2 s shift; the heart rate label is the mean of the R-R
intervals inside the window.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.io import loadmat

MODALITIES = ("ppg", "acc", "ecg", "eda", "temp")


def load_sim_record(path: str | Path) -> dict:
    m = loadmat(str(path), squeeze_me=True, struct_as_record=False)
    fs = {k: float(getattr(m["fs"], k)) for k in MODALITIES}
    lab, subj = m["lab"], m["subj"]
    return {
        "ppg": np.asarray(m["ppg"], dtype=np.float32).reshape(-1, 3),    # green, red, infrared (ADC counts)
        "acc": np.asarray(m["acc"], dtype=np.float32).reshape(-1, 3),    # x, y, z (ADC counts)
        "ecg": np.asarray(m["ecg"], dtype=np.float32).reshape(-1, 1),
        "eda": np.asarray(m["eda"], dtype=np.float32).reshape(-1, 1),
        "temp": np.asarray(m["temp"], dtype=np.float32).reshape(-1, 1),
        "fs": fs,
        "lab_fs": float(lab.fs),
        "hr": np.asarray(lab.hr, dtype=np.float32),        # instantaneous heart rate (bpm) at lab_fs
        "rr": np.asarray(lab.rr, dtype=np.float32),        # respiratory rate (breaths/min)
        "act": np.asarray(lab.act, dtype=np.int64),        # activity code, see config.SIM_ACT
        "beat_t": np.asarray(lab.beat_t, dtype=np.float64),
        "spo2": float(lab.spo2),
        "subject": int(subj.id),
        "fitz": int(subj.fitz),
        "age": int(subj.age),
    }


def make_windows(rec: dict, win_s: float = 8.0, hop_s: float = 2.0, skip_s: float = 6.0) -> dict:
    """Split a record into windows.

    skip_s is dropped from the start of the record (settling of the ECG high-pass filter).
    Returns one [n, channels, samples] array per modality and the window labels.
    """
    dur = min(len(rec[k]) / rec["fs"][k] for k in MODALITIES)
    starts = np.arange(skip_s, dur - win_s + 1e-9, hop_s)
    out: dict = {}
    for k in MODALITIES:
        fs = rec["fs"][k]
        n = int(round(win_s * fs))
        idx = np.round(starts * fs).astype(int)[:, None] + np.arange(n)[None, :]
        out[k] = np.transpose(rec[k][idx], (0, 2, 1)).copy()

    bt = rec["beat_t"]
    hr = np.full(len(starts), np.nan, dtype=np.float32)
    for i, t0 in enumerate(starts):
        b = bt[(bt >= t0) & (bt < t0 + win_s)]
        if len(b) >= 3:
            hr[i] = 60.0 / np.mean(np.diff(b))
    lfs = rec["lab_fs"]
    li = np.round(starts * lfs).astype(int)[:, None] + np.arange(int(round(win_s * lfs)))[None, :]
    li = np.clip(li, 0, len(rec["rr"]) - 1)
    out["hr"] = hr
    out["rr"] = rec["rr"][li].mean(axis=1)
    out["act"] = np.array([np.bincount(a, minlength=8).argmax() for a in rec["act"][li]])
    out["spo2"] = np.full(len(starts), rec["spo2"], dtype=np.float32)
    out["t0"] = starts
    return out
