"""Acik gercek veri setlerini okuma: BIDMC (PhysioNet), PPG-DaLiA (UCI) ve WESAD (Siegen Univ.).

Indirilen dosyalar guvenilmeyen veridir: DaLiA ve WESAD'in .pkl dosyalari yalnizca numpy
dizilerine ve temel Python tiplerine izin veren kisitli bir unpickler ile acilir.
"""
from __future__ import annotations

import io
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------- BIDMC

BIDMC_FS = 125.0


def bidmc_ids(root: str | Path) -> list[int]:
    return sorted(int(p.name.split("_")[1]) for p in (Path(root) / "bidmc_csv").glob("bidmc_*_Signals.csv"))


def load_bidmc(root: str | Path, rec_id: int) -> dict:
    """Bir BIDMC kaydi: 8 dk, 125 Hz PPG/EKG/solunum + 1 Hz monitor degerleri."""
    d = Path(root) / "bidmc_csv"
    sig = pd.read_csv(d / f"bidmc_{rec_id:02d}_Signals.csv", skipinitialspace=True)
    num = pd.read_csv(d / f"bidmc_{rec_id:02d}_Numerics.csv", skipinitialspace=True)
    sig.columns = [c.strip() for c in sig.columns]
    num.columns = [c.strip() for c in num.columns]
    col = lambda df, name: df[name].to_numpy(np.float32) if name in df else None
    return {
        "id": rec_id,
        "fs": BIDMC_FS,
        "ppg": col(sig, "PLETH"),
        "ecg": col(sig, "II"),
        "resp": col(sig, "RESP"),
        "hr": col(num, "HR"),          # 1 Hz, EKG'den
        "pulse": col(num, "PULSE"),    # 1 Hz, PPG'den
        "rr": col(num, "RESP"),        # 1 Hz, empedans solunumundan (soluk/dk)
        "spo2": col(num, "SpO2"),      # 1 Hz
        "leads": [c for c in sig.columns if c not in ("Time [s]", "RESP", "PLETH")],
    }


# --------------------------------------------------------------------------- PPG-DaLiA

DALIA_FS = {"ppg": 64.0, "acc": 32.0, "eda": 4.0, "temp": 4.0, "ecg": 700.0}
_ALLOWED = {
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "scalar"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("builtins", "dict"), ("builtins", "list"), ("builtins", "tuple"), ("builtins", "set"),
    ("builtins", "str"), ("builtins", "bytes"), ("builtins", "int"), ("builtins", "float"),
    ("builtins", "bool"), ("builtins", "complex"),
    ("__builtin__", "dict"), ("__builtin__", "list"), ("__builtin__", "str"), ("__builtin__", "unicode"),
    ("__builtin__", "int"), ("__builtin__", "long"), ("__builtin__", "float"), ("__builtin__", "bool"),
    ("copy_reg", "_reconstructor"), ("__builtin__", "object"),
    ("_codecs", "encode"),
}


class _SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) not in _ALLOWED:
            raise pickle.UnpicklingError(f"izin verilmeyen sinif: {module}.{name}")
        return super().find_class(module, name)


def dalia_ids(root: str | Path) -> list[int]:
    return sorted(int(p.name[1:]) for p in Path(root).glob("S*") if p.is_dir() and p.name[1:].isdigit())


def load_dalia(root: str | Path, subj: int) -> dict:
    """Bir PPG-DaLiA denegi. hr: 8 s pencere / 2 s kaydirma ile EKG'den turetilmis referans (bpm)."""
    p = Path(root) / f"S{subj}" / f"S{subj}.pkl"
    with open(p, "rb") as f:
        d = _SafeUnpickler(io.BytesIO(f.read()), encoding="latin1").load()
    w, c = d["signal"]["wrist"], d["signal"]["chest"]
    f32 = lambda a: np.asarray(a, dtype=np.float32)
    return {
        "id": subj,
        "fs": dict(DALIA_FS),
        "ppg": f32(w["BVP"]).reshape(-1, 1),
        "acc": f32(w["ACC"]).reshape(-1, 3),       # birim: 1/64 g
        "eda": f32(w["EDA"]).reshape(-1, 1),       # uS
        "temp": f32(w["TEMP"]).reshape(-1, 1),     # degC
        "ecg": f32(c["ECG"]).reshape(-1, 1),
        "hr": f32(d["label"]).ravel(),
        "activity": np.asarray(d["activity"]).ravel().astype(np.int64),   # 4 Hz
        "rpeaks": np.asarray(d["rpeaks"]).ravel(),
    }


# --------------------------------------------------------------------------- WESAD

WESAD_LABELS = ["gecis", "temel", "stres", "eglence", "meditasyon", "diger"]      # 5-7 kodlari "diger" olarak birlestirilir


def wesad_ids(root: str | Path) -> list[int]:
    return dalia_ids(root)


def load_wesad(root: str | Path, subj: int) -> dict:
    """Bir WESAD denegi (bileklik: Empatica E4, gogus: RespiBAN 700 Hz). Kalp hizi etiketi yoktur; EKG'den turetilir."""
    p = Path(root) / f"S{subj}" / f"S{subj}.pkl"
    with open(p, "rb") as f:
        d = _SafeUnpickler(io.BytesIO(f.read()), encoding="latin1").load()
    w, c = d["signal"]["wrist"], d["signal"]["chest"]
    f32 = lambda a: np.asarray(a, dtype=np.float32)
    return {
        "id": subj,
        "fs": dict(DALIA_FS),
        "ppg": f32(w["BVP"]).reshape(-1, 1),
        "acc": f32(w["ACC"]).reshape(-1, 3),       # birim: 1/64 g
        "eda": f32(w["EDA"]).reshape(-1, 1),       # uS
        "temp": f32(w["TEMP"]).reshape(-1, 1),     # degC
        "ecg": f32(c["ECG"]).reshape(-1, 1),       # 700 Hz
        "label": np.asarray(d["label"]).ravel().astype(np.int64),   # 700 Hz: 0 gecis, 1 temel, 2 stres, 3 eglence, 4 meditasyon
    }
