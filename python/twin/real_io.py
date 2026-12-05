"""Read the public datasets PPG-DaLiA and WESAD (Empatica E4 wrist device, RespiBAN chest device).

The pickle files are opened with a restricted unpickler that only allows NumPy arrays and
basic Python types.
"""
from __future__ import annotations

import io
import pickle
from pathlib import Path

import numpy as np

E4_FS = {"ppg": 64.0, "acc": 32.0, "eda": 4.0, "temp": 4.0, "ecg": 700.0}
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
            raise pickle.UnpicklingError(f"class not allowed: {module}.{name}")
        return super().find_class(module, name)


def _load_pickle(root: str | Path, subj: int) -> dict:
    p = Path(root) / f"S{subj}" / f"S{subj}.pkl"
    with open(p, "rb") as f:
        return _SafeUnpickler(io.BytesIO(f.read()), encoding="latin1").load()


def _wrist_and_chest(d: dict, subj: int) -> dict:
    w, c = d["signal"]["wrist"], d["signal"]["chest"]
    f32 = lambda a: np.asarray(a, dtype=np.float32)
    return {
        "id": subj,
        "fs": dict(E4_FS),
        "ppg": f32(w["BVP"]).reshape(-1, 1),
        "acc": f32(w["ACC"]).reshape(-1, 3),       # 1/64 g
        "eda": f32(w["EDA"]).reshape(-1, 1),       # uS
        "temp": f32(w["TEMP"]).reshape(-1, 1),     # degC
        "ecg": f32(c["ECG"]).reshape(-1, 1),       # 700 Hz
    }


def subject_ids(root: str | Path) -> list[int]:
    return sorted(int(p.name[1:]) for p in Path(root).glob("S*") if p.is_dir() and p.name[1:].isdigit())


def load_dalia(root: str | Path, subj: int) -> dict:
    """One PPG-DaLiA subject. hr is the reference of the dataset: ECG-derived, 8 s windows, 2 s shift (bpm)."""
    d = _load_pickle(root, subj)
    r = _wrist_and_chest(d, subj)
    r["hr"] = np.asarray(d["label"], dtype=np.float32).ravel()
    r["activity"] = np.asarray(d["activity"]).ravel().astype(np.int64)      # 4 Hz, see config.DALIA_ACT
    r["rpeaks"] = np.asarray(d["rpeaks"]).ravel()
    return r


def load_wesad(root: str | Path, subj: int) -> dict:
    """One WESAD subject. WESAD has no heart rate label; it is derived from the chest ECG (twin/ecg.py)."""
    d = _load_pickle(root, subj)
    r = _wrist_and_chest(d, subj)
    r["label"] = np.asarray(d["label"]).ravel().astype(np.int64)            # 700 Hz, see config.WESAD_LABELS
    return r
