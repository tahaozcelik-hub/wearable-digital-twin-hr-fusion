"""Subject splits, model construction and batched prediction."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .config import CV, MODELS
from .data import WindowSet, spectral_peak_hr
from .models import HRNet

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def autocast() -> torch.autocast:
    return torch.autocast(DEVICE.type, dtype=torch.float16, enabled=DEVICE.type == "cuda")


def cv_split(fold: int, n_folds: int = 5, n_val: int = 30, seed: int = 0) -> dict:
    """Subject-wise k-fold split of the 200 simulated subjects: 40 test / 30 validation / 130 training."""
    p = np.random.RandomState(seed).permutation(np.arange(1, 201))
    folds = np.array_split(p, n_folds)
    rest = np.concatenate([folds[(fold + i) % n_folds] for i in range(1, n_folds)])
    return {"train": sorted(rest[n_val:].tolist()), "val": sorted(rest[:n_val].tolist()), "test": sorted(folds[fold].tolist())}


def build_model(name: str) -> HRNet:
    kind, mods = MODELS[name]
    return HRNet(kind, tuple(mods.split(","))).to(DEVICE)


def checkpoints(name: str) -> list[Path]:
    """Weights of all cross-validation runs of a model (folds x seeds)."""
    return sorted((CV / name).glob("f*_s*/model.pt"))


def load_weights(model: HRNet, path: Path) -> None:
    model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))


@torch.no_grad()
def predict(model: HRNet, ws: WindowSet, idx: torch.Tensor, bs: int = 4096) -> tuple[np.ndarray, np.ndarray]:
    """Heart rate predicted by the model and by the spectral peak reference (bpm)."""
    model.eval()
    out, base = [], []
    for i in range(0, len(idx), bs):
        x, _ = ws.batch(idx[i:i + bs])
        with autocast():
            out.append(model(x).float())
        base.append(spectral_peak_hr(x["ppg"]))
    return torch.cat(out).cpu().numpy(), torch.cat(base).cpu().numpy()
