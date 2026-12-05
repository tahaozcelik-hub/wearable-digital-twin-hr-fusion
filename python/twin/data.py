"""Windowing on the GPU: the continuous signals stay in memory and batches are gathered by index."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .prep import WIN


class WindowSet:
    def __init__(self, npz: str | Path, device: torch.device):
        d = np.load(npz)
        t = lambda k: torch.from_numpy(d[k]).to(device)
        self.ppg, self.acc, self.eda, self.temp = t("ppg"), t("acc"), t("eda"), t("temp")
        self.i_ppg, self.i_acc, self.i_slow = t("i_ppg"), t("i_acc"), t("i_slow")
        self.hr = t("hr")
        self.act, self.subj = d["act"].astype(np.int64), d["subj"].astype(np.int64)
        self.device = device
        self._ar = {k: torch.arange(n, device=device) for k, n in WIN.items()}

    def __len__(self) -> int:
        return len(self.hr)

    def indices(self, subjects) -> torch.Tensor:
        return torch.from_numpy(np.flatnonzero(np.isin(self.subj, list(subjects)))).to(self.device)

    def batch(self, idx: torch.Tensor, train: bool = False) -> tuple[dict, torch.Tensor]:
        """Return x[modality] = [B, C, L] (normalised) and hr [B] (bpm)."""
        b = len(idx)
        ppg = self.ppg[self.i_ppg[idx][:, None] + self._ar["ppg"]]                       # [B, 800]
        ppg = (ppg - ppg.mean(1, keepdim=True)) / (ppg.std(1, keepdim=True) + 1e-6)
        acc = self.acc[self.i_acc[idx][:, None] + self._ar["acc"]].transpose(1, 2)       # [B, 3, 400] (g)
        acc = (acc - acc.mean(2, keepdim=True)) * 2.0
        sl = self.i_slow[idx][:, None] + self._ar["slow"]
        eda = torch.log1p(self.eda[sl].clamp_min(0)) - 1.0                               # [B, 32]
        temp = (self.temp[sl] - 32.0) / 3.0

        if train:                                                                        # augmentation for sim-to-real transfer
            ppg = ppg * (torch.randint(0, 2, (b, 1), device=self.device) * 2 - 1)        # polarity
            acc = torch.bmm(random_orthogonal(b, self.device), acc)                      # device orientation
            acc = acc * (0.8 + 0.45 * torch.rand(b, 1, 1, device=self.device))
            eda = eda + 0.3 * torch.randn(b, 1, device=self.device)
            temp = temp + 0.25 * torch.randn(b, 1, device=self.device)
        x = {"ppg": ppg[:, None, :], "acc": acc, "eda": eda[:, None, :], "temp": temp[:, None, :]}
        return x, self.hr[idx]


def random_orthogonal(b: int, device: torch.device) -> torch.Tensor:
    """Uniform random [b, 3, 3] matrices on O(3): random unit quaternion and random reflection.

    The orientation of the device on the wrist and the arm (left or right) are treated as unknown.
    """
    q = torch.nn.functional.normalize(torch.randn(b, 4, device=device), dim=1)
    w, x, y, z = q.unbind(1)
    r = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                     2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], dim=1).view(b, 3, 3)
    return r * (torch.randint(0, 2, (b, 1, 1), device=device) * 2 - 1).float()


def spectral_peak_hr(ppg: torch.Tensor, fs: float = 100.0) -> torch.Tensor:
    """Classical reference: largest spectral peak of the PPG window in 0.5-3.5 Hz (bpm)."""
    x = ppg[:, 0, :] * torch.hann_window(ppg.shape[-1], device=ppg.device)
    n = 8192
    p = torch.fft.rfft(x, n).abs()
    f = torch.fft.rfftfreq(n, 1 / fs).to(ppg.device)
    m = (f >= 0.5) & (f <= 3.5)
    return 60.0 * f[m][p[:, m].argmax(1)]
