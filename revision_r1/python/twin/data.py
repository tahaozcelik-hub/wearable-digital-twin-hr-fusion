"""GPU uzerinde pencereleme: surekli sinyaller bellekte tutulur, yigin indeksle toplanir (DataLoader yok)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .prep import WIN

MODS = ("ppg", "acc", "eda", "temp")


class WindowSet:
    def __init__(self, npz: str | Path, device: torch.device):
        d = np.load(npz)
        t = lambda k, dt=None: torch.from_numpy(d[k] if dt is None else d[k].astype(dt)).to(device)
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
        """Donus: x[mod] = [B, C, L] (normalize edilmis), hr [B] (bpm)."""
        b = len(idx)
        ppg = self.ppg[self.i_ppg[idx][:, None] + self._ar["ppg"]]                       # [B, 800]
        ppg = (ppg - ppg.mean(1, keepdim=True)) / (ppg.std(1, keepdim=True) + 1e-6)
        acc = self.acc[self.i_acc[idx][:, None] + self._ar["acc"]].transpose(1, 2)       # [B, 3, 400] (g)
        acc = (acc - acc.mean(2, keepdim=True)) * 2.0
        sl = self.i_slow[idx][:, None] + self._ar["slow"]
        eda = torch.log1p(self.eda[sl].clamp_min(0)) - 1.0                               # [B, 32]
        temp = (self.temp[sl] - 32.0) / 3.0

        if train:                                                                        # sim-to-real icin artirma
            ppg = ppg * (torch.randint(0, 2, (b, 1), device=self.device) * 2 - 1)        # polarite
            acc = torch.bmm(random_orthogonal(b, self.device), acc)                      # rastgele eksen donusu/yansimasi
            acc = acc * (0.8 + 0.45 * torch.rand(b, 1, 1, device=self.device))
            eda = eda + 0.3 * torch.randn(b, 1, device=self.device)
            temp = temp + 0.25 * torch.randn(b, 1, device=self.device)
        x = {"ppg": ppg[:, None, :], "acc": acc, "eda": eda[:, None, :], "temp": temp[:, None, :]}
        return x, self.hr[idx]


def random_orthogonal(b: int, device: torch.device) -> torch.Tensor:
    """O(3) uzerinde duzgun dagilimli [b, 3, 3] matrisler: rastgele birim kuaterniyon + rastgele yansima.

    Cihazin bilekteki yonelimi ve sag/sol kol bilinmez varsayilir. (Yiginli QR ayrisimi GPU'da ~20 ms surdugu
    icin kapali bicim kullanilir.)
    """
    q = torch.nn.functional.normalize(torch.randn(b, 4, device=device), dim=1)
    w, x, y, z = q.unbind(1)
    r = torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                     2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], dim=1).view(b, 3, 3)
    return r * (torch.randint(0, 2, (b, 1, 1), device=device) * 2 - 1).float()


def spectral_peak_hr(ppg: torch.Tensor, fs: float = 100.0) -> torch.Tensor:
    """Klasik referans: z-skorlu PPG penceresinin 0.5-3.5 Hz'deki en buyuk spektral tepesi (bpm)."""
    x = ppg[:, 0, :] * torch.hann_window(ppg.shape[-1], device=ppg.device)
    n = 8192
    p = torch.fft.rfft(x, n).abs()
    f = torch.fft.rfftfreq(n, 1 / fs).to(ppg.device)
    m = (f >= 0.5) & (f <= 3.5)
    return 60.0 * f[m][p[:, m].argmax(1)]
