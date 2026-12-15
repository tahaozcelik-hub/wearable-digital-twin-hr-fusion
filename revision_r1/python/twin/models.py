"""Kalp hizi kestirimi icin 1D-CNN'ler.

  single : tek girisli (erken fuzyon). Tum modaliteler 100 Hz'e getirilip kanal olarak yigilir.
  late   : cok girisli, gec fuzyon. Her hizli modalite kendi hizinda ayri govdede islenir,
           ozet vektorleri birlestirilir.
  mid    : cok girisli, ara fuzyon. Modaliteye ozgu kokler PPG (100 Hz) ve ivmeyi (50 Hz) ortak
           25 Hz'lik ozellik haritasina getirir; haritalar birlestirilip ortak govdede islenir.
Yavas modaliteler (EDA, sicaklik; 4 Hz) cok girisli modellerde kucuk dallardan vektor olarak girer.
Normalizasyon GroupNorm'dur: yigin istatistigi tasimaz, simulasyondan gercege aktarimda kaymaz.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

FAST = {"ppg": 1, "acc": 3}        # modalite -> kanal sayisi
SLOW = ("eda", "temp")
HR_MEAN, HR_SCALE = 90.0, 40.0


def conv(cin: int, cout: int, k: int, s: int = 1) -> nn.Sequential:
    return nn.Sequential(nn.Conv1d(cin, cout, k, s, padding=k // 2, bias=False), nn.GroupNorm(8, cout), nn.GELU())


class ResStage(nn.Module):
    def __init__(self, cin: int, cout: int, k: int = 7):
        super().__init__()
        self.c1 = conv(cin, cout, k)
        self.c2 = nn.Sequential(nn.Conv1d(cout, cout, k, padding=k // 2, bias=False), nn.GroupNorm(8, cout))
        self.skip = nn.Identity() if cin == cout else nn.Conv1d(cin, cout, 1, bias=False)
        self.pool = nn.MaxPool1d(2)

    def forward(self, x):
        return self.pool(F.gelu(self.c2(self.c1(x)) + self.skip(x)))


class Trunk(nn.Module):
    """[B, w0, 200] -> [B, 2*w3]  (ortalama + en buyuk havuzlama)."""

    def __init__(self, widths):
        super().__init__()
        self.stages = nn.Sequential(*[ResStage(a, b) for a, b in zip(widths[:-1], widths[1:])])
        self.out_dim = 2 * widths[-1]

    def forward(self, x):
        x = self.stages(x)
        return torch.cat([x.mean(2), x.amax(2)], dim=1)


class TCNBlock(nn.Module):
    """Genlesmeli artik blok: iki evrisim (cekirdek k, genlesme d), havuzlama yok."""

    def __init__(self, ch: int, k: int, d: int):
        super().__init__()
        pad = d * (k // 2)
        self.c1 = nn.Sequential(nn.Conv1d(ch, ch, k, padding=pad, dilation=d, bias=False), nn.GroupNorm(8, ch), nn.GELU())
        self.c2 = nn.Sequential(nn.Conv1d(ch, ch, k, padding=pad, dilation=d, bias=False), nn.GroupNorm(8, ch))

    def forward(self, x):
        return F.gelu(self.c2(self.c1(x)) + x)


class TCNTrunk(nn.Module):
    """Zamansal evrisim agi govdesi: sabit cozunurluk (25 Hz), genlesme 1-2-4-8-16, cikista ortalama + en buyuk havuzlama."""

    def __init__(self, cin: int, ch: int, k: int = 5, dil=(1, 2, 4, 8, 16)):
        super().__init__()
        self.inp = nn.Identity() if cin == ch else conv(cin, ch, 1)
        self.blocks = nn.Sequential(*[TCNBlock(ch, k, d) for d in dil])
        self.out_dim = 2 * ch

    def forward(self, x):
        x = self.blocks(self.inp(x))
        return torch.cat([x.mean(2), x.amax(2)], dim=1)


def stem(mod: str, width: int) -> nn.Sequential:
    """Modaliteye ozgu kok: cikis 25 Hz'de 200 ornek."""
    if mod == "ppg":                                   # 100 Hz, 800 ornek
        return nn.Sequential(conv(1, width, 15, 2), conv(width, width, 9, 2))
    return nn.Sequential(conv(3, width, 9, 1), conv(width, width, 9, 2))      # ivme: 50 Hz, 400 ornek


class SlowBranch(nn.Module):
    def __init__(self, width: int = 16):
        super().__init__()
        self.net = nn.Sequential(conv(1, width, 5), conv(width, width, 5))
        self.out_dim = width

    def forward(self, x):
        return self.net(x).mean(2)


class HRNet(nn.Module):
    def __init__(self, kind: str = "mid", mods=("ppg", "acc", "eda", "temp"), arch: str = "cnn"):
        super().__init__()
        assert kind in ("single", "late", "mid") and ("ppg" in mods or kind == "single") and arch in ("cnn", "tcn")
        self.kind, self.mods, self.arch = kind, tuple(mods), arch
        tcn = arch == "tcn"
        self.fast = [m for m in self.mods if m in FAST]
        self.slow = [m for m in self.mods if m in SLOW]
        if kind == "single":
            cin = sum(FAST[m] for m in self.fast) + len(self.slow)
            self.stem = nn.Sequential(conv(cin, 64, 15, 2), conv(64, 64, 9, 2))
            self.trunk = TCNTrunk(64, 128) if tcn else Trunk((64, 96, 128, 192))
            d = self.trunk.out_dim
        else:
            self.slow_br = nn.ModuleDict({m: SlowBranch() for m in self.slow})
            if kind == "mid":
                self.stems = nn.ModuleDict({m: stem(m, 32) for m in self.fast})
                self.trunk = TCNTrunk(32 * len(self.fast), 128) if tcn else Trunk((32 * len(self.fast), 96, 128, 192))
                d = self.trunk.out_dim
            else:
                self.stems = nn.ModuleDict({m: stem(m, 48) for m in self.fast})
                self.trunks = nn.ModuleDict({m: TCNTrunk(48, 88) if tcn else Trunk((48, 64, 96, 128)) for m in self.fast})
                d = sum(t.out_dim for t in self.trunks.values())
            d += 16 * len(self.slow)
        self.head = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 1))

    def forward(self, x: dict) -> torch.Tensor:
        if self.kind == "single":
            n = x["ppg"].shape[-1]
            parts = [x[m] if x[m].shape[-1] == n else F.interpolate(x[m], size=n, mode="linear", align_corners=False)
                     for m in self.fast + self.slow]
            z = self.trunk(self.stem(torch.cat(parts, dim=1)))
        else:
            if self.kind == "mid":
                z = self.trunk(torch.cat([self.stems[m](x[m]) for m in self.fast], dim=1))
            else:
                z = torch.cat([self.trunks[m](self.stems[m](x[m])) for m in self.fast], dim=1)
            if self.slow:
                z = torch.cat([z] + [self.slow_br[m](x[m]) for m in self.slow], dim=1)
        return HR_MEAN + HR_SCALE * self.head(z).squeeze(1)      # bpm
