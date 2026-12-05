"""1D-CNNs for heart rate estimation.

  early : one input. All modalities are brought to 100 Hz and stacked as channels.
  mid   : one stem per fast modality brings PPG (100 Hz) and acceleration (50 Hz) to a common
          25 Hz feature map; the maps are concatenated and processed by a shared trunk.
  late  : each fast modality has its own stem and trunk; the summary vectors are concatenated.
In the mid and late networks the slow modalities (EDA and temperature, 4 Hz) enter as vectors
from small branches. Normalisation is GroupNorm, which keeps no batch statistics.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

FAST = {"ppg": 1, "acc": 3}        # modality -> channels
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
    """[B, C, 200] -> [B, 2 * widths[-1]] by residual stages and mean + max pooling."""

    def __init__(self, widths):
        super().__init__()
        self.stages = nn.Sequential(*[ResStage(a, b) for a, b in zip(widths[:-1], widths[1:])])
        self.out_dim = 2 * widths[-1]

    def forward(self, x):
        x = self.stages(x)
        return torch.cat([x.mean(2), x.amax(2)], dim=1)


def stem(mod: str, width: int) -> nn.Sequential:
    """Modality stem with a 25 Hz, 200-sample output."""
    if mod == "ppg":                                   # 100 Hz, 800 samples
        return nn.Sequential(conv(1, width, 15, 2), conv(width, width, 9, 2))
    return nn.Sequential(conv(3, width, 9, 1), conv(width, width, 9, 2))      # acceleration: 50 Hz, 400 samples


class SlowBranch(nn.Module):
    def __init__(self, width: int = 16):
        super().__init__()
        self.net = nn.Sequential(conv(1, width, 5), conv(width, width, 5))
        self.out_dim = width

    def forward(self, x):
        return self.net(x).mean(2)


class HRNet(nn.Module):
    def __init__(self, kind: str = "mid", mods=("ppg", "acc", "eda", "temp")):
        super().__init__()
        assert kind in ("early", "mid", "late") and "ppg" in mods
        self.kind, self.mods = kind, tuple(mods)
        self.fast = [m for m in self.mods if m in FAST]
        self.slow = [m for m in self.mods if m in SLOW]
        if kind == "early":
            cin = sum(FAST[m] for m in self.fast) + len(self.slow)
            self.stem = nn.Sequential(conv(cin, 64, 15, 2), conv(64, 64, 9, 2))
            self.trunk = Trunk((64, 96, 128, 192))
            d = self.trunk.out_dim
        else:
            self.slow_br = nn.ModuleDict({m: SlowBranch() for m in self.slow})
            if kind == "mid":
                self.stems = nn.ModuleDict({m: stem(m, 32) for m in self.fast})
                self.trunk = Trunk((32 * len(self.fast), 96, 128, 192))
                d = self.trunk.out_dim
            else:
                self.stems = nn.ModuleDict({m: stem(m, 48) for m in self.fast})
                self.trunks = nn.ModuleDict({m: Trunk((48, 64, 96, 128)) for m in self.fast})
                d = sum(t.out_dim for t in self.trunks.values())
            d += 16 * len(self.slow)
        self.head = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 1))

    def forward(self, x: dict) -> torch.Tensor:
        if self.kind == "early":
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
