"""Revision: number of parameters, multiply-accumulate operations and receptive field of the network configurations.

    python -I scripts/rev_complexity.py
The multiply-accumulate (MAC) operations are counted for one 8 s window over the convolutional and fully connected layers.
The receptive field is computed analytically from kernel size, stride and dilation of the convolution/pooling stack; the
average + maximum pooling at the end of the trunk covers the whole window.
Output: runs/revision_r1/complexity.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from twin.models import HRNet  # noqa: E402

ROOT = HERE.parent.parent
ALL = ("ppg", "acc", "eda", "temp")
CFG = {"ppg_only": ("single", ("ppg",), "cnn"), "single_all": ("single", ALL, "cnn"), "mid_all": ("mid", ALL, "cnn"),
       "late_all": ("late", ALL, "cnn"), "mid_ppg_acc": ("mid", ("ppg", "acc"), "cnn"), "acc_only": ("single", ("acc",), "cnn"),
       "single_ppg_acc": ("single", ("ppg", "acc"), "cnn"),
       "tcn_single_all": ("single", ALL, "tcn"), "tcn_mid_all": ("mid", ALL, "tcn"), "tcn_late_all": ("late", ALL, "tcn")}


def macs(model: nn.Module, x: dict) -> float:
    tot = [0.0]

    def hook(m, inp, out):
        if isinstance(m, nn.Conv1d):
            tot[0] += out.shape[1] * out.shape[2] * (m.in_channels // m.groups) * m.kernel_size[0]
        elif isinstance(m, nn.Linear):
            tot[0] += m.in_features * m.out_features

    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv1d, nn.Linear))]
    with torch.no_grad():
        model.eval()(x)
    for h in hs:
        h.remove()
    return tot[0]


def rf(layers) -> int:
    """layers: (cekirdek, adim, genlesme) listesi -> giris orneklerinde alici alan."""
    r, j = 1, 1
    for k, s, d in layers:
        r += (k - 1) * d * j
        j *= s
    return r


def stack(seq: nn.Module) -> list:
    out = []
    for m in seq.modules():
        if isinstance(m, nn.Conv1d) and m.kernel_size[0] > 1:
            out.append((m.kernel_size[0], m.stride[0], m.dilation[0]))
        elif isinstance(m, nn.MaxPool1d):
            out.append((2, 2, 1))
    return out


def main() -> None:
    x = {"ppg": torch.randn(1, 1, 800), "acc": torch.randn(1, 3, 400), "eda": torch.randn(1, 1, 32), "temp": torch.randn(1, 1, 32)}
    R = {}
    for name, (kind, mods, arch) in CFG.items():
        m = HRNet(kind, mods, arch)
        r = {"params": sum(p.numel() for p in m.parameters()), "macs": macs(m, x)}
        if kind == "single":                               # tum girisler 100 Hz'e getirilir
            r["rf_s"] = {"input (100 Hz)": rf(stack(m.stem) + stack(m.trunk)) / 100.0}
        elif kind == "mid":
            r["rf_s"] = {mod: rf(stack(m.stems[mod]) + stack(m.trunk)) / (100.0 if mod == "ppg" else 50.0) for mod in m.fast}
        else:
            r["rf_s"] = {mod: rf(stack(m.stems[mod]) + stack(m.trunks[mod])) / (100.0 if mod == "ppg" else 50.0) for mod in m.fast}
        R[name] = r
        print(f"{name:16s} {r['params'] / 1e6:.3f} M | {r['macs'] / 1e6:7.1f} M MAC | alici alan (s): "
              + ", ".join(f"{k} {v:.2f}" for k, v in r["rf_s"].items()))
    out = ROOT / "runs" / "revision_r1" / "complexity.json"
    out.write_text(json.dumps(R, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
