"""Revision: classical acceleration-assisted heart rate tracker (no learning).

    python -I scripts/rev_tracker.py [--tune]

Method (a plain adaptation of the spectral tracker with Wiener filtering of Temko 2017; same class as Schaeck et al. 2017):
  1. Magnitude spectrum of the PPG and of the three acceleration axes in every 8 s window (0.5-3.5 Hz, resolution 0.73 bpm).
  2. Noise estimate: sum of the acceleration spectra, divided by its maximum and weighted by the movement level
     (g = a / (a + a_ref)); S_avg is the mean PPG spectrum of the last three windows. The Wiener gain is one of the two
     forms of Temko or their product: W1 = max(0, 1 - N / S_avg) (noise subtraction), W2 = S_avg / (S_avg + N); this choice
     is also made on simulated data.
  3. Peak tracking: largest peak within +-delta bpm of the previous estimate; if the estimate is kappa times weaker than
     the global peak of the spectrum for m consecutive windows, the tracker is re-initialised. The output is smoothed
     exponentially (beta).
The five design choices (delta, kappa, m, beta, form of the Wiener gain) are selected on simulated data only
(subjects 1-50); no real data are used.
Output: runs/revision_r1/tracker.json, runs/revision_r1/tracker_pred_<dataset>.npy
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from twin.data import WindowSet  # noqa: E402

ROOT = HERE.parent.parent
CACHE = ROOT / "data" / "cache"
OUT = ROOT / "runs" / "revision_r1"
NFFT, FS = 8192, 100.0
A_REF = 0.02                                             # g; dinlenimdeki dinamik ivmenin ustu
DEFAULT = {"delta": 10.0, "kappa": 2.0, "m": 5, "beta": 0.7}


@torch.no_grad()
def spectra(ws: WindowSet, bs: int = 2048):
    """Donus: S [N, F] PPG genlik spektrumu, A [N, F] ivme eksenlerinin toplam genlik spektrumu, a_rms [N] (g), f [F] (bpm)."""
    f = torch.fft.rfftfreq(NFFT, 1 / FS)
    band = (f >= 0.5) & (f <= 3.5)
    S, A, R = [], [], []
    for i in range(0, len(ws), bs):
        x, _ = ws.batch(torch.arange(i, min(i + bs, len(ws)), device=ws.device))
        p = x["ppg"][:, 0, :]
        S.append(torch.fft.rfft(p * torch.hann_window(p.shape[-1], device=p.device), NFFT).abs()[:, band].cpu())
        a = x["acc"] / 2.0                                # WindowSet ivmeyi ortalamasi alinmis ve 2 ile carpilmis verir
        R.append(a.var(dim=2).sum(dim=1).sqrt().cpu())
        sa = torch.fft.rfft(a * torch.hann_window(a.shape[-1], device=a.device), NFFT // 2).abs()   # 50 Hz: ayni frekans izgarasi
        A.append(sa[:, :, band[:sa.shape[-1]]].sum(dim=1).cpu())
    return torch.cat(S).numpy(), torch.cat(A).numpy(), torch.cat(R).numpy(), (60.0 * f[band]).numpy()


def records(ws: WindowSet) -> np.ndarray:
    """Pencere basina kayit numarasi: denek degisir ya da ardisik pencereler arasinda 10 s'den uzun bosluk olursa yeni kayit.
    (Simulasyon onbelleginde ardisik kayitlarin pencereleri arasi 14 s'dir; DaLiA'da atlanan tekil pencereler kaydi bolmez.)"""
    ip = ws.i_ppg.cpu().numpy()
    new = np.r_[True, (np.diff(ip) > 5 * 200) | (np.diff(ip) < 0) | (np.diff(ws.subj) != 0)]
    return np.cumsum(new) - 1


def track(S, A, a_rms, f, rec, delta, kappa, m, beta, wtype="ratio", use_acc=True) -> np.ndarray:
    out = np.empty(len(S), dtype=np.float32)
    Sn = S / (S.max(axis=1, keepdims=True) + 1e-12)
    N = A / (A.max(axis=1, keepdims=True) + 1e-12) * (a_rms / (a_rms + A_REF))[:, None] if use_acc else np.zeros_like(S)
    prev, weak, hist = np.nan, 0, []
    for t in range(len(S)):
        if t == 0 or rec[t] != rec[t - 1]:
            prev, weak, hist = np.nan, 0, []
        hist = (hist + [Sn[t]])[-3:]
        sm = np.mean(hist, axis=0)
        w2 = sm / (sm + N[t] + 1e-6)
        w1 = np.clip(1.0 - N[t] / (sm + 1e-6), 0.0, 1.0)
        c = Sn[t] * (w2 if wtype == "ratio" else w1 if wtype == "sub" else w1 * w2)
        g = int(np.argmax(c))
        if np.isnan(prev):
            est = f[g]
        else:
            lo, hi = np.searchsorted(f, prev - delta), np.searchsorted(f, prev + delta)
            k = lo + int(np.argmax(c[lo:max(hi, lo + 1)]))
            weak = weak + 1 if c[g] > kappa * c[k] else 0
            if weak >= m:                                 # iz kayboldu: genel tepeye don
                est, weak = f[g], 0
            else:
                est = prev + beta * (f[k] - prev)
        out[t] = prev = est
    return out


def subj_stats(pred, hr, subj) -> dict:
    ids = np.unique(subj)
    mae = np.array([np.abs(pred[subj == s] - hr[subj == s]).mean() for s in ids])
    mape = np.array([100 * (np.abs(pred[subj == s] - hr[subj == s]) / hr[subj == s]).mean() for s in ids])
    return {"ids": ids.tolist(), "mae": mae.tolist(), "mape": mape.tolist(), "mae_mean": float(mae.mean()), "mae_std": float(mae.std()),
            "mape_mean": float(mape.mean()), "mape_std": float(mape.std()), "pooled_mae": float(np.abs(pred - hr).mean()),
            "bias": float((pred - hr).mean())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--sets", default="sim,dalia,wesad")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    dev = torch.device(a.device)
    files = {"sim": "sim_hr_v2.npz", "dalia": "dalia_hr_v1.npz", "wesad": "wesad_hr_v1.npz", "spc": "spc2015_hr_v1.npz"}
    res_path = OUT / "tracker.json"
    R = json.loads(res_path.read_text()) if res_path.exists() else {}
    par = R.get("params", DEFAULT)
    if a.tune:
        ws = WindowSet(CACHE / files["sim"], dev)
        S, A, ar, f = spectra(ws)
        hr, rec = ws.hr.cpu().numpy(), records(ws)
        k = ws.subj <= 50
        S, A, ar, hr, rec, sj = S[k], A[k], ar[k], hr[k], rec[k], ws.subj[k]
        best = None
        for wtype, delta, kappa, m, beta in itertools.product(("ratio", "sub", "both"), (6.0, 10.0, 15.0), (1.5, 2.0, 3.0), (3, 5), (0.5, 1.0)):
            e = subj_stats(track(S, A, ar, f, rec, delta, kappa, m, beta, wtype), hr, sj)["mae_mean"]
            if best is None or e < best[0]:
                best = (e, {"delta": delta, "kappa": kappa, "m": m, "beta": beta, "wtype": wtype})
                print(f"  {best[1]} -> {e:.2f} bpm", flush=True)
        par = best[1]
        R["params"], R["tuning"] = par, {"data": "simulation, subjects 1-50", "mae": best[0]}
    print("parametreler:", par)
    for name in a.sets.split(","):
        if not (CACHE / files[name]).exists():
            continue
        ws = WindowSet(CACHE / files[name], dev)
        S, A, ar, f = spectra(ws)
        hr, rec = ws.hr.cpu().numpy(), records(ws)
        p = track(S, A, ar, f, rec, **par)
        p0 = track(S, A, ar, f, rec, **par, use_acc=False)
        np.save(OUT / f"tracker_pred_{name}.npy", p)
        R[name] = subj_stats(p, hr, ws.subj) | {"n_records": int(rec.max() + 1), "no_acc": subj_stats(p0, hr, ws.subj)}
        print(f"{name}: {rec.max() + 1} kayit | izleyici MAE {R[name]['mae_mean']:.2f} +- {R[name]['mae_std']:.2f} bpm, "
              f"MAPE {R[name]['mape_mean']:.1f}% | ivmesiz {R[name]['no_acc']['mae_mean']:.2f} bpm", flush=True)
        del ws
    res_path.write_text(json.dumps(R, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
