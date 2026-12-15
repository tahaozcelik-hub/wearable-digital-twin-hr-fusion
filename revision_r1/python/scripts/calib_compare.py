"""Simulasyonun hareket artefaktini PPG-DaLiA ile karsilastirir.

    python -I scripts/calib_compare.py --sim ../data/sim_calib/it0 [--fig ../figures/calib_it0.png]

Pencereler dinamik ivme siddetine (a_rms) gore kutulanir; her kutuda gercek ve sentetik
verinin SNR, ivmeye kilitli guc payi ve spektral-tepe hatasi karsilastirilir.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402

from twin.metrics import multiple_coherence, window_metrics  # noqa: E402
from twin.real_io import dalia_ids, load_dalia  # noqa: E402
from twin.sim_io import load_sim_record  # noqa: E402

ROOT = HERE.parent.parent
DALIA = ROOT / "data" / "real" / "ppg_dalia" / "PPG_FieldStudy"
CACHE = ROOT / "data" / "cache" / "dalia_metrics_v2.npz"
EDGES = np.array([0, 0.01, 0.02, 0.04, 0.08, 0.15, 0.30, 0.60, np.inf])
DALIA_ACT = ["gecis", "oturma", "merdiven", "langirt", "bisiklet", "araba", "yemek", "yuruyus", "calisma"]
SIM_ACT = ["dinlenme", "yuruyus", "kosu", "el", "merdiven", "bisiklet", "araba", "masa"]


def dalia_metrics() -> dict:
    if CACHE.exists():
        return dict(np.load(CACHE))
    parts = []
    for s in dalia_ids(DALIA):
        r = load_dalia(DALIA, s)
        acc = r["acc"].astype(np.float64)
        if np.median(np.linalg.norm(acc, axis=1)) > 8:        # ham E4 birimi: 1/64 g
            acc = acc / 64.0
        n = min(len(r["hr"]), int((len(r["ppg"]) / 64.0 - 8.0) // 2.0) + 1)
        t0 = 2.0 * np.arange(n)
        m = window_metrics(r["ppg"][:, 0], 64.0, acc, 32.0, t0, r["hr"][:n].astype(np.float64))
        ai = np.round((t0 + 4.0) * 4.0).astype(int).clip(0, len(r["activity"]) - 1)
        m["act"] = r["activity"][ai]
        m["subj"] = np.full(n, s)
        parts.append(m)
        print(f"  DaLiA S{s}: {n} pencere", flush=True)
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, **out)
    return out


def sim_metrics(sim_dir: Path, step: int = 1) -> dict:
    parts = []
    for f in sorted(sim_dir.glob("*.mat"))[::step]:
        r = load_sim_record(f)
        dur = len(r["ppg"]) / r["fs"]["ppg"]
        t0 = np.arange(6.0, dur - 8.0, 2.0)
        bt = r["beat_t"]
        hr = np.array([60.0 / np.mean(np.diff(bt[(bt >= t) & (bt < t + 8.0)])) for t in t0])
        m = window_metrics(r["ppg"][:, 0], r["fs"]["ppg"], r["acc"].astype(np.float64) / 4096.0,
                           r["fs"]["acc"], t0, hr)
        li = np.round((t0 + 4.0) * r["lab_fs"]).astype(int).clip(0, len(r["act"]) - 1)
        m["act"] = r["act"][li]
        m["subj"] = np.full(len(t0), r["subject"])
        parts.append(m)
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def coherence_by(m: dict, mask: np.ndarray) -> float:
    """Denek bazinda coklu tutarlilik, pencere sayisiyla agirlikli ortalama."""
    num = den = 0.0
    for s_ in np.unique(m["subj"][mask]):
        k = mask & (m["subj"] == s_)
        if k.sum() >= 60:
            num += k.sum() * multiple_coherence(m["Xc"][k], m["Ac"][k]); den += k.sum()
    return num / den if den else float("nan")


def binned(m: dict) -> np.ndarray:
    b = np.digitize(m["a_rms"], EDGES) - 1
    rows = []
    for i in range(len(EDGES) - 1):
        k = b == i
        if k.sum() < 20:
            rows.append([k.sum()] + [np.nan] * 7)
            continue
        q = np.percentile(m["snr_db"][k], [25, 50, 75])
        rows.append([k.sum(), q[1], q[0], q[2], np.median(m["p_acc"][k]), m["err"][k].mean(), (m["err"][k] > 10).mean(), coherence_by(m, k)])
    return np.array(rows, dtype=float)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", type=Path)
    ap.add_argument("--fig", type=Path)
    a = ap.parse_args()

    R = dalia_metrics()
    print(f"\nPPG-DaLiA: {len(R['hr'])} pencere")
    print("etkinlik bazinda dinamik ivme (g)   [%25  medyan  %75]   pencere")
    for i, nm in enumerate(DALIA_ACT):
        k = R["act"] == i
        print(f"  {nm:9s} {np.percentile(R['a_rms'][k], 25):6.3f} {np.median(R['a_rms'][k]):6.3f} "
              f"{np.percentile(R['a_rms'][k], 75):6.3f}   {k.sum():6d}   SNR medyan {np.median(R['snr_db'][k]):5.1f} dB"
              f"   p_acc {np.median(R['p_acc'][k]):4.2f}   ivme tutarliligi {coherence_by(R, k):4.2f}")
    S = None
    if a.sim:
        S = sim_metrics(a.sim)
        print(f"\nSimulasyon ({a.sim.name}): {len(S['hr'])} pencere")
        for i, nm in enumerate(SIM_ACT):
            k = S["act"] == i
            if k.any():
                print(f"  {nm:9s} {np.percentile(S['a_rms'][k], 25):6.3f} {np.median(S['a_rms'][k]):6.3f} "
                      f"{np.percentile(S['a_rms'][k], 75):6.3f}   {k.sum():6d}   SNR medyan {np.median(S['snr_db'][k]):5.1f} dB"
                      f"   p_acc {np.median(S['p_acc'][k]):4.2f}   ivme tutarliligi {coherence_by(S, k):4.2f}")

    br = binned(R)
    if S is not None:
        keep = S["act"] != 2                      # kosu DaLiA'da yok; kutu karsilastirmasina girmez
        bs = binned({k: v[keep] for k, v in S.items()})
    else:
        bs = np.full_like(br, np.nan)
    print("\nivme kutusu (g)    |        GERCEK (DaLiA)                         |        SIMULASYON (kosu haric)")
    print("                   |     n   SNR[dB] (ceyrekler)  p_acc  MAE  >10  coh |     n   SNR[dB] (ceyrekler)  p_acc  MAE  >10  coh")
    for i in range(len(EDGES) - 1):
        fmt = lambda r: (f"{int(r[0]):6d}  {r[1]:5.1f} ({r[2]:5.1f},{r[3]:5.1f})  {r[4]:4.2f} {r[5]:5.1f} {r[6]:4.2f} {r[7]:4.2f}"
                         if np.isfinite(r[1]) else f"{int(r[0]):6d}  " + " " * 42)
        print(f"  {EDGES[i]:4.2f}-{EDGES[i + 1]:4.2f}        | {fmt(br[i])} | {fmt(bs[i])}")
    if S is not None:
        ok = np.isfinite(br[:, 1]) & np.isfinite(bs[:, 1])
        print(f"\nSNR medyan farki (sim - gercek), kutu bazinda [dB]: {np.round(bs[ok, 1] - br[ok, 1], 1)}")
        print(f"p_acc farki (sim - gercek): {np.round(bs[ok, 4] - br[ok, 4], 2)}")
        print(f"ivme tutarliligi farki (sim - gercek): {np.round(bs[ok, 7] - br[ok, 7], 2)}")

    if a.fig and S is not None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        x = np.arange(len(EDGES) - 1)
        lab = [f"{EDGES[i]:.2f}-{EDGES[i + 1]:.2f}" for i in x]
        fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
        for b, nm, c in ((br, "PPG-DaLiA", "#2a78d6"), (bs, "Simulasyon", "#1baf4e")):
            ax[0].errorbar(x, b[:, 1], yerr=[b[:, 1] - b[:, 2], b[:, 3] - b[:, 1]], marker="o", capsize=3, label=nm, color=c)
            ax[1].plot(x, b[:, 4], marker="o", label=nm, color=c)
            ax[2].plot(x, b[:, 5], marker="o", label=nm, color=c)
        for a_, t in zip(ax, ("Kalp hizi SNR (medyan, ceyrekler) [dB]", "Ivmeye kilitli guc payi (medyan)",
                              "Spektral tepe kestiricisi MAE [bpm]")):
            a_.set_title(t); a_.set_xticks(x); a_.set_xticklabels(lab, rotation=30)
            a_.set_xlabel("dinamik ivme [g]"); a_.grid(alpha=0.3); a_.legend()
        fig.tight_layout()
        a.fig.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(a.fig, dpi=110)
        print(f"sekil: {a.fig}")


if __name__ == "__main__":
    main()
