"""Compare the motion artefact of the simulation with PPG-DaLiA.

    python python/calib_compare.py --sim data/sim_calib

Windows are binned by dynamic acceleration (a_rms). In each bin the heart rate SNR, the share of
power locked to the acceleration, the spectral peak error and the coherence with acceleration are
compared between real and simulated data. The values in P.cal (matlab/device_params.m) were set
with this comparison.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from twin.config import CACHE, DALIA, DALIA_ACT, SIM_ACT
from twin.metrics import multiple_coherence, window_metrics
from twin.real_io import load_dalia, subject_ids
from twin.sim_io import load_sim_record

DALIA_METRICS = CACHE / "dalia_metrics.npz"
EDGES = np.array([0, 0.01, 0.02, 0.04, 0.08, 0.15, 0.30, 0.60, np.inf])
RUN = SIM_ACT.index("run")


def dalia_metrics() -> dict:
    if DALIA_METRICS.exists():
        return dict(np.load(DALIA_METRICS))
    parts = []
    for s in subject_ids(DALIA):
        r = load_dalia(DALIA, s)
        acc = r["acc"].astype(np.float64)
        if np.median(np.linalg.norm(acc, axis=1)) > 8:        # raw E4 unit is 1/64 g
            acc = acc / 64.0
        n = min(len(r["hr"]), int((len(r["ppg"]) / 64.0 - 8.0) // 2.0) + 1)
        t0 = 2.0 * np.arange(n)
        m = window_metrics(r["ppg"][:, 0], 64.0, acc, 32.0, t0, r["hr"][:n].astype(np.float64))
        ai = np.round((t0 + 4.0) * 4.0).astype(int).clip(0, len(r["activity"]) - 1)
        m["act"] = r["activity"][ai]
        m["subj"] = np.full(n, s)
        parts.append(m)
        print(f"  PPG-DaLiA S{s}: {n} windows", flush=True)
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    DALIA_METRICS.parent.mkdir(parents=True, exist_ok=True)
    np.savez(DALIA_METRICS, **out)
    return out


def sim_metrics(sim_dir: Path) -> dict:
    parts = []
    for f in sorted(sim_dir.glob("sim_s*_r*.mat")):
        r = load_sim_record(f)
        dur = len(r["ppg"]) / r["fs"]["ppg"]
        t0 = np.arange(6.0, dur - 8.0, 2.0)
        bt = r["beat_t"]
        hr = np.array([60.0 / np.mean(np.diff(bt[(bt >= t) & (bt < t + 8.0)])) for t in t0])
        m = window_metrics(r["ppg"][:, 0], r["fs"]["ppg"], r["acc"].astype(np.float64) / 4096.0, r["fs"]["acc"], t0, hr)
        li = np.round((t0 + 4.0) * r["lab_fs"]).astype(int).clip(0, len(r["act"]) - 1)
        m["act"] = r["act"][li]
        m["subj"] = np.full(len(t0), r["subject"])
        parts.append(m)
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def coherence_by(m: dict, mask: np.ndarray) -> float:
    """Multiple coherence per subject, averaged with the window counts as weights."""
    num = den = 0.0
    for s in np.unique(m["subj"][mask]):
        k = mask & (m["subj"] == s)
        if k.sum() >= 60:
            num += k.sum() * multiple_coherence(m["Xc"][k], m["Ac"][k])
            den += k.sum()
    return num / den if den else float("nan")


def binned(m: dict) -> np.ndarray:
    """Per acceleration bin: n, SNR median and quartiles, p_acc median, MAE, share of errors > 10 bpm, coherence."""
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


def print_activities(m: dict, names: list[str]) -> None:
    print("dynamic acceleration by activity (g)   [25%  median  75%]   windows")
    for i, nm in enumerate(names):
        k = m["act"] == i
        if k.any():
            print(f"  {nm:12s} {np.percentile(m['a_rms'][k], 25):6.3f} {np.median(m['a_rms'][k]):6.3f} "
                  f"{np.percentile(m['a_rms'][k], 75):6.3f}   {k.sum():6d}   median SNR {np.median(m['snr_db'][k]):5.1f} dB"
                  f"   p_acc {np.median(m['p_acc'][k]):4.2f}   coherence {coherence_by(m, k):4.2f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", type=Path, required=True, help="folder with simulated records")
    a = ap.parse_args()

    R = dalia_metrics()
    print(f"\nPPG-DaLiA: {len(R['hr'])} windows")
    print_activities(R, DALIA_ACT)
    S = sim_metrics(a.sim)
    print(f"\nSimulation ({a.sim.name}): {len(S['hr'])} windows")
    print_activities(S, SIM_ACT)

    br = binned(R)
    keep = S["act"] != RUN                                    # running is not in PPG-DaLiA
    bs = binned({k: v[keep] for k, v in S.items()})
    fmt = lambda r: (f"{int(r[0]):6d}  {r[1]:5.1f} ({r[2]:5.1f},{r[3]:5.1f})  {r[4]:4.2f} {r[5]:5.1f} {r[6]:4.2f} {r[7]:4.2f}"
                     if np.isfinite(r[1]) else f"{int(r[0]):6d}  " + " " * 42)
    print("\nacceleration (g)   |        PPG-DaLiA                              |        simulation (without running)")
    print("                   |     n   SNR[dB] (quartiles)  p_acc  MAE  >10  coh |     n   SNR[dB] (quartiles)  p_acc  MAE  >10  coh")
    for i in range(len(EDGES) - 1):
        print(f"  {EDGES[i]:4.2f}-{EDGES[i + 1]:4.2f}        | {fmt(br[i])} | {fmt(bs[i])}")
    ok = np.isfinite(br[:, 1]) & np.isfinite(bs[:, 1])
    print(f"\nmedian SNR difference per bin, simulation - real (dB): {np.round(bs[ok, 1] - br[ok, 1], 1)}")
    print(f"p_acc difference: {np.round(bs[ok, 4] - br[ok, 4], 2)}")
    print(f"coherence difference: {np.round(bs[ok, 7] - br[ok, 7], 2)}")


if __name__ == "__main__":
    main()
