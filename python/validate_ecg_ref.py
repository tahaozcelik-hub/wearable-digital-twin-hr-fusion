"""Check the ECG-derived reference heart rate (twin/ecg.py) against the labels of PPG-DaLiA.

    python python/validate_ecg_ref.py

PPG-DaLiA provides the raw chest ECG, the authors' R peaks and their heart rate labels. Two chains
are compared with the labels:
  (a) the authors' R peaks with our window averaging    -> agreement of the definition
  (b) our R peak detector with our window averaging     -> the full chain
Chain (b) produces the reference heart rate for WESAD.
"""
from __future__ import annotations

import numpy as np

from twin.config import DALIA
from twin.ecg import detect_rpeaks, window_hr
from twin.real_io import load_dalia, subject_ids


def main() -> None:
    tot = {"a": [], "b": []}
    print(f"{'subj':>5s} {'windows':>8s} | {'(a) MAE':>8s} {'valid':>8s} | {'(b) MAE':>8s} {'p95':>6s} {'p99':>6s} {'>5 bpm':>7s} "
          f"{'valid':>8s} {'peak diff':>10s}")
    for s in subject_ids(DALIA):
        r = load_dalia(DALIA, s)
        t0 = 2.0 * np.arange(len(r["hr"]))
        ha, _ = window_hr(r["rpeaks"] / 700.0, t0)
        pk = detect_rpeaks(r["ecg"], 700.0)
        hb, _ = window_hr(pk / 700.0, t0)
        ea, eb = np.abs(ha - r["hr"]), np.abs(hb - r["hr"])
        ka, kb = np.isfinite(ea), np.isfinite(eb)
        tot["a"].append(ea[ka])
        tot["b"].append(eb[kb])
        print(f"S{s:<4d} {len(t0):8d} | {ea[ka].mean():8.3f} {ka.mean():8.1%} | {eb[kb].mean():8.3f} {np.percentile(eb[kb], 95):6.2f} "
              f"{np.percentile(eb[kb], 99):6.2f} {(eb[kb] > 5).mean():7.2%} {kb.mean():8.1%} {len(pk) - len(r['rpeaks']):+10d}", flush=True)
    for k, lab in (("a", "authors' R peaks"), ("b", "our R peak detector")):
        e = np.concatenate(tot[k])
        print(f"({k}) {lab}: MAE {e.mean():.3f} bpm | median {np.median(e):.3f} | p95 {np.percentile(e, 95):.2f} | "
              f"p99 {np.percentile(e, 99):.2f} | >5 bpm {(e > 5).mean():.2%}")


if __name__ == "__main__":
    main()
