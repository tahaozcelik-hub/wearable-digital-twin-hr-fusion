"""Check and summarise a simulated dataset and write its record index (manifest.csv).

    python python/summarize_sim.py --sim data/sim_train
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from twin.config import SIM_ACT
from twin.sim_io import MODALITIES, load_sim_record, make_windows

ADC_MAX = {"ppg": 2**19 - 1, "ecg": 2**17 - 1, "acc": 2**15 - 1, "eda": 2**16 - 1}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", type=Path, required=True, help="folder with simulated records")
    a = ap.parse_args()

    files = sorted(a.sim.glob("sim_s*_r*.mat"))
    rows, hr, rr, act = [], [], [], []
    for i, f in enumerate(files):
        r = load_sim_record(f)
        w = make_windows(r)
        sat = {k: float((np.abs(r[k]) >= ADC_MAX[k]).mean()) for k in ADC_MAX}
        rows.append({
            "file": f.name, "subject": r["subject"], "record": int(f.stem.split("_r")[1]),
            "duration_s": round(len(r["ppg"]) / r["fs"]["ppg"], 1), "n_windows": len(w["hr"]), "age": r["age"], "fitz": r["fitz"],
            "spo2": round(r["spo2"], 2), "hr_min": float(np.nanmin(w["hr"])), "hr_max": float(np.nanmax(w["hr"])),
            "sat_ppg": sat["ppg"] + float((r["ppg"] <= 0).mean()), "sat_ecg": sat["ecg"], "sat_acc": sat["acc"], "sat_eda": sat["eda"],
            "finite": all(np.isfinite(r[k]).all() for k in MODALITIES), "nan_labels": int(np.isnan(w["hr"]).sum()),
        })
        hr.append(w["hr"])
        rr.append(w["rr"])
        act.append(w["act"])
        if (i + 1) % 400 == 0:
            print(f"  {i + 1}/{len(files)} records read", flush=True)

    with open(a.sim / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    hr, rr, act = np.concatenate(hr), np.concatenate(rr), np.concatenate(act)
    col = lambda k: np.array([row[k] for row in rows])
    subj, spo2 = col("subject"), col("spo2")
    ids, first, count = np.unique(subj, return_index=True, return_counts=True)
    q = lambda x: np.round(np.nanpercentile(x, [1, 25, 50, 75, 99]), 1)
    bad = int((~col("finite") | (col("nan_labels") > 0)).sum())

    print(f"\nrecords: {len(rows)} | subjects: {len(ids)} | total: {col('duration_s').sum() / 3600:.1f} h | windows: {len(hr)}")
    print(f"records per subject: {count.min()}-{count.max()}")
    print(f"bad records (non-finite values or missing labels): {bad}")
    print(f"HR  [bpm]         1/25/50/75/99%: {q(hr)}")
    print(f"RR  [breaths/min] 1/25/50/75/99%: {q(rr)}")
    print(f"SpO2 [%] per record: min {spo2.min():.1f}, median {np.median(spo2):.1f}, max {spo2.max():.1f}; "
          f"share of records below 94: {(spo2 < 94).mean():.2f}")
    print("share of windows by activity: " + ", ".join(f"{n} {100 * (act == i).mean():.0f}%" for i, n in enumerate(SIM_ACT)))
    print("subjects by Fitzpatrick type: " + ", ".join(f"{k}:{v}" for k, v in zip(*np.unique(col("fitz")[first], return_counts=True))))
    print("mean ADC saturation ratio: " + " | ".join(f"{k} {col('sat_' + k).mean():.5f}" for k in ADC_MAX))
    print(f"index: {a.sim / 'manifest.csv'}")


if __name__ == "__main__":
    main()
