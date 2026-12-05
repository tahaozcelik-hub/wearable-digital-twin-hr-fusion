"""Independent zero-shot test on WESAD: the cross-validation models are evaluated without any change.

    python python/eval_wesad.py

WESAD is used neither to calibrate the simulation nor to select models or hyperparameters. The
reference heart rate is derived from the chest ECG (twin/ecg.py). The statistical unit is the
subject (n = 15): the subject MAE is averaged over all runs (folds x seeds); model pairs are
compared with the paired Wilcoxon test and Holm adjustment.
Output: runs/hr_wesad/summary.json, runs/hr_wesad/pred/<model>_f<fold>_s<seed>.npy
"""
from __future__ import annotations

import itertools
import json

import numpy as np
import torch

from twin.config import HR_BINS, MODELS, RUNS, WESAD, WESAD_LABELS, WESAD_NPZ
from twin.data import WindowSet
from twin.engine import DEVICE, build_model, checkpoints, load_weights, predict
from twin.prep import build_wesad_cache, ensure_cache
from twin.stats import boot_ci, holm, wilcoxon_p

OUT = RUNS / "hr_wesad"


def main() -> None:
    ws = WindowSet(ensure_cache(WESAD_NPZ, build_wesad_cache, WESAD), DEVICE)
    idx = torch.arange(len(ws), device=DEVICE)
    hr, act, subj = ws.hr.cpu().numpy(), ws.act, ws.subj
    ids = np.unique(subj)
    (OUT / "pred").mkdir(parents=True, exist_ok=True)
    print(f"WESAD: {len(ids)} subjects, {len(hr)} windows ({len(hr) * 2 / 3600:.1f} h) | median HR {np.median(hr):.1f} bpm")

    R, base = {}, None
    for name in MODELS:
        runs = checkpoints(name)
        if not runs:
            continue
        r = {"run": [], "bias": [], "r": [], "subj": [], "pred": [], "act": [], "bin": []}
        model = build_model(name)
        for ck in runs:
            load_weights(model, ck)
            p, b = predict(model, ws, idx)
            base = b if base is None else base
            np.save(OUT / "pred" / f"{name}_{ck.parent.name}.npy", p.astype(np.float32))
            e = p - hr
            r["run"].append(np.abs(e).mean())
            r["bias"].append(e.mean())
            r["r"].append(np.corrcoef(p, hr)[0, 1])
            r["subj"].append([np.abs(e[subj == s]).mean() for s in ids])
            r["act"].append([np.abs(e[act == k]).mean() for k in range(len(WESAD_LABELS))])
            r["bin"].append([(e[m].mean(), np.abs(e[m]).mean()) if m.any() else (np.nan, np.nan)
                             for m in ((hr >= lo) & (hr < hi) for lo, hi in HR_BINS)])
            r["pred"].append(p)
        r["n_runs"] = len(runs)
        r["subj"] = np.mean(r["subj"], axis=0)
        r["ens"] = float(np.abs(np.mean(r["pred"], axis=0) - hr).mean())
        del r["pred"]
        R[name] = r
        print(f"  {name}: {len(runs)} runs evaluated", flush=True)
    names = list(R)
    eb = np.abs(base - hr)
    base_subj = np.array([eb[subj == s].mean() for s in ids])

    ms = lambda v: f"{np.mean(v):5.2f} +- {np.std(v):4.2f}"
    print(f"\n{'model':13s} {'MAE (runs)':>13s} {'subject MAE (n=15)':>18s} {'bias':>8s} {'r':>6s} {'ensemble':>8s}")
    for m in names:
        r = R[m]
        print(f"{m:13s} {ms(r['run'])} {ms(r['subj']):>18s} {np.mean(r['bias']):+8.2f} {np.mean(r['r']):6.3f} {r['ens']:8.2f}")
    print(f"spectral peak reference: MAE {eb.mean():.2f} | subject {ms(base_subj)} bpm")

    rows = []
    for a, b in itertools.combinations(names, 2):
        d = R[a]["subj"] - R[b]["subj"]
        rows.append({"a": a, "b": b, "diff": float(d.mean()), "ci": boot_ci(d), "p": wilcoxon_p(d),
                     "a_better": int((d < 0).sum()), "n": len(d)})
    for row, pa in zip(rows, holm(np.array([row["p"] for row in rows]))):
        row["p_holm"] = float(pa)
    print("\nPer subject (n=15): MAE difference A - B (bpm; negative = A better), 95% bootstrap CI, Wilcoxon p (Holm)")
    for w in rows:
        print(f"  {w['a']:12s} - {w['b']:12s} {w['diff']:+6.2f} [{w['ci'][0]:+5.2f}, {w['ci'][1]:+5.2f}]  p = {w['p']:.2e}  "
              f"p_Holm = {w['p_holm']:.2e}  A better: {w['a_better']}/{w['n']}")

    print(f"\nMAE by protocol condition (bpm; mean over runs)\n{'model':13s} " + " ".join(f"{a[:10]:>10s}" for a in WESAD_LABELS))
    for m in names:
        print(f"{m:13s} " + " ".join(f"{v:10.1f}" for v in np.mean(R[m]["act"], axis=0)))
    print(f"{'(windows)':13s} " + " ".join(f"{int((act == k).sum()):10d}" for k in range(len(WESAD_LABELS))))
    print(f"\nBias / MAE by reference heart rate range (bpm; mean over runs)\n{'model':13s} "
          + " ".join(f"{f'{lo}-{hi}':>13s}" for lo, hi in HR_BINS))
    for m in names:
        print(f"{m:13s} " + " ".join(f"{b:+6.1f}/{e:5.1f} " for b, e in np.mean(R[m]["bin"], axis=0)))
    print(f"{'(windows)':13s} " + " ".join(f"{int(((hr >= lo) & (hr < hi)).sum()):13d}" for lo, hi in HR_BINS))

    out = {"n_windows": int(len(hr)), "subjects": ids.tolist(), "hr_bins": HR_BINS, "labels": WESAD_LABELS,
           "baseline_fft": {"mae": float(eb.mean()), "subject_mae": base_subj.tolist()},
           "per_model": {m: {"n_runs": R[m]["n_runs"], "run_mae": [float(v) for v in R[m]["run"]],
                             "run_bias": [float(v) for v in R[m]["bias"]], "pearson": float(np.mean(R[m]["r"])),
                             "subject_mae": R[m]["subj"].tolist(), "ensemble_mae": R[m]["ens"],
                             "by_label": dict(zip(WESAD_LABELS, np.mean(R[m]["act"], axis=0).tolist())),
                             "by_hr_bin": np.mean(R[m]["bin"], axis=0).tolist()} for m in names},
           "pairwise": rows}
    (OUT / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\nwritten: {OUT / 'summary.json'}")


if __name__ == "__main__":
    main()
