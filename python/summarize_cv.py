"""Summarise the cross-validation runs and compare the models statistically.

    python python/summarize_cv.py [model1 model2 ...]

The statistical unit is the subject:
  - Simulation: each subject is tested once per seed; the subject MAE is averaged over the seeds (n = 200).
  - PPG-DaLiA (zero-shot): the subject MAE is averaged over all runs (folds x seeds) (n = 15).
Model pairs are compared with the paired Wilcoxon signed-rank test; p values are Holm-adjusted.
Output: runs/hr_cv/summary.json
"""
from __future__ import annotations

import itertools
import json
import sys

import numpy as np

from twin.config import CV, DALIA_ACT, DALIA_NPZ, HR_BINS, MODELS, SIM_ACT, SIM_NPZ
from twin.stats import boot_ci, holm, wilcoxon_p


def group_mean(e: np.ndarray, g: np.ndarray, n: int) -> np.ndarray:
    c = np.bincount(g, minlength=n)
    return np.bincount(g, weights=e, minlength=n) / np.maximum(c, 1)


def by_hr_bin(e: np.ndarray, hr: np.ndarray) -> list:
    """(bias, MAE) of the signed errors e in each reference heart rate range."""
    return [(e[b].mean(), np.abs(e[b]).mean()) for b in ((hr >= lo) & (hr < hi) for lo, hi in HR_BINS)]


def main() -> None:
    names = sys.argv[1:] or [m for m in MODELS if (CV / m).is_dir()]
    sim, dal = np.load(SIM_NPZ), np.load(DALIA_NPZ)
    s_hr, s_act, s_subj = sim["hr"], sim["act"].astype(int), sim["subj"].astype(int)
    d_hr, d_act, d_subj = dal["hr"], dal["act"].astype(int), dal["subj"].astype(int)
    d_ids = np.unique(d_subj)

    runs: dict[str, dict] = {}
    for m in names:
        for d in sorted((CV / m).glob("f*_s*")):
            if (d / "metrics.json").exists() and (d / "pred.npz").exists():
                meta = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
                runs.setdefault(m, {})[(meta["fold"], meta["seed"])] = (meta, dict(np.load(d / "pred.npz")))
    names = [m for m in names if m in runs]
    common = sorted(set.intersection(*(set(runs[m]) for m in names)))
    seeds = sorted({k[1] for k in common})
    full_seeds = [s for s in seeds if sum(k[1] == s for k in common) == 5]
    print(f"models: {names}\ncommon runs: {len(common)} (fold, seed) | seeds with all 5 folds: {full_seeds}")

    R = {}
    for m in names:
        r = {"sim_run": [], "dal_run": [], "dal_r": [], "sim_r": [], "dal_subj": [], "dal_pred": [],
             "sim_act": [], "dal_act": [], "sim_bin": [], "dal_bin": [], "epoch": [], "params": None}
        s_sum, s_cnt = np.zeros(201), np.zeros(201)
        for k in common:
            meta, p = runs[m][k]
            r["params"] = meta["params"]
            i = p["sim_idx"]
            es, ed = p["sim_pred"] - s_hr[i], p["dalia_pred"] - d_hr
            r["sim_run"].append(np.abs(es).mean())
            r["dal_run"].append(np.abs(ed).mean())
            r["sim_r"].append(np.corrcoef(p["sim_pred"], s_hr[i])[0, 1])
            r["dal_r"].append(np.corrcoef(p["dalia_pred"], d_hr)[0, 1])
            r["dal_subj"].append([np.abs(ed[d_subj == s]).mean() for s in d_ids])
            r["dal_pred"].append(p["dalia_pred"])
            r["sim_act"].append(group_mean(np.abs(es), s_act[i], 8))
            r["dal_act"].append(group_mean(np.abs(ed), d_act, 9))
            r["sim_bin"].append(by_hr_bin(es, s_hr[i]))
            r["dal_bin"].append(by_hr_bin(ed, d_hr))
            r["epoch"].append(min(meta["history"], key=lambda h: h["sim_val_mae"])["epoch"])
            if k[1] in full_seeds:
                s_sum += np.bincount(s_subj[i], weights=np.abs(es), minlength=201)
                s_cnt += np.bincount(s_subj[i], minlength=201)
        r["sim_subj"] = (s_sum / np.maximum(s_cnt, 1))[1:] if full_seeds else None       # [200]
        r["dal_subj"] = np.mean(r["dal_subj"], axis=0)                                    # [15]
        r["dal_ens"] = float(np.abs(np.mean(r["dal_pred"], axis=0) - d_hr).mean())
        R[m] = r

    meta0 = runs[names[0]]
    base_sim = np.mean([meta0[k][0]["sim_test"]["baseline_fft_mae"] for k in common])
    base_dal = meta0[common[0]][0]["dalia_zero_shot"]["baseline_fft_mae"]

    ms = lambda v: f"{np.mean(v):5.2f} +- {np.std(v):4.2f}"
    print(f"\n{'model':13s} {'params':>6s} | {'sim MAE':>13s} {'sim subject':>13s} {'r':>5s} | {'DaLiA MAE':>13s} "
          f"{'DaLiA subject':>13s} {'r':>5s} {'ensemble':>8s} | best epoch")
    print(f"{'':13s} {'':6s} | {'(runs)':>13s} {'(n=200)':>13s} {'':5s} | {'(runs)':>13s} {'(n=15)':>13s}")
    for m in names:
        r = R[m]
        ss = ms(r["sim_subj"]) if r["sim_subj"] is not None else "      -      "
        print(f"{m:13s} {r['params'] / 1e6:5.2f}M | {ms(r['sim_run'])} {ss} {np.mean(r['sim_r']):5.3f} | "
              f"{ms(r['dal_run'])} {ms(r['dal_subj'])} {np.mean(r['dal_r']):5.3f} {r['dal_ens']:8.2f} | {np.mean(r['epoch']):.0f}")
    print(f"spectral peak reference: simulation {base_sim:.2f} | PPG-DaLiA {base_dal:.2f} bpm")

    pairs = list(itertools.combinations(names, 2))
    stats = []
    for key, title in (("sim_subj", "Simulation, per subject (n=200)"), ("dal_subj", "PPG-DaLiA, per subject (n=15)"),
                       ("dal_run", "PPG-DaLiA, per run (paired folds x seeds)")):
        if any(R[m][key] is None for m in names) or len(common) < 6 and key == "dal_run":
            continue
        rows = []
        for a, b in pairs:
            d = np.asarray(R[a][key]) - np.asarray(R[b][key])
            rows.append((a, b, float(d.mean()), boot_ci(d), wilcoxon_p(d), int((d < 0).sum()), len(d)))
        padj = holm(np.array([r[4] for r in rows]))
        print(f"\n{title}: MAE difference A - B (bpm; negative = A better), 95% bootstrap CI, Wilcoxon p (Holm)")
        for (a, b, dm, ci, p, nw, n), pa in zip(rows, padj):
            print(f"  {a:12s} - {b:12s} {dm:+6.2f} [{ci[0]:+5.2f}, {ci[1]:+5.2f}]  p = {p:.2e}  p_Holm = {pa:.2e}  A better: {nw}/{n}")
            stats.append({"level": key, "a": a, "b": b, "diff": dm, "ci": ci, "p": p, "p_holm": float(pa), "a_better": nw, "n": n})

    for key, acts, title in (("sim_act", SIM_ACT, "Simulation test"), ("dal_act", DALIA_ACT, "PPG-DaLiA zero-shot")):
        print(f"\n{title}: MAE by activity (bpm; mean over runs)\n{'model':13s} " + " ".join(f"{a[:8]:>8s}" for a in acts))
        for m in names:
            print(f"{m:13s} " + " ".join(f"{v:8.1f}" for v in np.mean(R[m][key], axis=0)))
    for key, title in (("sim_bin", "Simulation test"), ("dal_bin", "PPG-DaLiA zero-shot")):
        print(f"\n{title}: bias / MAE by reference heart rate range (bpm; mean over runs)\n{'model':13s} "
              + " ".join(f"{f'{lo}-{hi}':>13s}" for lo, hi in HR_BINS))
        for m in names:
            print(f"{m:13s} " + " ".join(f"{b:+6.1f}/{e:5.1f} " for b, e in np.mean(R[m][key], axis=0)))

    out = {"models": names, "runs": [list(k) for k in common], "baseline_fft": {"sim": float(base_sim), "dalia": float(base_dal)},
           "per_model": {m: {"params": R[m]["params"], "sim_run_mae": [float(v) for v in R[m]["sim_run"]],
                             "dalia_run_mae": [float(v) for v in R[m]["dal_run"]],
                             "sim_subject_mae": None if R[m]["sim_subj"] is None else R[m]["sim_subj"].tolist(),
                             "dalia_subject_mae": R[m]["dal_subj"].tolist(), "dalia_ensemble_mae": R[m]["dal_ens"],
                             "sim_by_activity": dict(zip(SIM_ACT, np.mean(R[m]["sim_act"], axis=0).tolist())),
                             "dalia_by_activity": dict(zip(DALIA_ACT, np.mean(R[m]["dal_act"], axis=0).tolist())),
                             "sim_by_hr_bin": np.mean(R[m]["sim_bin"], axis=0).tolist(),
                             "dalia_by_hr_bin": np.mean(R[m]["dal_bin"], axis=0).tolist()} for m in names},
           "hr_bins": HR_BINS, "pairwise": stats}
    (CV / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\nwritten: {CV / 'summary.json'}")


if __name__ == "__main__":
    main()
