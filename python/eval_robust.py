"""Robustness sweep: the cross-validation models on paired conditions in which one factor changes.

    python python/eval_robust.py

Data: matlab/run_robustness.m -> data/sim_robust/<condition>/ (subjects 201-240, not used for training).
The conditions are paired: heart rate, motion and scenario are identical; only the factor changes (skin
type, perfusion, strap, ambient light, LED power). The statistical unit is the subject: the subject MAE
is averaged over all runs (folds x seeds) and each condition is compared with the nominal condition by
the paired Wilcoxon test (Holm adjustment per model).
Output: runs/hr_robust/summary.json
"""
from __future__ import annotations

import csv
import json

import numpy as np
import torch

from twin.config import CACHE, CV, MODELS, RUNS, SIM_ROBUST
from twin.data import WindowSet
from twin.engine import DEVICE, build_model, checkpoints, load_weights, predict
from twin.prep import build_sim_cache, ensure_cache
from twin.stats import holm, wilcoxon_p

OUT = RUNS / "hr_robust"
MOVING = (1, 2, 4, 5)        # walk, run, stairs, cycle
REF = "early_all"
FACTOR = {"nominal": "nominal (mixed)", "fitz": "Fitzpatrick skin type", "pi": "perfusion index factor",
          "strap": "strap looseness factor", "amb": "ambient photocurrent (A)", "led": "DC photocurrent target (uA)",
          "worst": "combined worst case", "oldp": "earlier front-end values"}


def main() -> None:
    with open(SIM_ROBUST / "conditions.csv", newline="", encoding="utf-8") as f:
        conds = [c for c in csv.DictReader(f) if (SIM_ROBUST / c["name"]).is_dir()]
    W = {c["name"]: WindowSet(ensure_cache(CACHE / "robust" / f"{c['name']}.npz", build_sim_cache, SIM_ROBUST / c["name"]), DEVICE)
         for c in conds}
    ref = W["nominal"]
    hr, subj, act = ref.hr.cpu().numpy(), ref.subj, ref.act
    for n, w in W.items():
        assert len(w) == len(ref) and torch.equal(w.hr, ref.hr) and np.array_equal(w.subj, subj), f"condition not paired: {n}"
    ids = np.unique(subj)
    mov = np.isin(act, MOVING)
    idx = torch.arange(len(ref), device=DEVICE)
    print(f"{len(conds)} conditions | {len(ids)} subjects | {len(hr)} windows per condition ({len(hr) * 2 / 3600:.1f} h) | "
          f"share of windows with locomotion {mov.mean():.2f}")

    names = [m for m in MODELS if (CV / m).is_dir()]
    key = lambda: {c["name"]: [] for c in conds}
    R = {m: {"subj": key(), "mae": key(), "bias": key(), "still": key(), "mov": key()} for m in names}
    base = {}
    for m in names:
        model = build_model(m)
        r = R[m]
        for ck in checkpoints(m):
            load_weights(model, ck)
            for c in conds:
                n = c["name"]
                p, b = predict(model, W[n], idx)
                base.setdefault(n, float(np.abs(b - hr).mean()))
                e = p - hr
                r["subj"][n].append([np.abs(e[subj == s]).mean() for s in ids])
                r["mae"][n].append(np.abs(e).mean())
                r["bias"][n].append(e.mean())
                r["still"][n].append(np.abs(e[~mov]).mean())
                r["mov"][n].append(np.abs(e[mov]).mean())
        print(f"  {m} evaluated", flush=True)

    out = {"conditions": conds, "subjects": ids.tolist(), "n_windows": int(len(hr)), "baseline_fft": base, "per_model": {}}
    for m in names:
        r = R[m]
        sm = {c: np.mean(v, axis=0) for c, v in r["subj"].items()}                    # [subjects]
        rows = []
        for c in conds:
            n = c["name"]
            d = sm[n] - sm["nominal"]
            p = wilcoxon_p(d) if np.any(d != 0) else float("nan")
            rows.append({"name": n, "factor": c["factor"], "level": float(c["level"]), "mae": float(np.mean(r["mae"][n])),
                         "mae_run_std": float(np.std(r["mae"][n])), "subject_mae_mean": float(sm[n].mean()),
                         "subject_mae_std": float(sm[n].std()), "bias": float(np.mean(r["bias"][n])),
                         "mae_still": float(np.mean(r["still"][n])), "mae_moving": float(np.mean(r["mov"][n])),
                         "diff": float(d.mean()), "p": p, "worse": int((d > 0).sum()), "n": len(d), "subject_mae": sm[n].tolist()})
        ok = [w for w in rows if np.isfinite(w["p"])]
        for w, pa in zip(ok, holm(np.array([w["p"] for w in ok]))):
            w["p_holm"] = float(pa)
        out["per_model"][m] = rows
        print(f"\n{m}: MAE (bpm) | difference to nominal (per subject, n={len(ids)}), Wilcoxon p (Holm)")
        print(f"  {'condition':12s} {'factor':28s} {'level':>8s} {'MAE':>6s} {'still':>6s} {'moving':>6s} {'bias':>7s} {'diff':>7s} "
              f"{'p_Holm':>9s} {'worse':>6s} {'spectral':>8s}")
        for w in rows:
            ph = f"{w['p_holm']:9.1e}" if "p_holm" in w else f"{'-':>9s}"
            print(f"  {w['name']:12s} {FACTOR[w['factor']]:28s} {w['level']:8.3g} {w['mae']:6.2f} {w['mae_still']:6.2f} {w['mae_moving']:6.2f} "
                  f"{w['bias']:+7.2f} {w['diff']:+7.2f} {ph} {w['worse']:3d}/{w['n']:<2d} {base[w['name']]:8.2f}")

    # Early fusion against every other model in each condition (paired per subject)
    SM = {m: {c["name"]: np.mean(R[m]["subj"][c["name"]], axis=0) for c in conds} for m in names}
    others = [m for m in names if m != REF]
    out["vs_early"] = {}
    for o in others:
        rows = []
        for c in conds:
            d = SM[REF][c["name"]] - SM[o][c["name"]]
            rows.append({"name": c["name"], "diff": float(d.mean()), "p": wilcoxon_p(d), "early_better": int((d < 0).sum()), "n": len(d)})
        for w, pa in zip(rows, holm(np.array([w["p"] for w in rows]))):
            w["p_holm"] = float(pa)
        out["vs_early"][o] = rows
    print("\nEarly fusion - other model: MAE difference (bpm; negative = early fusion better) [p_Holm over the conditions]")
    print(f"{'condition':12s} " + " ".join(f"{o:>22s}" for o in others))
    for i, c in enumerate(conds):
        print(f"{c['name']:12s} " + " ".join(f"{out['vs_early'][o][i]['diff']:+10.2f} [{out['vs_early'][o][i]['p_holm']:8.1e}]" for o in others))

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\nwritten: {OUT / 'summary.json'}")


if __name__ == "__main__":
    main()
