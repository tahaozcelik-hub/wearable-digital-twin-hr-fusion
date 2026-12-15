"""Revision: additional robustness conditions (matlab/run_revision_r1.m, step 'robust').

    python -I scripts/rev_robust.py

The paired conditions (noise*: electronic noise of the front end only; fitz*_pi*: the pulsatile fraction also decreases
for dark skin types) carry the same heart rate and movement as the nominal condition; paired Wilcoxon test at subject
level with Holm adjustment per model. In the 'decoupled' condition the movement equals the nominal one and the heart
rate trajectory is independent of the activity; the subject-level MAE is compared with the nominal condition (same
subjects). The acceleration-only model is evaluated as well if it exists.
Output: runs/revision_r1/robust_r1.json
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

import train_hr as T  # noqa: E402
from run_cv import MODELS  # noqa: E402
from summarize_cv import holm  # noqa: E402
from twin.data import WindowSet  # noqa: E402
from twin.models import HRNet  # noqa: E402
from twin.prep import build_sim_cache  # noqa: E402

SIM = T.ROOT / "data" / "sim_robust_r1"
CACHE = T.CACHE / "robust_r1"
CV = T.ROOT / "runs" / "hr_cv"
REV = T.ROOT / "runs" / "revision_r1"
MOVING = (1, 2, 4, 5)


def main() -> None:
    with open(SIM / "conditions.csv", newline="", encoding="utf-8") as f:
        conds = [c for c in csv.DictReader(f) if (SIM / c["name"]).is_dir()]
    dev = torch.device("cuda")
    W = {"nominal": WindowSet(T.CACHE / "robust" / "nominal.npz", dev)}
    for c in conds:
        npz = CACHE / f"{c['name']}.npz"
        if not npz.exists():
            build_sim_cache(SIM / c["name"], npz)
        W[c["name"]] = WindowSet(npz, dev)
    ref = W["nominal"]
    paired = [c["name"] for c in conds if c["factor"] != "decoup"]
    for n in paired:
        assert len(W[n]) == len(ref) and torch.equal(W[n].hr, ref.hr) and np.array_equal(W[n].subj, ref.subj), f"eslesmeyen kosul: {n}"
    ids = np.unique(ref.subj)
    runs = {m: (MODELS[m], sorted((CV / m).glob("f*_s*/model.pt"))) for m in MODELS}
    acc_runs = sorted((REV / "train" / "acc_only").glob("f*_s0/model.pt"))
    if len(acc_runs) == 5:
        runs["acc_only"] = (("single", "acc"), acc_runs)

    out = {"conditions": conds, "subjects": ids.tolist(), "per_model": {}, "decoupled": {}}
    for m, ((kind, mods), cks) in runs.items():
        model = HRNet(kind, tuple(mods.split(","))).to(dev)
        S = {n: [] for n in W}                               # kosul -> [kosu][denek] MAE
        B = {n: [] for n in W}; MV = {n: [] for n in W}; ST = {n: [] for n in W}; CR = {n: [] for n in W}
        for ck in cks:
            model.load_state_dict(torch.load(ck, weights_only=True))
            for n, w in W.items():
                hr, subj, mov = w.hr.cpu().numpy(), w.subj, np.isin(w.act, MOVING)
                p, _ = T.predict(model, w, torch.arange(len(w), device=dev))
                e = p - hr
                S[n].append([np.abs(e[subj == s]).mean() for s in ids])
                B[n].append(e.mean()); MV[n].append(np.abs(e[mov]).mean()); ST[n].append(np.abs(e[~mov]).mean())
                CR[n].append(np.corrcoef(p, hr)[0, 1])
        sm = {n: np.mean(v, axis=0) for n, v in S.items()}
        rows = []
        for n in ["nominal"] + [c["name"] for c in conds]:
            d = sm[n] - sm["nominal"]
            half = 2.0227 * sm[n].std(ddof=1) / np.sqrt(len(ids))                 # t(0.975, 39)
            r = {"name": n, "subject_mae": [float(v) for v in sm[n]],
                 "subject_mae_mean": float(sm[n].mean()), "subject_mae_std": float(sm[n].std(ddof=1)), "ci95": float(half),
                 "bias": float(np.mean(B[n])), "mae_still": float(np.mean(ST[n])), "mae_moving": float(np.mean(MV[n])),
                 "pearson": float(np.mean(CR[n])), "diff": float(d.mean()),
                 "diff_ci95": float(2.0227 * d.std(ddof=1) / np.sqrt(len(ids))) if n != "nominal" else 0.0,
                 "p": float(wilcoxon(d).pvalue) if n != "nominal" and np.any(d != 0) else float("nan"), "worse": int((d > 0).sum()), "n": len(d)}
            rows.append(r)
        ok = [r for r in rows if r["name"] in paired]
        for r, pa in zip(ok, holm(np.array([r["p"] for r in ok]))):
            r["p_holm"] = float(pa)
        out["per_model"][m] = rows
        print(f"\n{m} ({len(cks)} kosu)")
        for r in rows:
            print(f"  {r['name']:12s} MAE {r['subject_mae_mean']:6.2f} +- {r['subject_mae_std']:5.2f} | hareketsiz {r['mae_still']:6.2f} hareketli {r['mae_moving']:6.2f} | "
                  f"yanlilik {r['bias']:+6.2f} | r {r['pearson']:.3f} | fark {r['diff']:+6.2f} +- {r['diff_ci95']:.2f} | p {r['p']:.1e} "
                  f"{'Holm %.1e' % r['p_holm'] if 'p_holm' in r else ''} | kotu {r['worse']}/{r['n']}", flush=True)
    # ayrik kosulda etiket dagilimi
    for n in ("nominal", "decoupled"):
        if n in W:
            hr, act = W[n].hr.cpu().numpy(), W[n].act
            mov = np.isin(act, MOVING)
            out["decoupled"][n] = {"hr_mean_moving": float(hr[mov].mean()), "hr_mean_still": float(hr[~mov].mean()),
                                   "hr_std": float(hr.std()), "n": int(len(hr))}
    print("\nkalp hizi (hareketli / hareketsiz ortalama):", out["decoupled"])
    (REV / "robust_r1.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
