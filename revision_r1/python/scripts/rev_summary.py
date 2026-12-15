"""Revision: subject-level summary of the additional trainings (run_revision.py).

    python -I scripts/rev_summary.py

For every tag and five folds (seed 0): test MAE/MAPE of the 200 simulated subjects, zero-shot MAE/MAPE on PPG-DaLiA and
WESAD (mean of the five models per subject, then mean +- standard deviation over the subjects), bias by heart rate range.
Reference (8 s, L1, 1D-CNN): runs/hr_cv/<model>/f<fold>_s0 and runs/hr_wesad/pred.
Output: runs/revision_r1/ablations.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

from run_revision import GROUPS  # noqa: E402

ROOT = HERE.parent.parent
CACHE = ROOT / "data" / "cache"
REV = ROOT / "runs" / "revision_r1"
BINS = ((40, 70), (70, 90), (90, 110), (110, 130), (130, 150), (150, 210))
SIMC = {"v2": "sim_hr_v2", "uncal": "sim_hr_uncal", "halfA": "sim_hr_halfA", "halfB": "sim_hr_halfB", "v3": "sim_hr_v3"}
WESAD_COND = ["transition", "baseline", "stress", "amusement", "meditation", "other"]
_lab = {}


def labels(name: str) -> dict:
    if name not in _lab:
        d = np.load(CACHE / f"{name}.npz")
        _lab[name] = {"hr": d["hr"].astype(np.float64), "subj": d["subj"].astype(np.int64), "act": d["act"].astype(np.int64)}
    return _lab[name]


def subj_mean(v: np.ndarray, subj: np.ndarray, ids: np.ndarray) -> np.ndarray:
    return np.array([v[subj == s].mean() for s in ids])


def stats(pred: np.ndarray, lab: dict, keep: np.ndarray | None = None) -> dict:
    """pred: [N] ya da [kosu, N]. Denek basina hata kosular uzerinden ortalanir."""
    hr, subj = lab["hr"], lab["subj"]
    P = np.atleast_2d(pred)
    if keep is not None:
        P, hr, subj = P[:, keep], hr[keep], subj[keep]
    ids = np.unique(subj)
    mae = np.mean([subj_mean(np.abs(p - hr), subj, ids) for p in P], axis=0)
    mape = np.mean([subj_mean(100 * np.abs(p - hr) / hr, subj, ids) for p in P], axis=0)
    e = P - hr[None, :]
    bins = []
    for lo, hi in BINS:
        k = (hr >= lo) & (hr < hi)
        bins.append({"lo": lo, "hi": hi, "share": float(k.mean()), "bias": float(e[:, k].mean()) if k.any() else None,
                     "mae": float(np.abs(e[:, k]).mean()) if k.any() else None})
    return {"ids": ids.tolist(), "mae": mae.tolist(), "mape": mape.tolist(), "mae_mean": float(mae.mean()), "mae_std": float(mae.std()),
            "mape_mean": float(mape.mean()), "mape_std": float(mape.std()), "bias": float(e.mean()),
            "pearson": float(np.mean([np.corrcoef(p, hr)[0, 1] for p in P])),
            "ensemble_mae": float(np.abs(P.mean(0) - hr).mean()), "bins": bins,
            "slope": float(np.mean([np.polyfit(hr, p, 1)[0] for p in P]))}


def load(tag: str, j: dict | None) -> dict | None:
    """j None ise referans (runs/hr_cv, tohum 0)."""
    if j is None:
        dirs = [ROOT / "runs" / "hr_cv" / tag / f"f{f}_s0" for f in range(5)]
        wt, data = "", "v2"
    else:
        dirs = [REV / "train" / tag / f"f{f}_s0" for f in range(5)]
        wt, data = ("" if j["win"] == 8.0 else f"_w{j['win']:g}"), j["data"]
    if not all((d / "metrics.json").exists() for d in dirs):
        return None
    pr = [np.load(d / "pred.npz") for d in dirs]
    sim, dal, wes = labels(SIMC[data] + wt), labels("dalia_hr_v1" + wt), labels("wesad_hr_v1" + wt)
    ps = np.full(len(sim["hr"]), np.nan)
    for p in pr:
        ps[p["sim_idx"]] = p["sim_pred"]
    k = np.isfinite(ps)
    wp = (np.stack([p["wesad_pred"] for p in pr]) if j is not None else
          np.stack([np.load(ROOT / "runs" / "hr_wesad" / "pred" / f"{tag}_f{f}_s0.npy") for f in range(5)]))
    dp = np.stack([p["dalia_pred"] for p in pr])
    r = {"sim": stats(ps, sim, k), "dalia": stats(dp, dal), "wesad": stats(wp, wes),
         "minutes": float(np.mean([json.loads((d / "metrics.json").read_text())["train_minutes"] for d in dirs])),
         "params": json.loads((dirs[0] / "metrics.json").read_text())["params"]}
    r["wesad_cond"] = {WESAD_COND[c]: {"mae": float(np.abs(wp[:, wes["act"] == c] - wes["hr"][wes["act"] == c]).mean()),
                                         "bias": float((wp[:, wes["act"] == c] - wes["hr"][wes["act"] == c]).mean()),
                                         "n": int((wes["act"] == c).sum())} for c in range(5) if (wes["act"] == c).any()}
    r["_dalia_pred"], r["_wesad_pred"] = dp, wp
    return r


def paired(a: dict, b: dict, ds: str) -> dict:
    x, y = np.array(a[ds]["mae"]), np.array(b[ds]["mae"])
    d = x - y
    return {"diff": float(d.mean()), "p": float(wilcoxon(d).pvalue) if np.any(d != 0) else float("nan"), "a_better": int((d < 0).sum()), "n": len(d)}


def main() -> None:
    R = {"reference": {}, "runs": {}, "tests": {}}
    for m in ("ppg_only", "single_all", "mid_all", "late_all", "mid_ppg_acc"):
        R["reference"][m] = load(m, None)
    for g, tags in GROUPS.items():
        for tag, j in tags.items():
            r = load(tag, j)
            if r is not None:
                R["runs"][tag] = r | {"group": g}
    ref, runs = R["reference"], R["runs"]

    def line(name, r):
        print(f"  {name:18s} sim {r['sim']['mae_mean']:5.2f} +- {r['sim']['mae_std']:4.2f} ({r['sim']['mape_mean']:4.1f}%) | DaLiA {r['dalia']['mae_mean']:5.2f} +- {r['dalia']['mae_std']:4.2f} "
              f"({r['dalia']['mape_mean']:4.1f}%) | WESAD {r['wesad']['mae_mean']:5.2f} +- {r['wesad']['mae_std']:4.2f} ({r['wesad']['mape_mean']:4.1f}%) | "
              f"yanlilik <70: {r['sim']['bins'][0]['bias']:+5.2f} / {r['dalia']['bins'][0]['bias']:+5.2f} / {r['wesad']['bins'][0]['bias']:+5.2f}  "
              f">=130: {r['sim']['bins'][4]['bias']:+5.2f} / {r['dalia']['bins'][4]['bias']:+5.2f} | egim {r['sim']['slope']:.2f}/{r['dalia']['slope']:.2f}/{r['wesad']['slope']:.2f}")

    print("Referans (8 s, L1, tohum 0):")
    for m, r in ref.items():
        line(m, r)
    print("Revizyon kosulari:")
    for tag, r in runs.items():
        line(tag, r)

    T = R["tests"]
    # pencere suresi: her surede erken - gec ve erken - ara fuzyon (denek bazinda eslestirilmis)
    for w, sfx in ((4, "_w4"), (8, ""), (12, "_w12")):
        get = (lambda m: runs.get(m + sfx)) if sfx else (lambda m: ref[m])
        if all(get(m) is not None for m in ("single_all", "mid_all", "late_all")):
            for other in ("mid_all", "late_all"):
                for ds in ("sim", "dalia", "wesad"):
                    T[f"win{w}_early_vs_{other}_{ds}"] = paired(get("single_all"), get(other), ds)
    for tag in ("single_all_l2", "single_all_huber", "single_all_bal", "single_all_uncal", "single_all_v3", "tcn_single_all", "single_ppg_acc"):
        if tag in runs:
            for ds in ("sim", "dalia", "wesad"):
                if not (ds == "sim" and tag in ("single_all_uncal", "single_all_v3")):      # farkli simulasyon kumeleri eslestirilemez
                    T[f"{tag}_vs_ref_{ds}"] = paired(runs[tag], ref["single_all"], ds)
    if all(t in runs for t in ("tcn_single_all", "tcn_mid_all", "tcn_late_all")):
        for other in ("tcn_mid_all", "tcn_late_all"):
            for ds in ("sim", "dalia", "wesad"):
                T[f"tcn_early_vs_{other}_{ds}"] = paired(runs["tcn_single_all"], runs[other], ds)
    # yari kalibrasyon: her DaLiA denegi, kendisi kalibrasyonda kullanilmamis ikizle egitilen modellerle degerlendirilir
    if "single_all_halfA" in runs and "single_all_halfB" in runs:
        dal = labels("dalia_hr_v1")
        ids = np.unique(dal["subj"])
        held = {}
        for tag, test_ids in (("single_all_halfA", ids[ids % 2 == 0]), ("single_all_halfB", ids[ids % 2 == 1])):
            for s, v in zip(runs[tag]["dalia"]["ids"], runs[tag]["dalia"]["mae"]):
                if s in test_ids:
                    held[s] = v
        h = np.array([held[s] for s in ids]); full = np.array(ref["single_all"]["dalia"]["mae"])
        d = h - full
        R["half_split"] = {"ids": ids.tolist(), "heldout_mae": h.tolist(), "full_mae": full.tolist(), "mae_mean": float(h.mean()), "mae_std": float(h.std()),
                           "full_mean": float(full.mean()), "diff": float(d.mean()), "p": float(wilcoxon(d).pvalue), "worse": int((d > 0).sum()),
                           "halfA_all15": runs["single_all_halfA"]["dalia"]["mae_mean"], "halfB_all15": runs["single_all_halfB"]["dalia"]["mae_mean"]}
        print("yari kalibrasyon:", {k: v for k, v in R["half_split"].items() if not isinstance(v, list)})
    for k, v in T.items():
        print(f"  {k:42s} fark {v['diff']:+5.2f} | p {v['p']:.3g} | {v['a_better']}/{v['n']}")
    if "acc_only" in runs:
        for ds, lab in (("dalia", "dalia_hr_v1"), ("wesad", "wesad_hr_v1")):
            L = labels(lab)
            const = np.full((1, len(L["hr"])), labels("sim_hr_v2")["hr"].mean())
            runs["acc_only"][f"{ds}_constant"] = {k: v for k, v in stats(const, L).items() if k in ("mae_mean", "mae_std", "mape_mean")}
        print("  yalniz ivme: r (sim/DaLiA/WESAD) =", [round(runs["acc_only"][d]["pearson"], 3) for d in ("sim", "dalia", "wesad")],
              "| sabit kestirici (sim ortalamasi):", runs["acc_only"]["dalia_constant"], runs["acc_only"]["wesad_constant"])
    print("WESAD kosullari (MAE / yanlilik):")
    for name, r in list(ref.items()) + list(runs.items()):
        if name in ("ppg_only", "single_all", "late_all", "acc_only", "single_all_v3", "single_all_bal", "single_all_l2"):
            print(f"  {name:16s} " + " | ".join(f"{c} {v['mae']:5.2f} ({v['bias']:+5.2f})" for c, v in r["wesad_cond"].items()))
    for r in list(ref.values()) + list(runs.values()):
        r.pop("_dalia_pred", None); r.pop("_wesad_pred", None)
    (REV / "ablations.json").write_text(json.dumps(R, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
