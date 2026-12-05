"""Summarise the leave-one-subject-out fine-tuning experiment on PPG-DaLiA.

    python python/summarize_ft.py

The statistical unit is the test subject (n = 15). Conditions are compared with the paired Wilcoxon
signed-rank test; p values are Holm-adjusted within each table.
Output: runs/hr_ft/summary.json
"""
from __future__ import annotations

import json

import numpy as np

from twin.config import DALIA_ACT, HR_BINS, MODELS, RUNS
from twin.stats import holm, wilcoxon_p

FT = RUNS / "hr_ft"
CONDS = ["zeroshot", "scratch", "finetune", "replay"]
TRAINED = CONDS[1:]


def compare(title: str, pairs: list[tuple[str, np.ndarray, np.ndarray]]) -> list[dict]:
    """pairs: (label, A, B) with per-subject MAE arrays."""
    rows = []
    for lab, a, b in pairs:
        d = a - b
        rows.append({"test": lab, "diff": float(d.mean()), "p": wilcoxon_p(d), "a_better": int((d < 0).sum()), "n": len(d)})
    for r, pa in zip(rows, holm(np.array([r["p"] for r in rows]))):
        r["p_holm"] = float(pa)
    print(f"\n{title}: MAE difference A - B (bpm; negative = A better), Wilcoxon p (Holm)")
    for r in rows:
        print(f"  {r['test']:44s} {r['diff']:+6.2f}  p = {r['p']:.2e}  p_Holm = {r['p_holm']:.2e}  A better: {r['a_better']}/{r['n']}")
    return rows


def main() -> None:
    G: dict[tuple, dict] = {}
    for line in (FT / "results.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        G.setdefault((r["model"], r["cond"], r["n"]), {})[r["test"]] = r
    tests = sorted({t for g in G.values() for t in g})
    full = {k: g for k, g in G.items() if len(g) == len(tests)}
    print(f"test subjects: {len(tests)} | complete conditions: {len(full)} / {len(G)}")
    mae = lambda k: np.array([full[k][t]["test_res"]["mae"] for t in tests])
    ms = lambda v: f"{v.mean():5.2f} +- {v.std():4.2f}"
    out = {"tests": tests, "n12": {}, "curve": {}, "stats": {}}

    # All models with 12 real training subjects
    models = [m for m in MODELS if (m, "zeroshot", 0) in full and (m, "scratch", 12) in full and (m, "finetune", 12) in full]
    print(f"\n12 real training subjects: test subject MAE (bpm), mean +- std over subjects\n{'model':13s} "
          + " ".join(f"{c:>13s}" for c in CONDS))
    pairs = []
    for m in models:
        z, s, f = mae((m, "zeroshot", 0)), mae((m, "scratch", 12)), mae((m, "finetune", 12))
        rp = mae((m, "replay", 12)) if (m, "replay", 12) in full else None
        print(f"{m:13s} {ms(z)} {ms(s)} {ms(f)} {ms(rp) if rp is not None else '':>13s}")
        out["n12"][m] = {"zeroshot": z.tolist(), "scratch": s.tolist(), "finetune": f.tolist(), "replay": None if rp is None else rp.tolist()}
        pairs += [(f"{m}: finetune - scratch", f, s), (f"{m}: finetune - zeroshot", f, z), (f"{m}: scratch - zeroshot", s, z)]
        if rp is not None:
            pairs += [(f"{m}: replay - scratch", rp, s), (f"{m}: replay - finetune", rp, f)]
    if pairs:
        out["stats"]["conditions_n12"] = compare("Conditions (12 subjects)", pairs)

    # Fusion strategies with 12 subjects
    ref = "early_all"
    for cond in ("scratch", "finetune"):
        if (ref, cond, 12) in full:
            pr = [(f"{ref} - {m}", mae((ref, cond, 12)), mae((m, cond, 12))) for m in models if m != ref]
            out["stats"][f"fusion_{cond}"] = compare(f"Fusion strategies, {cond} (12 subjects)", pr)

    # Data efficiency curve
    for m in MODELS:
        ns = sorted({k[2] for k in full if k[0] == m and k[1] == "scratch"})
        if len(ns) < 2:
            continue
        z = mae((m, "zeroshot", 0))
        print(f"\nData efficiency, {m}: test MAE (bpm) | zeroshot {ms(z)}\n{'subjects':>8s} " + " ".join(f"{c:>13s}" for c in TRAINED))
        pairs, cur = [], {"zeroshot": z.tolist()}
        for n in ns:
            v = {c: mae((m, c, n)) for c in TRAINED if (m, c, n) in full}
            print(f"{n:8d} " + " ".join(f"{ms(v[c]) if c in v else '':>13s}" for c in TRAINED))
            cur[n] = {c: x.tolist() for c, x in v.items()}
            if "finetune" in v:
                pairs += [(f"n={n}: finetune - scratch", v["finetune"], v["scratch"]), (f"n={n}: finetune - zeroshot", v["finetune"], z)]
            if "replay" in v:
                pairs += [(f"n={n}: replay - scratch", v["replay"], v["scratch"]), (f"n={n}: replay - zeroshot", v["replay"], z)]
        out["curve"][m] = cur
        out["stats"][f"curve_{m}"] = compare(f"Data efficiency ({m})", pairs)

        # By heart rate range and by activity (12 subjects)
        keys = [(c, (m, c, 0 if c == "zeroshot" else 12)) for c in CONDS]
        keys = [(c, k) for c, k in keys if k in full]
        print(f"\n{m}, 12 subjects: bias / MAE by reference heart rate range (bpm; all test windows)\n{'condition':10s} "
              + " ".join(f"{f'{lo}-{hi}':>13s}" for lo, hi in HR_BINS))
        for c, k in keys:
            b = np.sum([full[k][t]["test_res"]["by_hr_bin"] for t in tests], axis=0)          # [bin, (count, signed, absolute)]
            print(f"{c:10s} " + " ".join(f"{s_ / max(n_, 1):+6.1f}/{a_ / max(n_, 1):5.1f} " for n_, s_, a_ in b))
            out.setdefault("hr_bins", {}).setdefault(m, {})[c] = (b[:, 1:] / np.maximum(b[:, :1], 1)).tolist()
        print(f"\n{m}, 12 subjects: MAE by activity (bpm; mean over subjects)\n{'condition':10s} " + " ".join(f"{a[:8]:>8s}" for a in DALIA_ACT))
        for c, k in keys:
            v = [np.mean([full[k][t]["test_res"]["by_activity"][a] for t in tests if a in full[k][t]["test_res"]["by_activity"]]) for a in DALIA_ACT]
            print(f"{c:10s} " + " ".join(f"{x:8.1f}" for x in v))
            out.setdefault("by_activity", {}).setdefault(m, {})[c] = dict(zip(DALIA_ACT, map(float, v)))

    (FT / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\nwritten: {FT / 'summary.json'}")


if __name__ == "__main__":
    main()
