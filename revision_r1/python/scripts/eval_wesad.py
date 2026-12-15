"""WESAD'da bagimsiz sifir atis testi: capraz dogrulamada egitilmis modeller (runs/hr_cv) hic degistirilmeden degerlendirilir.

    python -I scripts/eval_wesad.py

WESAD ne simulasyon kalibrasyonunda ne de model/hiperparametre seciminde kullanilmistir. Referans kalp hizi gogus
EKG'sinden turetilir (twin/ecg.py; PPG-DaLiA etiketleriyle dogrulanmistir). Istatistik birimi denektir (n = 15):
her denegin MAE'si tum kosular (kat x tohum) uzerinden ortalanir; model ciftleri eslestirilmis Wilcoxon + Holm ile
karsilastirilir.
Cikti: runs/hr_wesad/summary.json, runs/hr_wesad/pred/<model>_f<k>_s<s>.npy
"""
from __future__ import annotations

import itertools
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
from summarize_cv import BINS, boot_ci, holm  # noqa: E402
from twin.data import WindowSet  # noqa: E402
from twin.models import HRNet  # noqa: E402
from twin.prep import build_wesad_cache  # noqa: E402
from twin.real_io import WESAD_LABELS  # noqa: E402

CV = T.ROOT / "runs" / "hr_cv"
OUT = T.ROOT / "runs" / "hr_wesad"
NPZ = T.CACHE / "wesad_hr_v1.npz"


def main() -> None:
    if not NPZ.exists():
        build_wesad_cache(T.ROOT / "data" / "real" / "wesad" / "WESAD", NPZ)
    dev = torch.device("cuda")
    ws = WindowSet(NPZ, dev)
    idx = torch.arange(len(ws), device=dev)
    hr, act, subj = ws.hr.cpu().numpy(), ws.act, ws.subj
    ids = np.unique(subj)
    (OUT / "pred").mkdir(parents=True, exist_ok=True)
    print(f"WESAD: {len(ids)} denek, {len(hr)} pencere ({len(hr) * 2 / 3600:.1f} saat) | HR ortanca {np.median(hr):.1f} bpm")

    R, base = {}, None
    for name, (kind, mods) in MODELS.items():
        runs = sorted((CV / name).glob("f*_s*/model.pt"))
        if not runs:
            continue
        r = {"run": [], "bias": [], "r": [], "subj": [], "pred": [], "act": [], "bin": []}
        model = HRNet(kind, tuple(mods.split(","))).to(dev)
        for ck in runs:
            model.load_state_dict(torch.load(ck, weights_only=True))
            p, b = T.predict(model, ws, idx)
            base = b if base is None else base
            np.save(OUT / "pred" / f"{name}_{ck.parent.name}.npy", p.astype(np.float32))
            e = p - hr
            r["run"].append(np.abs(e).mean()); r["bias"].append(e.mean()); r["r"].append(np.corrcoef(p, hr)[0, 1])
            r["subj"].append([np.abs(e[subj == s]).mean() for s in ids])
            r["act"].append([np.abs(e[act == k]).mean() for k in range(len(WESAD_LABELS))])
            r["bin"].append([(e[m].mean(), np.abs(e[m]).mean()) if m.any() else (np.nan, np.nan)
                             for m in ((hr >= lo) & (hr < hi) for lo, hi in BINS)])
            r["pred"].append(p)
        r["n_runs"] = len(runs)
        r["subj"] = np.mean(r["subj"], axis=0)
        r["ens"] = float(np.abs(np.mean(r["pred"], axis=0) - hr).mean())
        del r["pred"]
        R[name] = r
        print(f"  {name}: {len(runs)} kosu degerlendirildi", flush=True)
    names = list(R)
    eb = np.abs(base - hr)
    base_subj = np.array([eb[subj == s].mean() for s in ids])

    ms = lambda v: f"{np.mean(v):5.2f} +- {np.std(v):4.2f}"
    print(f"\n{'model':13s} {'MAE (kosular)':>13s} {'MAE denek (n=15)':>17s} {'yanlilik':>8s} {'r':>6s} {'topluluk':>8s}")
    for m in names:
        r = R[m]
        print(f"{m:13s} {ms(r['run'])} {ms(r['subj']):>17s} {np.mean(r['bias']):+8.2f} {np.mean(r['r']):6.3f} {r['ens']:8.2f}")
    print(f"spektral tepe (klasik referans): MAE {eb.mean():.2f} | denek {ms(base_subj)} bpm")

    rows = []
    for a, b in itertools.combinations(names, 2):
        d = R[a]["subj"] - R[b]["subj"]
        rows.append({"a": a, "b": b, "diff": float(d.mean()), "ci": boot_ci(d), "p": float(wilcoxon(d).pvalue),
                     "a_better": int((d < 0).sum()), "n": len(d)})
    for row, pa in zip(rows, holm(np.array([row["p"] for row in rows]))):
        row["p_holm"] = float(pa)
    print("\nWESAD, denek bazinda (n=15): MAE farki A - B (bpm; negatif = A daha iyi), %95 GA (ozyukleme), Wilcoxon p (Holm)")
    for w in rows:
        print(f"  {w['a']:12s} - {w['b']:12s} {w['diff']:+6.2f} [{w['ci'][0]:+5.2f}, {w['ci'][1]:+5.2f}]  p = {w['p']:.2e}  "
              f"p_Holm = {w['p_holm']:.2e}  A iyi: {w['a_better']}/{w['n']}")

    print(f"\nKosul bazinda MAE (bpm; kosu ortalamasi)\n{'model':13s} " + " ".join(f"{a[:10]:>10s}" for a in WESAD_LABELS))
    for m in names:
        print(f"{m:13s} " + " ".join(f"{v:10.1f}" for v in np.mean(R[m]["act"], axis=0)))
    print(f"{'(pencere)':13s} " + " ".join(f"{int((act == k).sum()):10d}" for k in range(len(WESAD_LABELS))))
    print(f"\nReferans HR araligina gore yanlilik / MAE (bpm; kosu ortalamasi)\n{'model':13s} " + " ".join(f"{f'{lo}-{hi}':>13s}" for lo, hi in BINS))
    for m in names:
        print(f"{m:13s} " + " ".join(f"{b:+6.1f}/{e:5.1f} " for b, e in np.mean(R[m]["bin"], axis=0)))
    print(f"{'(pencere)':13s} " + " ".join(f"{int(((hr >= lo) & (hr < hi)).sum()):13d}" for lo, hi in BINS))
    print(f"\nDenek bazinda MAE (bpm)\n{'model':13s} " + " ".join(f"{f'S{s}':>5s}" for s in ids))
    for m in names:
        print(f"{m:13s} " + " ".join(f"{v:5.1f}" for v in R[m]["subj"]))

    out = {"n_windows": int(len(hr)), "subjects": ids.tolist(), "hr_bins": BINS, "labels": WESAD_LABELS,
           "baseline_fft": {"mae": float(eb.mean()), "subject_mae": base_subj.tolist()},
           "per_model": {m: {"n_runs": R[m]["n_runs"], "run_mae": [float(v) for v in R[m]["run"]],
                             "run_bias": [float(v) for v in R[m]["bias"]], "pearson": float(np.mean(R[m]["r"])),
                             "subject_mae": R[m]["subj"].tolist(), "ensemble_mae": R[m]["ens"],
                             "by_label": dict(zip(WESAD_LABELS, np.mean(R[m]["act"], axis=0).tolist())),
                             "by_hr_bin": np.mean(R[m]["bin"], axis=0).tolist()} for m in names},
           "pairwise": rows}
    (OUT / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\nyazildi: {OUT / 'summary.json'}")


if __name__ == "__main__":
    main()
