"""Additional metrics for the revision, computed from stored predictions (no training, low memory).

    python -I scripts/revision_metrics.py

- subject-level MAE and MAPE of the spectral peak baseline on the three datasets
- subject-level MAPE of the five network configurations (simulation, PPG-DaLiA, WESAD)
- fine-tuning protocol: how often the initial model was selected and paired tests against the zero-shot model

The PPG signals are read from the cache archives as a stream, so the full arrays are never held in memory.
Output: runs/revision_r1/metrics.json
"""
from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "cache"
OUT = ROOT / "runs" / "revision_r1"
MODELS = ["ppg_only", "single_all", "mid_all", "late_all", "mid_ppg_acc"]
NPZ = {"sim": "sim_hr_v2.npz", "dalia": "dalia_hr_v1.npz", "wesad": "wesad_hr_v1.npz"}
WIN, FS, NFFT = 800, 100.0, 8192


def holm(p) -> np.ndarray:
    p = np.asarray(p, float)
    adj, run = np.empty(len(p)), 0.0
    for k, i in enumerate(np.argsort(p)):
        run = max(run, (len(p) - k) * p[i])
        adj[i] = min(1.0, run)
    return adj


def small(name: str, *keys: str) -> list[np.ndarray]:
    d = np.load(CACHE / NPZ[name])
    return [d[k] for k in keys]


def baseline_pred(name: str, block: int = 2_000_000, chunk: int = 256) -> np.ndarray:
    """Spectral peak baseline (largest peak of the standardised, Hann-weighted window between 0.5 and 3.5 Hz)."""
    (i_ppg,) = small(name, "i_ppg")
    order = np.argsort(i_ppg, kind="stable")
    starts = i_ppg[order]
    f = np.fft.rfftfreq(NFFT, 1 / FS)
    band = (f >= 0.5) & (f <= 3.5)
    hann = np.hanning(WIN + 1)[:-1].astype(np.float32)
    pred = np.empty(len(i_ppg), np.float32)
    with zipfile.ZipFile(CACHE / NPZ[name]) as z, z.open("ppg.npy") as fh:
        version = np.lib.format.read_magic(fh)
        shape, _, dtype = (np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0)(fh)
        assert dtype == np.float32 and len(shape) == 1
        buf, off, k = np.empty(0, np.float32), 0, 0                       # buf holds samples [off, off + len(buf))
        while k < len(starts):
            raw = fh.read(block * 4)
            buf = np.concatenate([buf, np.frombuffer(raw, np.float32)])
            end = off + len(buf)
            k1 = k + int(np.searchsorted(starts[k:], end - WIN, side="right"))
            assert raw or k1 > k, "unexpected end of the signal"
            for a in range(k, k1, chunk):
                s = starts[a:min(a + chunk, k1)] - off
                x = buf[s[:, None] + np.arange(WIN)]
                x = (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-6) * hann
                p = np.abs(np.fft.rfft(x, NFFT, axis=1))[:, band]
                pred[order[a:a + len(s)]] = 60.0 * f[band][p.argmax(1)]
            k = k1
            if k < len(starts):
                keep = min(int(starts[k] - off), len(buf))                 # the next window may start beyond this block
                buf, off = buf[keep:], off + keep
    return pred


def by_subject(v: np.ndarray, subj: np.ndarray) -> tuple[np.ndarray, list[int]]:
    ids = sorted(np.unique(subj).tolist())
    return np.array([v[subj == s].mean() for s in ids]), ids


def stat(a: np.ndarray) -> dict:
    return {"mean": float(a.mean()), "sd": float(a.std(ddof=1)), "subjects": a.tolist()}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    out = {"baseline": {}, "models": {m: {} for m in MODELS}, "finetune": {}}
    lab = {n: small(n, "hr", "subj") for n in NPZ}

    for n, (hr, subj) in lab.items():
        e = np.abs(baseline_pred(n) - hr)
        mae, ids = by_subject(e, subj)
        mape, _ = by_subject(100 * e / hr, subj)
        out["baseline"][n] = {"pooled_mae": float(e.mean()), "mae": stat(mae), "mape": stat(mape), "ids": ids}
        print(f"baseline {n:6s} pooled MAE {e.mean():6.2f} | subject MAE {mae.mean():6.2f} ± {mae.std(ddof=1):5.2f} | MAPE {mape.mean():5.1f}%", flush=True)

    hr_s, subj_s = lab["sim"]
    hr_d, subj_d = lab["dalia"]
    hr_w, subj_w = lab["wesad"]
    for m in MODELS:
        runs = sorted((ROOT / "runs" / "hr_cv" / m).glob("f*_s*"))
        assert len(runs) == 15, (m, len(runs))
        acc_s, cnt_s = {}, {}
        dal_mae, dal_mape, wes_mae, wes_mape = [], [], [], []
        for r in runs:
            p = np.load(r / "pred.npz")
            i = p["sim_idx"]
            ape = 100 * np.abs(p["sim_pred"] - hr_s[i]) / hr_s[i]
            for s in np.unique(subj_s[i]):
                acc_s[s] = acc_s.get(s, 0.0) + ape[subj_s[i] == s].mean()
                cnt_s[s] = cnt_s.get(s, 0) + 1
            e = np.abs(p["dalia_pred"] - hr_d)
            dal_mae.append(by_subject(e, subj_d)[0])
            dal_mape.append(by_subject(100 * e / hr_d, subj_d)[0])
            e = np.abs(np.load(ROOT / "runs" / "hr_wesad" / "pred" / f"{m}_{r.name}.npy") - hr_w)
            wes_mae.append(by_subject(e, subj_w)[0])
            wes_mape.append(by_subject(100 * e / hr_w, subj_w)[0])
        assert set(cnt_s.values()) == {3} and len(cnt_s) == 200
        out["models"][m] = {
            "sim_mape": stat(np.array([acc_s[s] / 3 for s in sorted(acc_s)])),
            "dalia_mae": stat(np.mean(dal_mae, 0)), "dalia_mape": stat(np.mean(dal_mape, 0)),
            "wesad_mae": stat(np.mean(wes_mae, 0)), "wesad_mape": stat(np.mean(wes_mape, 0)),
        }
        o = out["models"][m]
        print(f"{m:12s} MAPE sim {o['sim_mape']['mean']:5.2f} | DaLiA {o['dalia_mape']['mean']:5.2f} ± {o['dalia_mape']['sd']:4.2f} "
              f"(MAE {o['dalia_mae']['mean']:.3f} ± {o['dalia_mae']['sd']:.3f}) | WESAD {o['wesad_mape']['mean']:5.2f} ± {o['wesad_mape']['sd']:4.2f}", flush=True)

    # paired tests of each configuration against the baseline at subject level (real datasets)
    for n in ("dalia", "wesad"):
        b = np.array(out["baseline"][n]["mae"]["subjects"])
        ps = [wilcoxon(np.array(out["models"][m][f"{n}_mae"]["subjects"]), b).pvalue for m in MODELS]
        for m, p, pa in zip(MODELS, ps, holm(ps)):
            a = np.array(out["models"][m][f"{n}_mae"]["subjects"])
            out["models"][m][f"{n}_vs_baseline"] = {"diff": float((a - b).mean()), "better": int((a < b).sum()), "n": len(b),
                                                    "reduction_pct": float(100 * (1 - a.mean() / b.mean())), "p": float(p), "p_holm": float(pa)}

    # fine-tuning protocol (early fusion curve)
    rows = [json.loads(line) for line in (ROOT / "runs" / "hr_ft" / "results.jsonl").read_text(encoding="utf-8").splitlines()]
    R = {(r["model"], r["test"], r["n"], r["cond"]): r for r in rows}
    tests = sorted({r["test"] for r in rows})
    get = lambda m, n, c: np.array([R[(m, t, n, c)]["test_res"]["mae"] for t in tests])
    zs = get("single_all", 0, "zeroshot")
    sizes = (1, 2, 4, 8, 12)
    ft = {"zeroshot": stat(zs), "sizes": list(sizes)}
    for c in ("scratch", "finetune", "replay"):
        ps, items = [], []
        for n in sizes:
            a = get("single_all", n, c)
            steps = [R[("single_all", t, n, c)]["best_step"] for t in tests]
            d = a - zs
            p = float(wilcoxon(a, zs).pvalue) if np.any(d != 0) else 1.0
            ps.append(p)
            items.append({"n": n, "mean": float(a.mean()), "sd": float(a.std(ddof=1)), "initial_selected": int(sum(s == 0 for s in steps)),
                          "median_step": float(np.median(steps)), "diff_zeroshot": float(d.mean()), "better_than_zeroshot": int((d < 0).sum()), "p": p})
        for it, pa in zip(items, holm(ps)):
            it["p_holm"] = float(pa)
        ft[c] = items
    ft["n12_initial_selected"] = {m: int(sum(R[(m, t, 12, "finetune")]["best_step"] == 0 for t in tests)) for m in MODELS}
    out["finetune"] = ft
    (OUT / "metrics.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("written:", OUT / "metrics.json")


if __name__ == "__main__":
    main()
