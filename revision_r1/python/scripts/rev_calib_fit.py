"""Revision: recalibration of the artefact law with one half of the PPG-DaLiA subjects.

    python -I scripts/rev_calib_fit.py

For the design points (matlab/run_revision_r1.m, step 'doe'; subjects 301-330) the measure of Section 3.5 is computed:
the median PPG SNR per bin of dynamic acceleration. For every bin the SNR is modelled by a quadratic surface over
(log c1, gamma, log art0); the surface is fitted by least squares to the bin medians of one half of the PPG-DaLiA subjects.
  halfA : calibration with the odd-numbered subjects (S1, S3, ..., S15) -> test on the even-numbered subjects
  halfB : calibration with the even-numbered subjects -> test on the odd-numbered subjects
Output: data/sim_calib_r1/fit.csv (read by the MATLAB step 'half'), runs/revision_r1/calib_fit.json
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
from scipy.optimize import minimize  # noqa: E402

import calib_compare as CC  # noqa: E402

ROOT = HERE.parent.parent
DOE = ROOT / "data" / "sim_calib_r1"
REF = np.array([0.0347, 0.55, 0.0005])                    # makaledeki degerler (c1, gamma, art0)


def bin_medians(m: dict, keep: np.ndarray) -> np.ndarray:
    b = np.digitize(m["a_rms"][keep], CC.EDGES) - 1
    s = m["snr_db"][keep]
    return np.array([np.median(s[b == i]) if (b == i).sum() >= 20 else np.nan for i in range(len(CC.EDGES) - 1)])


def feats(theta: np.ndarray) -> np.ndarray:
    la, g, l0 = np.log(theta[..., 0] / REF[0]), theta[..., 1] - REF[1], np.log(theta[..., 2] / REF[2])
    return np.stack([np.ones_like(la), la, g, la * la, g * g, la * g, l0], axis=-1)


def main() -> None:
    with open(DOE / "design.csv", newline="") as f:
        design = list(csv.DictReader(f))
    theta = np.array([[float(d["art1"]), float(d["gamma"]), float(d["art0"])] for d in design])
    cache = DOE / "bin_medians.npy"
    if cache.exists():
        Y = np.load(cache)
    else:
        Y = []
        for d in design:
            m = CC.sim_metrics(DOE / d["name"])
            Y.append(bin_medians(m, m["act"] != 2))        # kosu DaLiA'da yok
            print(f"  {d['name']}: c1 {d['art1']}, gamma {d['gamma']}, art0 {d['art0']} -> SNR ortancalari {np.round(Y[-1], 1)}", flush=True)
        Y = np.array(Y); np.save(cache, Y)
    X = feats(theta)
    ok = np.isfinite(Y).all(axis=0)
    coef = np.linalg.lstsq(X, Y[:, ok], rcond=None)[0]     # [7, kutu]
    resid = Y[:, ok] - X @ coef
    print(f"yuzey uyumu: artik rms {np.sqrt((resid ** 2).mean()):.2f} dB ({ok.sum()} kutu, {len(design)} nokta)")

    R = CC.dalia_metrics()
    ids = np.unique(R["subj"]).astype(int)
    halves = {"halfA": ids[ids % 2 == 1], "halfB": ids[ids % 2 == 0], "all": ids}
    lo, hi = theta.min(axis=0), theta.max(axis=0)
    out, rows = {"design": theta.tolist(), "surface_rms_db": float(np.sqrt((resid ** 2).mean())), "reference": REF.tolist()}, []
    for name, sub in halves.items():
        tgt = bin_medians(R, np.isin(R["subj"], sub))
        k = ok & np.isfinite(tgt)
        kk = k[ok]
        loss = lambda z: float((((feats(np.exp(z)[None] if False else np.array([[np.exp(z[0]), z[1], np.exp(z[2])]])) @ coef)[0, kk] - tgt[k]) ** 2).sum())
        best = None
        for z0 in ([np.log(REF[0]), REF[1], np.log(REF[2])], [np.log(lo[0] * 1.2), 0.45, np.log(REF[2])], [np.log(hi[0] * 0.8), 0.65, np.log(REF[2])]):
            r = minimize(loss, z0, method="L-BFGS-B", bounds=[(np.log(lo[0]), np.log(hi[0])), (lo[1], hi[1]), (np.log(lo[2]), np.log(hi[2]))])
            if best is None or r.fun < best.fun:
                best = r
        th = np.array([np.exp(best.x[0]), best.x[1], np.exp(best.x[2])])
        pred = (feats(th[None]) @ coef)[0]
        ref_pred = (feats(REF[None]) @ coef)[0]
        out[name] = {"subjects": sub.tolist(), "art1": float(th[0]), "gamma": float(th[1]), "art0": float(th[2]),
                     "target_snr_db": [float(v) for v in tgt], "fit_snr_db": [float(v) for v in pred],
                     "rms_db": float(np.sqrt(((pred[kk] - tgt[k]) ** 2).mean())),
                     "rms_db_reference_params": float(np.sqrt(((ref_pred[kk] - tgt[k]) ** 2).mean()))}
        print(f"{name:6s} ({len(sub)} denek): c1 {th[0]:.4f}, gamma {th[1]:.3f}, art0 {th[2]:.5f} | artik {out[name]['rms_db']:.2f} dB "
              f"(makaledeki degerlerle {out[name]['rms_db_reference_params']:.2f} dB)\n        hedef {np.round(tgt, 1)}\n        uyum  {np.round(pred, 1)}")
        if name != "all":
            rows.append({"name": name, "art1": f"{th[0]:.5f}", "gamma": f"{th[1]:.4f}", "art0": f"{th[2]:.6f}"})
    with open(DOE / "fit.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["name", "art1", "gamma", "art0"]); w.writeheader(); w.writerows(rows)
    (ROOT / "runs" / "revision_r1" / "calib_fit.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
