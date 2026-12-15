"""Revision: zero-shot evaluation on the recordings of the IEEE Signal Processing Cup 2015 (Zenodo 3902710, IEEEPPG .ts).

    python -I scripts/rev_spc.py [--build] [--device cpu]

Data: 22 recordings (12 "training" recordings: treadmill; 10 "test" recordings: mainly arm movements), 125 Hz, two PPG
channels + three-axis acceleration, 8 s windows / 2 s hop, reference heart rate per window derived from the ECG. EDA and
temperature are not available, so only the networks with PPG and with PPG + acceleration and the classical methods are
evaluated. The files are parsed as text only (untrusted data).

The preprocessing equals that of PPG-DaLiA: mean of the two PPG channels, 125 -> 100 Hz, 0.5-4 Hz band-pass filter;
acceleration 125 -> 50 Hz (g). The continuous recording is rebuilt from the overlapping windows (consecutive windows
overlap by 750 samples; a break of the overlap marks the boundary between recordings).
Output: data/cache/spc2015_hr_v1.npz, runs/revision_r1/spc.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.signal import resample_poly, sosfiltfilt  # noqa: E402

import rev_tracker as RT  # noqa: E402
import train_hr as T  # noqa: E402
from twin import prep  # noqa: E402
from twin.data import WindowSet  # noqa: E402
from twin.models import HRNet  # noqa: E402

SRC = T.ROOT / "data" / "real" / "spc2015_zenodo"
NPZ = T.CACHE / "spc2015_hr_v1.npz"
REV = T.ROOT / "runs" / "revision_r1"
CV = T.ROOT / "runs" / "hr_cv"
SHIFT = 250                                               # 2 s @ 125 Hz


def read_ts(path: Path):
    X, y = [], []
    with open(path, encoding="utf-8", errors="replace") as fh:
        data = False
        for line in fh:
            if not data:
                data = line.strip().lower() == "@data"
                continue
            parts = line.strip().split(":")
            if len(parts) == 6:
                X.append([np.array(p.split(","), dtype=np.float64) for p in parts[:5]])
                y.append(float(parts[5]))
    return np.array(X), np.array(y)


def build() -> None:
    acc_, rec = prep._Acc(), 0
    for part, name in enumerate(("IEEEPPG_TRAIN.ts", "IEEEPPG_TEST.ts")):
        X, y = read_ts(SRC / name)
        ov = np.array([np.abs(X[i + 1][:, :-SHIFT] - X[i][:, SHIFT:]).max() for i in range(len(X) - 1)])
        brk = np.r_[0, np.flatnonzero(ov >= 1e-3) + 1, len(X)]
        for a, b in zip(brk[:-1], brk[1:]):
            rec += 1
            sig = np.concatenate([X[a]] + [X[i][:, -SHIFT:] for i in range(a + 1, b)], axis=1)      # [5, n] @ 125 Hz
            ppg = sosfiltfilt(prep._SOS, resample_poly(sig[:2].mean(axis=0), 4, 5))             # 125 -> 100 Hz
            acc = resample_poly(sig[2:5].T, 2, 5, axis=0)                                            # 125 -> 50 Hz, g
            n_slow = int(len(ppg) / 100.0 * 4.0) + 1
            t0 = 2.0 * np.arange(b - a)
            acc_.add(ppg=ppg, acc=acc, eda=np.ones(n_slow), temp=np.full(n_slow, 32.0), t0=t0, hr=y[a:b].astype(np.float32),
                     act=np.full(b - a, part), subj=rec)
            print(f"  kayit {rec:2d} ({name[8:-3]}): {b - a} pencere, {sig.shape[1] / 125 / 60:.1f} dk, HR {y[a:b].min():.0f}-{y[a:b].max():.0f} bpm, "
                  f"|ivme| ortanca {np.median(np.linalg.norm(acc, axis=1)):.2f} g", flush=True)
    acc_.save(NPZ)


def stats(P: np.ndarray, hr: np.ndarray, subj: np.ndarray, part: np.ndarray) -> dict:
    """P: [kosu, pencere]. Kayit duzeyinde MAE/MAPE (kosular uzerinden ortalama), topluluk, yanlilik; iki bolum icin ayri ayri."""
    P = np.atleast_2d(P)
    out = {}
    for key, k in (("all", np.ones(len(hr), bool)), ("train12", part == 0), ("test10", part == 1)):
        ids = np.unique(subj[k])
        ae = np.abs(P - hr)
        mae = np.array([ae[:, subj == s].mean() for s in ids])
        mape = np.array([100 * (ae[:, subj == s] / hr[subj == s]).mean() for s in ids])
        ens = np.array([np.abs(P[:, subj == s].mean(0) - hr[subj == s]).mean() for s in ids])
        out[key] = {"ids": ids.tolist(), "mae": mae.tolist(), "mape": mape.tolist(), "ens_mae": ens.tolist(),
                    "bias": float((P[:, k] - hr[k]).mean()), "pearson": float(np.mean([np.corrcoef(p[k], hr[k])[0, 1] if p[k].std() > 0 else 0.0 for p in P])),
                    "n_windows": int(k.sum())}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    if a.build or not NPZ.exists():
        build()
    dev = torch.device(a.device)
    ws = WindowSet(NPZ, dev)
    hr, subj, part = ws.hr.cpu().numpy(), ws.subj, np.asarray(ws.act)
    z = np.load(NPZ)
    arms = np.array([np.sqrt(((z["acc"][i:i + 400] - z["acc"][i:i + 400].mean(0)) ** 2).sum(1).mean()) for i in z["i_acc"]])
    R = {"n_windows": len(ws), "n_records": int(len(np.unique(subj))), "hr_mean": float(hr.mean()), "hr_std": float(hr.std(ddof=1)),
         "hr_p1": float(np.percentile(hr, 1)), "hr_p99": float(np.percentile(hr, 99)), "hours": float(len(z["ppg"]) / 100.0 / 3600.0),
         "share_ge130": float((hr >= 130).mean()), "share_lt70": float((hr < 70).mean()),
         "acc_rms_median": float(np.median(arms)), "acc_rms_q": [float(v) for v in np.percentile(arms, [25, 75])]}
    del z

    def show(name, r):
        print(f"  {name:28s} " + " | ".join(f"{k}: {np.mean(v['mae']):6.2f} +- {np.std(v['mae'], ddof=1):5.2f} (MAPE {np.mean(v['mape']):4.1f}%, topl. "
                                         f"{np.mean(v['ens_mae']):5.2f}, yanl. {v['bias']:+5.1f})" for k, v in r.items()), flush=True)

    # --- klasik yontemler
    S, A, ar, f = RT.spectra(ws)
    rec = RT.records(ws)
    R["spectral_peak"] = stats(f[S.argmax(axis=1)], hr, subj, part); show("spektral tepe", R["spectral_peak"])
    tj = json.loads((REV / "tracker.json").read_text()) if (REV / "tracker.json").exists() else {}
    par = tj.get("params", RT.DEFAULT)
    R["tracker_params"] = par
    pt = RT.track(S, A, ar, f, rec, **par)
    R["tracker"] = stats(pt, hr, subj, part); show("izleyici (ivmeli)", R["tracker"])
    R["tracker"]["bins"] = [{"lo": lo, "hi": hi, "n": int(k.sum()), "mae": float(np.abs(pt[k] - hr[k]).mean()), "bias": float((pt[k] - hr[k]).mean())}
                            for lo, hi in ((40, 90), (90, 130), (130, 150), (150, 220)) for k in [(hr >= lo) & (hr < hi)]]
    R["tracker_noacc"] = stats(RT.track(S, A, ar, f, rec, **par, use_acc=False), hr, subj, part); show("izleyici (ivmesiz)", R["tracker_noacc"])
    R["constant"] = stats(np.full(len(hr), float(np.load(T.CACHE / "sim_hr_v2.npz")["hr"].mean())), hr, subj, part)
    show("sabit (sim ortalamasi)", R["constant"])

    # --- aglar (EDA/sicaklik kullanmayanlar)
    nets = {"ppg_only": (("single", "ppg"), sorted((CV / "ppg_only").glob("f*_s*/model.pt"))),
            "mid_ppg_acc": (("mid", "ppg,acc"), sorted((CV / "mid_ppg_acc").glob("f*_s*/model.pt"))),
            "single_ppg_acc": (("single", "ppg,acc"), sorted((REV / "train" / "single_ppg_acc").glob("f*_s0/model.pt")))}
    idx = torch.arange(len(ws), device=dev)
    for m, ((kind, mods), cks) in nets.items():
        cks = [c for c in cks if (c.parent / "metrics.json").exists()]
        if not cks:
            continue
        model = HRNet(kind, tuple(mods.split(","))).to(dev)
        P = []
        for ck in cks:
            model.load_state_dict(torch.load(ck, map_location=dev, weights_only=True))
            model.eval()
            with torch.no_grad():                         # kucuk yiginlar, tam duyarlik: CPU'da da calisir, GPU bellegini zorlamaz
                P.append(torch.cat([model(ws.batch(idx[i:i + 256])[0]).float() for i in range(0, len(idx), 256)]).cpu().numpy())
        P = np.stack(P)
        np.save(REV / f"spc_pred_{m}.npy", P.astype(np.float32))
        R[m] = stats(P, hr, subj, part)
        show(f"{m} ({len(cks)} model)", R[m])
        R[m]["n_models"] = len(cks)
        e = P - hr
        R[m]["bins"] = [{"lo": lo, "hi": hi, "n": int(k.sum()), "mae": float(np.abs(e[:, k]).mean()), "bias": float(e[:, k].mean())}
                        for lo, hi in ((40, 90), (90, 130), (130, 150), (150, 220)) for k in [(hr >= lo) & (hr < hi)]]
        R[m]["slope"] = float(np.mean([np.polyfit(hr, q, 1)[0] for q in P]))
        s0 = [i for i, c in enumerate(cks) if c.parent.name.endswith("_s0")]
        if 0 < len(s0) < len(cks):
            R[m + "_seed0"] = stats(P[s0], hr, subj, part)
            show(f"{m} (tohum 0)", R[m + "_seed0"])
    (REV / "spc.json").write_text(json.dumps(R, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
