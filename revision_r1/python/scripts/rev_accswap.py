"""Revision: do the networks estimate the heart rate from the acceleration? Acceleration exchange experiment.

    python -I scripts/rev_accswap.py

The acceleration input of every window is replaced by the acceleration of another window with similar movement
intensity (dynamic acceleration within +-15%); PPG, EDA and temperature stay in place. Two kinds of exchange:
  far   : the heart rate of the donor window differs by at least 20 bpm
  near  : the heart rate of the donor window differs by at most 5 bpm (control: effect of changing the acceleration itself)
In addition the acceleration input is set to zero (zero). If a network reads the heart rate from the acceleration
pattern, its estimate moves towards the heart rate of the donor in the 'far' exchange: the slope of the regression of
(estimate_exchanged - estimate_original) on (HR_donor - HR_original) is larger than 0
(0: the heart rate information in the acceleration is not used, 1: the estimate follows the acceleration completely).
Models: runs/hr_cv/<model>/f<fold>_s0 (seed 0, five folds). In the simulation each model is evaluated on its own test fold.
Output: runs/revision_r1/accswap.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import train_hr as T  # noqa: E402
from run_cv import MODELS  # noqa: E402
from twin.data import WindowSet  # noqa: E402
from twin.models import HRNet  # noqa: E402

OUT = T.ROOT / "runs" / "revision_r1"
CV = T.ROOT / "runs" / "hr_cv"
NAMES = ["single_all", "mid_all", "late_all", "mid_ppg_acc"]
MOVING_G = 0.05                                           # "hareketli" pencere esigi (g)


@torch.no_grad()
def a_rms(ws: WindowSet, bs: int = 8192) -> np.ndarray:
    out = []
    for i in range(0, len(ws), bs):
        x, _ = ws.batch(torch.arange(i, min(i + bs, len(ws)), device=ws.device))
        out.append((x["acc"] / 2.0).var(dim=2).sum(dim=1).sqrt().cpu())
    return torch.cat(out).numpy()


def donors(ar: np.ndarray, hr: np.ndarray, pool: np.ndarray, far: bool, rng: np.random.Generator, tries: int = 60) -> np.ndarray:
    """pool icindeki her pencere icin, yine pool icinden verici indeksi (-1: bulunamadi)."""
    order = pool[np.argsort(ar[pool])]
    pos = np.empty(len(ar), dtype=np.int64); pos[order] = np.arange(len(order))
    don = np.full(len(pool), -1, dtype=np.int64)
    la, p = np.log(ar + 1e-4), pos[pool]
    for _ in range(tries):
        need = np.flatnonzero(don < 0)
        if not len(need):
            break
        cand = order[np.clip(p[need] + rng.integers(-300, 301, len(need)), 0, len(order) - 1)]
        own = pool[need]
        dh = np.abs(hr[cand] - hr[own])
        ok = (np.abs(la[cand] - la[own]) < np.log(1.15)) & (cand != own) & ((dh >= 20.0) if far else (dh <= 5.0))
        don[need[ok]] = cand[ok]
    return don


@torch.no_grad()
def predict_swap(model, ws: WindowSet, idx: np.ndarray, don: np.ndarray | None, zero: bool = False, bs: int = 4096) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(idx), bs):
        x, _ = ws.batch(torch.from_numpy(idx[i:i + bs]).to(ws.device))
        if zero:
            x["acc"] = torch.zeros_like(x["acc"])
        elif don is not None:
            x["acc"] = ws.batch(torch.from_numpy(don[i:i + bs]).to(ws.device))[0]["acc"]
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(model(x).float())
    return torch.cat(out).cpu().numpy()


def summarize(hr, subj, ar, p0, p_sw, hr_don) -> dict:
    """Denek duzeyinde: ozgun ve takasli MAE; verici kalp hizina dogru cekilme egimi (denek basina, sonra ortalama)."""
    ids = np.unique(subj)
    mae0 = np.array([np.abs(p0[subj == s] - hr[subj == s]).mean() for s in ids])
    mae1 = np.array([np.abs(p_sw[subj == s] - hr[subj == s]).mean() for s in ids])
    r = {"n": int(len(hr)), "mae_orig": float(mae0.mean()), "mae_swap": float(mae1.mean()), "mae_swap_std": float(mae1.std()),
         "shift_abs": float(np.abs(p_sw - p0).mean())}
    if hr_don is not None:
        d, y = hr_don - hr, p_sw - p0
        r["slope"] = float((d * y).sum() / (d * d).sum())            # orijinden gecen en kucuk kareler egimi (havuzlanmis)
        sl = [float((d[subj == s] * y[subj == s]).sum() / (d[subj == s] ** 2).sum()) for s in ids if (subj == s).sum() >= 30]
        r["slope_subj_mean"], r["slope_subj_std"], r["n_subj"] = float(np.mean(sl)), float(np.std(sl)), len(sl)
    return r


def main() -> None:
    dev = torch.device("cuda")
    rng = np.random.default_rng(0)
    sets = {"sim": WindowSet(T.CACHE / "sim_hr_v2.npz", dev), "dalia": WindowSet(T.CACHE / "dalia_hr_v1.npz", dev),
            "wesad": WindowSet(T.CACHE / "wesad_hr_v1.npz", dev)}
    R = {}
    for dn, ws in sets.items():
        hr, ar = ws.hr.cpu().numpy(), a_rms(ws)
        R[dn] = {}
        acc_p = {m: {k: [] for k in ("idx", "p0", "far", "near", "zero", "dfar", "dnear")} for m in NAMES}
        for fold in range(5):
            pool = ws.indices(T.cv_split(fold)["test"]).cpu().numpy() if dn == "sim" else np.arange(len(ws))
            if dn != "sim" and fold > 0:
                d_far, d_near = D
            else:
                D = d_far, d_near = donors(ar, hr, pool, True, rng), donors(ar, hr, pool, False, rng)
            for m in NAMES:
                kind, mods = MODELS[m]
                model = HRNet(kind, tuple(mods.split(","))).to(dev)
                model.load_state_dict(torch.load(CV / m / f"f{fold}_s0" / "model.pt", weights_only=True))
                a = acc_p[m]
                a["idx"].append(pool); a["dfar"].append(d_far); a["dnear"].append(d_near)
                a["p0"].append(predict_swap(model, ws, pool, None))
                a["far"].append(predict_swap(model, ws, pool, np.where(d_far < 0, pool, d_far)))
                a["near"].append(predict_swap(model, ws, pool, np.where(d_near < 0, pool, d_near)))
                a["zero"].append(predict_swap(model, ws, pool, None, zero=True))
        for m in NAMES:
            a = acc_p[m]
            if dn == "sim":                                # katlar ayrik: pencereler uc uca eklenir
                idx, p0 = np.concatenate(a["idx"]), np.concatenate(a["p0"])
                P = {k: np.concatenate(a[k]) for k in ("far", "near", "zero")}
                dfar, dnear = np.concatenate(a["dfar"]), np.concatenate(a["dnear"])
            else:                                          # ayni pencereler: bes modelin kestirimi ortalanmadan, model basina ozetlenip ortalanir
                idx, dfar, dnear = a["idx"][0], a["dfar"][0], a["dnear"][0]
                p0, P = np.stack(a["p0"]), {k: np.stack(a[k]) for k in ("far", "near", "zero")}
            res = {}
            for sub, mask_fn in (("all", lambda i: np.ones(len(i), bool)), ("moving", lambda i: ar[i] >= MOVING_G), ("still", lambda i: ar[i] < MOVING_G)):
                for cond, don in (("far", dfar), ("near", dnear), ("zero", None)):
                    k = mask_fn(idx) & ((don >= 0) if don is not None else True)
                    if k.sum() < 200:
                        continue
                    args = lambda p, q: (hr[idx[k]], ws.subj[idx[k]], ar[idx[k]], p, q, hr[don[k]] if don is not None else None)
                    if p0.ndim == 1:
                        res[f"{sub}_{cond}"] = summarize(*args(p0[k], P[cond][k]))
                    else:
                        rs = [summarize(*args(p0[j][k], P[cond][j][k])) for j in range(len(p0))]
                        res[f"{sub}_{cond}"] = {q: (float(np.mean([r_[q] for r_ in rs])) if q != "n" else rs[0]["n"]) for q in rs[0]}
                    res[f"{sub}_{cond}"]["coverage"] = float(k.sum() / mask_fn(idx).sum())
            R[dn][m] = res
            f_, n_, z_ = res.get("all_far"), res.get("all_near"), res.get("all_zero")
            print(f"{dn:6s} {m:12s} | ozgun {f_['mae_orig']:5.2f} | uzak takas {f_['mae_swap']:5.2f} (egim {f_['slope']:+.3f}, kapsama {f_['coverage']:.2f}) | "
                  f"yakin takas {n_['mae_swap']:5.2f} (egim {n_['slope']:+.3f}) | sifir ivme {z_['mae_swap']:5.2f}", flush=True)
            mv = res.get("moving_far")
            if mv:
                print(f"{'':20s}| hareketli pencereler: ozgun {mv['mae_orig']:5.2f} | uzak takas {mv['mae_swap']:5.2f} (egim {mv['slope']:+.3f}) | "
                      f"yakin {res['moving_near']['mae_swap']:5.2f} | sifir {res['moving_zero']['mae_swap']:5.2f}", flush=True)
    (OUT / "accswap.json").write_text(json.dumps(R, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
