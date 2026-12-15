"""Heart rate estimation: training on simulated data, evaluation on the simulated test fold and, zero-shot, on
PPG-DaLiA and WESAD.

    python -I scripts/train_hr.py --kind single --mods ppg,acc,eda,temp --name single_all --fold 0

The best epoch is selected on the simulated validation subjects only; real data are never used for any selection.
Options added for the revision: --win (window length), --loss (l1, l2, huber), --balance (label-balanced sampling),
--arch (cnn, tcn), --data (training set variant), --no-monitor (no evaluation on real data during training).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from twin.data import WindowSet, spectral_peak_hr  # noqa: E402
from twin.models import HR_SCALE, HRNet  # noqa: E402
from twin import prep  # noqa: E402
from twin.prep import build_dalia_cache, build_sim_cache, build_wesad_cache  # noqa: E402

ROOT = HERE.parent.parent
CACHE = ROOT / "data" / "cache"
SIM_NPZ, DAL_NPZ = CACHE / "sim_hr_v1.npz", CACHE / "dalia_hr_v1.npz"
SIM_DATA = {"v1": ("sim", "sim_hr_v1.npz"),          # kalp hizi etkinlige sabit artisla bagli (ilk surum)
            "v2": ("sim_v2", "sim_hr_v2.npz"),       # efor kalp hizi rezervinin orani; toparlanma ve uyarilma eklendi
            # revizyon (1. tur): kalibrasyon ve kaynak model denetimleri
            "uncal": ("sim_uncal", "sim_hr_uncal.npz"),      # DaLiA ile kalibre edilen artefakt terimi olmadan
            "halfA": ("sim_halfA", "sim_hr_halfA.npz"),      # artefakt yasasi DaLiA deneklerinin A yarisina gore
            "halfB": ("sim_halfB", "sim_hr_halfB.npz"),      # ... B yarisina gore
            "v3": ("sim_v3", "sim_hr_v3.npz")}               # daha dusuk dinlenim kalp hizi, daha cok efor disi artis
SIM_ACT = ["dinlenme", "yuruyus", "kosu", "el", "merdiven", "bisiklet", "araba", "masa"]
DAL_ACT = ["gecis", "oturma", "merdiven", "langirt", "bisiklet", "araba", "yemek", "yuruyus", "calisma"]


def balance_weights(hr: torch.Tensor, power: float, cap: float = 10.0) -> torch.Tensor:
    """Kalp hizina gore dengeli ornekleme agirliklari: (5 bpm'lik kutu yogunlugu)^-power, en cok `cap` kat."""
    b = ((hr - 30.0) / 5.0).long().clamp(0, 39)
    dens = torch.bincount(b, minlength=40).float() / len(hr)
    w = (dens[b] / dens.max()).pow(-power).clamp(max=cap)
    return w / w.sum()


def sim_split(seed: int = 0) -> dict:
    """Denek bazli sabit ayrim: 140 egitim / 30 dogrulama / 30 test."""
    p = np.random.RandomState(seed).permutation(np.arange(1, 201))
    return {"train": sorted(p[:140].tolist()), "val": sorted(p[140:170].tolist()), "test": sorted(p[170:].tolist())}


def cv_split(fold: int, n_folds: int = 5, n_val: int = 30, seed: int = 0) -> dict:
    """Denek bazli k-kat ayrim: 40 test / 30 dogrulama / 130 egitim. Her denek tam bir katta test edilir."""
    p = np.random.RandomState(seed).permutation(np.arange(1, 201))
    folds = np.array_split(p, n_folds)
    rest = np.concatenate([folds[(fold + i) % n_folds] for i in range(1, n_folds)])
    return {"train": sorted(rest[n_val:].tolist()), "val": sorted(rest[:n_val].tolist()), "test": sorted(folds[fold].tolist())}


@torch.no_grad()
def predict(model, ws: WindowSet, idx: torch.Tensor, bs: int = 1024):
    model.eval()
    out, base = [], []
    for i in range(0, len(idx), bs):
        x, _ = ws.batch(idx[i:i + bs])
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(model(x).float())
        base.append(spectral_peak_hr(x["ppg"]))
    return torch.cat(out).cpu().numpy(), torch.cat(base).cpu().numpy()


def report(pred, base, ws: WindowSet, idx, act_names) -> dict:
    i = idx.cpu().numpy()
    hr, act, subj = ws.hr[idx].cpu().numpy(), ws.act[i], ws.subj[i]
    e, eb = np.abs(pred - hr), np.abs(base - hr)
    per_s = [e[subj == s].mean() for s in np.unique(subj)]
    return {
        "n": int(len(e)), "mae": float(e.mean()), "rmse": float(np.sqrt((e ** 2).mean())),
        "mae_subject_mean": float(np.mean(per_s)), "mae_subject_std": float(np.std(per_s)),
        "pearson": float(np.corrcoef(pred, hr)[0, 1]),
        "baseline_fft_mae": float(eb.mean()),
        "by_activity": {n: float(e[act == k].mean()) for k, n in enumerate(act_names) if (act == k).any()},
        "by_subject": {int(s): float(m) for s, m in zip(np.unique(subj), per_s)},
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="mid", choices=["single", "late", "mid"])
    ap.add_argument("--mods", default="ppg,acc,eda,temp")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None)
    ap.add_argument("--data", default="v2", choices=sorted(SIM_DATA))
    ap.add_argument("--balance", type=float, default=0.0, help="kalp hizina gore dengeli ornekleme ussu (0: kapali)")
    ap.add_argument("--fold", type=int, default=-1, help="5-kat capraz dogrulamada kat (0-4); -1: sabit 140/30/30 ayrim")
    ap.add_argument("--win", type=float, default=8.0, help="pencere suresi (s)")
    ap.add_argument("--prepare", action="store_true", help="yalniz onbellekleri olustur ve cik")
    ap.add_argument("--loss", default="l1", choices=["l1", "l2", "huber"])
    ap.add_argument("--arch", default="cnn", choices=["cnn", "tcn"])
    ap.add_argument("--out", default=None, help="cikti klasoru (verilmezse runs/hr veya runs/hr_cv)")
    ap.add_argument("--no-monitor", action="store_true", help="egitim sirasinda PPG-DaLiA hatasini hesaplama")
    a = ap.parse_args()
    mods = tuple(a.mods.split(","))
    name = a.name or f"{a.kind}_{'-'.join(mods)}_s{a.seed}"
    out = ROOT / "runs" / "hr" / name if a.fold < 0 else ROOT / "runs" / "hr_cv" / name / f"f{a.fold}_s{a.seed}"
    if a.out:
        out = Path(a.out)
    prep.set_window(a.win)
    tag = prep.win_tag()
    dal_npz, wes_npz = CACHE / f"dalia_hr_v1{tag}.npz", CACHE / f"wesad_hr_v1{tag}.npz"
    out.mkdir(parents=True, exist_ok=True)

    sim_dir, sim_npz = ROOT / "data" / SIM_DATA[a.data][0], CACHE / SIM_DATA[a.data][1].replace(".npz", f"{tag}.npz")
    if not sim_npz.exists():
        print("Simulasyon onbellegi olusturuluyor...", flush=True)
        build_sim_cache(sim_dir, sim_npz)
    if not dal_npz.exists():
        print("PPG-DaLiA onbellegi olusturuluyor...", flush=True)
        build_dalia_cache(ROOT / "data" / "real" / "ppg_dalia" / "PPG_FieldStudy", dal_npz)
    if a.out and not wes_npz.exists():
        print("WESAD onbellegi olusturuluyor...", flush=True)
        build_wesad_cache(ROOT / "data" / "real" / "wesad" / "WESAD", wes_npz)
    if a.prepare:
        return
    torch.backends.cudnn.benchmark = True

    torch.manual_seed(a.seed); np.random.seed(a.seed)
    dev = torch.device("cuda")
    sim, dal = WindowSet(sim_npz, dev), WindowSet(dal_npz, dev)
    sp = sim_split() if a.fold < 0 else cv_split(a.fold)
    tr, va, te = (sim.indices(sp[k]) for k in ("train", "val", "test"))
    w_bal = balance_weights(sim.hr[tr], a.balance) if a.balance > 0 else None
    dal_idx = torch.arange(len(dal), device=dev)

    model = HRNet(a.kind, mods, a.arch).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"{name}: {n_par / 1e6:.2f} M parametre | egitim {len(tr)} / dogrulama {len(va)} / test {len(te)} pencere | "
          f"DaLiA {len(dal)} pencere", flush=True)

    steps = a.epochs * (len(tr) // a.bs)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.15)
    scaler = torch.amp.GradScaler("cuda")
    best, hist, t0 = float("inf"), [], time.time()
    for ep in range(a.epochs):
        model.train()
        if w_bal is None:
            perm = tr[torch.randperm(len(tr), device=dev)]
        else:                                           # yerine koyarak, kalp hizina gore dengeli
            perm = tr[torch.multinomial(w_bal, len(tr), replacement=True)]
        tot = 0.0
        for i in range(0, len(perm) - a.bs + 1, a.bs):
            x, hr = sim.batch(perm[i:i + a.bs], train=True)
            with torch.autocast("cuda", dtype=torch.float16):
                pred = model(x)
            ps_, hs_ = pred.float() / HR_SCALE, hr / HR_SCALE
            if a.loss == "l1":
                loss = F.l1_loss(ps_, hs_)
            elif a.loss == "l2":
                loss = F.mse_loss(ps_, hs_)
            else:                                       # Huber, gecis noktasi 5 bpm
                loss = F.huber_loss(ps_, hs_, delta=5.0 / HR_SCALE)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
        pv, _ = predict(model, sim, va)
        mae_v = float(np.abs(pv - sim.hr[va].cpu().numpy()).mean())
        mae_d = float("nan")
        if not a.no_monitor:
            pd_, _ = predict(model, dal, dal_idx)
            mae_d = float(np.abs(pd_ - dal.hr.cpu().numpy()).mean())      # yalnizca izleme; secimde kullanilmaz
        hist.append({"epoch": ep + 1, "train_l1_bpm": tot / (len(tr) // a.bs) * HR_SCALE, "sim_val_mae": mae_v, "dalia_mae": mae_d})
        flag = ""
        if mae_v < best:
            best = mae_v
            torch.save(model.state_dict(), out / "model.pt")
            flag = " *"
        print(f"  epok {ep + 1:2d} | egitim {hist[-1]['train_l1_bpm']:5.2f} | sim dogrulama {mae_v:5.2f} | "
              f"DaLiA (izleme) {mae_d:5.2f} bpm{flag}", flush=True)

    model.load_state_dict(torch.load(out / "model.pt", weights_only=True))
    ps, bs_ = predict(model, sim, te)
    pd_, bd_ = predict(model, dal, dal_idx)
    extra = {}
    if a.out:                                           # revizyon kosulari: WESAD kestirimleri de saklanir (secimde kullanilmaz)
        wes = WindowSet(wes_npz, dev)
        extra["wesad_pred"] = predict(model, wes, torch.arange(len(wes), device=dev))[0].astype(np.float32)
    np.savez(out / "pred.npz", sim_idx=te.cpu().numpy(), sim_pred=ps.astype(np.float32), dalia_pred=pd_.astype(np.float32), **extra)
    res = {
        "name": name, "kind": a.kind, "mods": mods, "params": n_par, "seed": a.seed, "epochs": a.epochs,
        "data": a.data, "balance": a.balance, "fold": a.fold, "win": a.win, "loss": a.loss, "arch": a.arch,
        "train_minutes": (time.time() - t0) / 60, "best_sim_val_mae": best, "history": hist,
        "sim_test": report(ps, bs_, sim, te, SIM_ACT),
        "dalia_zero_shot": report(pd_, bd_, dal, dal_idx, DAL_ACT),
    }
    (out / "metrics.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    s, d = res["sim_test"], res["dalia_zero_shot"]
    print(f"\n{name} | {res['train_minutes']:.1f} dk")
    print(f"  simulasyon testi : MAE {s['mae']:.2f} bpm (spektral tepe {s['baseline_fft_mae']:.2f}) | r = {s['pearson']:.3f}")
    print("     etkinlik: " + ", ".join(f"{k} {v:.1f}" for k, v in s["by_activity"].items()))
    print(f"  DaLiA sifir atis : MAE {d['mae']:.2f} bpm, denek ort. {d['mae_subject_mean']:.2f} +- {d['mae_subject_std']:.2f} "
          f"(spektral tepe {d['baseline_fft_mae']:.2f}) | r = {d['pearson']:.3f}")
    print("     etkinlik: " + ", ".join(f"{k} {v:.1f}" for k, v in d["by_activity"].items()))


if __name__ == "__main__":
    main()
