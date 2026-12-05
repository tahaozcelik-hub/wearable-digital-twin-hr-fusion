"""Train one heart rate network on simulated data; test it on held-out simulated subjects and on PPG-DaLiA (zero-shot).

    python python/train_hr.py --model early_all --fold 0 --seed 0

The best epoch is selected on the simulated validation subjects only. PPG-DaLiA is monitored
during training but never used for any selection.
Output: runs/hr_cv/<model>/f<fold>_s<seed>/{model.pt, metrics.json, pred.npz}
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from twin.config import CV, DALIA, DALIA_ACT, DALIA_NPZ, MODELS, SIM_ACT, SIM_NPZ, SIM_TRAIN
from twin.data import WindowSet
from twin.engine import DEVICE, autocast, build_model, cv_split, load_weights, predict
from twin.models import HR_SCALE
from twin.prep import build_dalia_cache, build_sim_cache, ensure_cache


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
    ap.add_argument("--model", default="early_all", choices=list(MODELS))
    ap.add_argument("--fold", type=int, default=0, choices=range(5))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    a = ap.parse_args()
    out = CV / a.model / f"f{a.fold}_s{a.seed}"
    out.mkdir(parents=True, exist_ok=True)

    ensure_cache(SIM_NPZ, build_sim_cache, SIM_TRAIN)
    ensure_cache(DALIA_NPZ, build_dalia_cache, DALIA)

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    sim, dal = WindowSet(SIM_NPZ, DEVICE), WindowSet(DALIA_NPZ, DEVICE)
    split = cv_split(a.fold)
    tr, va, te = (sim.indices(split[k]) for k in ("train", "val", "test"))
    dal_idx = torch.arange(len(dal), device=DEVICE)

    model = build_model(a.model)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"{a.model}: {n_par / 1e6:.2f} M parameters | {len(tr)} training / {len(va)} validation / {len(te)} test windows | "
          f"PPG-DaLiA {len(dal)} windows", flush=True)

    steps = a.epochs * (len(tr) // a.bs)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.15)
    scaler = torch.amp.GradScaler(DEVICE.type, enabled=DEVICE.type == "cuda")
    best, hist, t0 = float("inf"), [], time.time()
    for ep in range(a.epochs):
        model.train()
        perm = tr[torch.randperm(len(tr), device=DEVICE)]
        tot = 0.0
        for i in range(0, len(perm) - a.bs + 1, a.bs):
            x, hr = sim.batch(perm[i:i + a.bs], train=True)
            with autocast():
                pred = model(x)
            loss = F.l1_loss(pred.float() / HR_SCALE, hr / HR_SCALE)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            tot += loss.item()
        mae_v = float(np.abs(predict(model, sim, va)[0] - sim.hr[va].cpu().numpy()).mean())
        mae_d = float(np.abs(predict(model, dal, dal_idx)[0] - dal.hr.cpu().numpy()).mean())
        hist.append({"epoch": ep + 1, "train_l1_bpm": tot / (len(tr) // a.bs) * HR_SCALE, "sim_val_mae": mae_v, "dalia_mae": mae_d})
        flag = ""
        if mae_v < best:
            best = mae_v
            torch.save(model.state_dict(), out / "model.pt")
            flag = " *"
        print(f"  epoch {ep + 1:2d} | train {hist[-1]['train_l1_bpm']:5.2f} | sim validation {mae_v:5.2f} | "
              f"PPG-DaLiA (monitor) {mae_d:5.2f} bpm{flag}", flush=True)

    load_weights(model, out / "model.pt")
    ps, bs_ = predict(model, sim, te)
    pd_, bd_ = predict(model, dal, dal_idx)
    np.savez(out / "pred.npz", sim_idx=te.cpu().numpy(), sim_pred=ps.astype(np.float32), dalia_pred=pd_.astype(np.float32))
    kind, mods = MODELS[a.model]
    res = {
        "name": a.model, "kind": kind, "mods": mods.split(","), "params": n_par, "seed": a.seed, "epochs": a.epochs,
        "fold": a.fold, "train_minutes": (time.time() - t0) / 60, "best_sim_val_mae": best, "history": hist,
        "sim_test": report(ps, bs_, sim, te, SIM_ACT),
        "dalia_zero_shot": report(pd_, bd_, dal, dal_idx, DALIA_ACT),
    }
    (out / "metrics.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    s, d = res["sim_test"], res["dalia_zero_shot"]
    print(f"\n{a.model} fold {a.fold} seed {a.seed} | {res['train_minutes']:.1f} min")
    print(f"  simulation test     : MAE {s['mae']:.2f} bpm (spectral peak {s['baseline_fft_mae']:.2f}) | r = {s['pearson']:.3f}")
    print(f"  PPG-DaLiA zero-shot : MAE {d['mae']:.2f} bpm, subject mean {d['mae_subject_mean']:.2f} +- {d['mae_subject_std']:.2f} "
          f"(spectral peak {d['baseline_fft_mae']:.2f}) | r = {d['pearson']:.3f}")


if __name__ == "__main__":
    main()
