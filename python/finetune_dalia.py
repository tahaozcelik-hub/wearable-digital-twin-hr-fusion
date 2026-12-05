"""Leave-one-subject-out experiment on PPG-DaLiA: does pre-training on simulation reduce the need for real data?

    python python/finetune_dalia.py                                      full experiment (resumes if interrupted)
    python python/finetune_dalia.py --tests 1 --models early_all --curve-sizes ""     small test run

Conditions for each test subject:
  zeroshot  model trained on simulation only
  scratch   random initialisation, trained on n real subjects
  finetune  starts from the simulation-trained weights, trained on the same n subjects
  replay    as finetune, but half of each batch is simulated data (only for the curve model)
The starting point (step 0) is also a candidate for the best step, so fine-tuning cannot be worse on
validation than the pre-trained model. Split: 1 test subject, 2 validation subjects (best step), and
nested training subsets of size n from the other 12. Pre-trained weights come from the cross-validation
runs with seed 0. All conditions use the same number of steps; the test subject is never used for selection.
Output: runs/hr_ft/results.jsonl (one line per run), runs/hr_ft/pred/*.npy (predictions on the test subject)
"""
from __future__ import annotations

import argparse
import copy
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from twin.config import CV, DALIA_ACT, DALIA_NPZ, HR_BINS, MODELS, ROOT, RUNS, SIM_NPZ
from twin.data import WindowSet
from twin.engine import DEVICE, autocast, build_model, cv_split, load_weights, predict
from twin.models import HR_SCALE

OUT = RUNS / "hr_ft"
STEPS, EVAL_EVERY, BS = 3000, 150, 512
LR = {"scratch": 2e-3, "finetune": 5e-4, "replay": 5e-4}


def loso_split(ids: list[int], test: int) -> tuple[list[int], list[int]]:
    """Validation subjects and the shuffled training pool; a training subset is the first n of the pool."""
    k = ids.index(test)
    val = [ids[(k + 1) % len(ids)], ids[(k + 2) % len(ids)]]
    pool = [s for s in ids if s != test and s not in val]
    return val, np.random.RandomState(1000 + test).permutation(pool).tolist()


def evaluate(model, dal: WindowSet, idx: torch.Tensor) -> tuple[np.ndarray, dict]:
    p, _ = predict(model, dal, idx)
    i = idx.cpu().numpy()
    hr, act = dal.hr[idx].cpu().numpy(), dal.act[i]
    e = p - hr
    res = {"mae": float(np.abs(e).mean()), "bias": float(e.mean()), "rmse": float(np.sqrt((e ** 2).mean())),
           "pearson": float(np.corrcoef(p, hr)[0, 1]),
           "by_activity": {n: float(np.abs(e[act == k]).mean()) for k, n in enumerate(DALIA_ACT) if (act == k).any()},
           "by_hr_bin": [[int(b.sum()), float(e[b].sum()), float(np.abs(e[b]).sum())]      # count, signed sum, absolute sum
                         for b in ((hr >= lo) & (hr < hi) for lo, hi in HR_BINS)]}
    return p, res


def train(model, dal: WindowSet, tr: torch.Tensor, va: torch.Tensor, lr: float, seed: int,
          sim: WindowSet | None = None, sim_tr: torch.Tensor | None = None) -> tuple[float, int]:
    g = torch.Generator(device=dal.device).manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=STEPS, pct_start=0.15)
    scaler = torch.amp.GradScaler(DEVICE.type, enabled=DEVICE.type == "cuda")
    hr_va = dal.hr[va].cpu().numpy()
    best, best_step = float(np.abs(predict(model, dal, va)[0] - hr_va).mean()), 0
    best_state = copy.deepcopy(model.state_dict())
    n_real = BS if sim is None else BS // 2
    for step in range(1, STEPS + 1):
        model.train()
        x, hr = dal.batch(tr[torch.randint(len(tr), (n_real,), device=dal.device, generator=g)], train=True)
        if sim is not None:
            xs, hs = sim.batch(sim_tr[torch.randint(len(sim_tr), (BS - n_real,), device=dal.device, generator=g)], train=True)
            x, hr = {k: torch.cat([x[k], xs[k]]) for k in x}, torch.cat([hr, hs])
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
        if step % EVAL_EVERY == 0:
            m = float(np.abs(predict(model, dal, va)[0] - hr_va).mean())
            if m < best:
                best, best_step, best_state = m, step, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return best, best_step


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--sizes", default="12", help="numbers of real training subjects for all models")
    ap.add_argument("--curve-model", default="early_all", help="model for the data efficiency curve")
    ap.add_argument("--curve-sizes", default="1,2,4,8")
    ap.add_argument("--tests", default=None, help="test subjects (default: all)")
    a = ap.parse_args()

    dal = WindowSet(DALIA_NPZ, DEVICE)
    sim = WindowSet(SIM_NPZ, DEVICE)
    ids = sorted(np.unique(dal.subj).tolist())
    tests = ids if a.tests is None else [int(s) for s in a.tests.split(",")]
    sizes = [int(s) for s in a.sizes.split(",")]
    curve = [int(s) for s in a.curve_sizes.split(",")] if a.curve_sizes else []

    jobs = []
    for test in tests:
        for name in a.models.split(","):
            jobs.append((name, test, 0, "zeroshot"))
            for n in sorted(set(sizes + (curve if name == a.curve_model else []))):
                jobs += [(name, test, n, "scratch"), (name, test, n, "finetune")]
                if name == a.curve_model:
                    jobs.append((name, test, n, "replay"))
    (OUT / "pred").mkdir(parents=True, exist_ok=True)
    res_file = OUT / "results.jsonl"
    done = set()
    if res_file.exists():
        done = {(r["model"], r["test"], r["n"], r["cond"]) for r in map(json.loads, res_file.read_text(encoding="utf-8").splitlines())}
    jobs = [j for j in jobs if j not in done]
    print(f"{len(jobs)} runs to do ({len(done)} done)", flush=True)

    t0 = time.time()
    for j, (name, test, n, cond) in enumerate(jobs):
        val, pool = loso_split(ids, test)
        te, va = dal.indices([test]), dal.indices(val)
        seed = 100 * test + n
        fold = ids.index(test) % 5
        torch.manual_seed(seed)
        model = build_model(name)
        ckpt = CV / name / f"f{fold}_s0" / "model.pt"
        row = {"model": name, "test": test, "n": n, "cond": cond, "val": val, "train": pool[:n], "seed": seed}
        if cond != "scratch":
            load_weights(model, ckpt)
            row["pretrained"] = ckpt.relative_to(ROOT).as_posix()
        if cond != "zeroshot":
            tr = dal.indices(pool[:n])
            row["n_train_windows"] = int(len(tr))
            replay = cond == "replay"
            sim_tr = sim.indices(cv_split(fold)["train"]) if replay else None
            row["val_mae"], row["best_step"] = train(model, dal, tr, va, LR[cond], seed, sim if replay else None, sim_tr)
        else:
            row["val_mae"] = float(np.abs(predict(model, dal, va)[0] - dal.hr[va].cpu().numpy()).mean())
        pred, row["test_res"] = evaluate(model, dal, te)
        np.save(OUT / "pred" / f"{name}_{cond}_n{n:02d}_S{test:02d}.npy", pred.astype(np.float32))
        with open(res_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(f"  [{j + 1}/{len(jobs)}] {name:12s} S{test:<2d} {cond:8s} n={n:2d} step {row.get('best_step', 0):4d} | "
              f"validation {row['val_mae']:5.2f} | test MAE {row['test_res']['mae']:5.2f} bpm | {(time.time() - t0) / 60:.0f} min", flush=True)
    print(f"Done | {(time.time() - t0) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
