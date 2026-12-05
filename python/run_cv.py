"""Run the 5-fold cross-validation with several seeds: all (model, fold, seed) trainings, in parallel.

    python python/run_cv.py [--workers 3] [--seeds 0,1,2] [--folds 0,1,2,3,4] [--epochs 30] [--models ppg_only,early_all]

Finished runs (metrics.json exists) are skipped, so an interrupted run can be resumed.
Output: runs/hr_cv/<model>/f<fold>_s<seed>/{model.pt, metrics.json, pred.npz, train.log}
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

from twin.config import CV, MODELS

TRAIN = Path(__file__).resolve().parent / "train_hr.py"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--models", default=",".join(MODELS))
    a = ap.parse_args()

    jobs = []
    for seed in map(int, a.seeds.split(",")):
        for fold in map(int, a.folds.split(",")):
            for name in a.models.split(","):
                out = CV / name / f"f{fold}_s{seed}"
                if not (out / "metrics.json").exists():
                    jobs.append((name, fold, seed, out))
    print(f"{len(jobs)} runs to do, {a.workers} in parallel", flush=True)

    running, done, failed, t0 = [], 0, [], time.time()
    total = len(jobs)
    while jobs or running:
        while jobs and len(running) < a.workers:
            name, fold, seed, out = jobs.pop(0)
            out.mkdir(parents=True, exist_ok=True)
            log = open(out / "train.log", "w", encoding="utf-8")
            cmd = [sys.executable, str(TRAIN), "--model", name, "--fold", str(fold), "--seed", str(seed), "--epochs", str(a.epochs)]
            running.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log, f"{name}/f{fold}_s{seed}"))
        time.sleep(5)
        for item in running[:]:
            proc, log, tag = item
            if proc.poll() is None:
                continue
            log.close()
            running.remove(item)
            done += 1
            if proc.returncode != 0:
                failed.append(tag)
            print(f"  [{done}/{total}] {tag} {'ok' if proc.returncode == 0 else 'FAILED'} | {(time.time() - t0) / 60:.0f} min", flush=True)
    print(f"Done: {done - len(failed)} ok, {len(failed)} failed {failed} | {(time.time() - t0) / 60:.0f} min", flush=True)


if __name__ == "__main__":
    main()
