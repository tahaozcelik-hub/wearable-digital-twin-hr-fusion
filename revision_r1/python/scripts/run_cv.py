"""Five-fold cross-validation with several seeds: runs all (model, fold, seed) trainings in parallel.

    python -I scripts/run_cv.py [--workers 3] [--seeds 0,1,2] [--epochs 30] [--models ppg_only,single_all,...]

Finished runs (metrics.json present) are skipped, so an interrupted execution continues where it stopped.
Output: runs/hr_cv/<model>/f<fold>_s<seed>/
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
MODELS = {                                   # ad: (tur, girisler)
    "ppg_only": ("single", "ppg"),
    "single_all": ("single", "ppg,acc,eda,temp"),
    "late_all": ("late", "ppg,acc,eda,temp"),
    "mid_all": ("mid", "ppg,acc,eda,temp"),
    "mid_ppg_acc": ("mid", "ppg,acc"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--models", default=",".join(MODELS))
    a = ap.parse_args()

    jobs = []
    for seed in map(int, a.seeds.split(",")):            # once tum modellerin ayni tohumu: yarida kesilse de dengeli kalir
        for fold in map(int, a.folds.split(",")):
            for name in a.models.split(","):
                out = ROOT / "runs" / "hr_cv" / name / f"f{fold}_s{seed}"
                if not (out / "metrics.json").exists():
                    jobs.append((name, fold, seed, out))
    print(f"{len(jobs)} kosu yapilacak, {a.workers} paralel", flush=True)

    running, done, failed, t0 = [], 0, [], time.time()
    total = len(jobs)
    while jobs or running:
        while jobs and len(running) < a.workers:
            name, fold, seed, out = jobs.pop(0)
            out.mkdir(parents=True, exist_ok=True)
            kind, mods = MODELS[name]
            log = open(out / "train.log", "w", encoding="utf-8")
            cmd = [sys.executable, "-I", str(HERE / "train_hr.py"), "--kind", kind, "--mods", mods, "--name", name,
                   "--fold", str(fold), "--seed", str(seed), "--epochs", str(a.epochs), "--data", "v2"]
            running.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log, f"{name}/f{fold}_s{seed}"))
        time.sleep(5)
        for item in running[:]:
            proc, log, tag = item
            if proc.poll() is None:
                continue
            log.close(); running.remove(item); done += 1
            if proc.returncode != 0:
                failed.append(tag)
            print(f"  [{done}/{total}] {tag} {'TAMAM' if proc.returncode == 0 else 'HATA'} | {(time.time() - t0) / 60:.0f} dk", flush=True)
    print(f"Bitti: {done - len(failed)} basarili, {len(failed)} hatali {failed} | {(time.time() - t0) / 60:.0f} dk", flush=True)


if __name__ == "__main__":
    main()
