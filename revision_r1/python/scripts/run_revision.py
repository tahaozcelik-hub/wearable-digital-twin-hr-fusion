"""Trainings of the revision (round 1): window length, loss function, acceleration only, TCN and source-model controls.

    python -I scripts/run_revision.py --groups acc,loss,tcn,pa,win [--workers 3] [--folds 0,1,2,3,4]
    python -I scripts/run_revision.py --groups data --data uncal,halfA,halfB,v3

Each run is one fold of the five-fold cross-validation with seed 0. The reference with 8 s windows and L1 loss is
runs/hr_cv/<model>/f<fold>_s0. Real data are never evaluated during training (--no-monitor); the PPG-DaLiA and WESAD
predictions are computed once at the end for the model selected on the simulated validation subjects.
Output: runs/revision_r1/train/<tag>/f<fold>_s0/{model.pt, metrics.json, pred.npz, train.log}
Finished runs are skipped; the caches (window length x dataset) are built one by one before the runs.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
OUT = ROOT / "runs" / "revision_r1" / "train"

ALL = "ppg,acc,eda,temp"
J = lambda kind, mods=ALL, **k: dict(kind=kind, mods=mods, win=8.0, loss="l1", balance=0.0, arch="cnn", data="v2") | k
GROUPS = {
    "acc": {"acc_only": J("single", "acc")},
    "pa": {"single_ppg_acc": J("single", "ppg,acc")},
    "loss": {"single_all_l2": J("single", loss="l2"), "single_all_huber": J("single", loss="huber"),
             "single_all_bal": J("single", balance=1.0)},
    "tcn": {"tcn_single_all": J("single", arch="tcn"), "tcn_mid_all": J("mid", arch="tcn"), "tcn_late_all": J("late", arch="tcn")},
    "win": {f"{n}_w{w:g}": J(k, win=w) for w in (4.0, 12.0) for n, k in (("single_all", "single"), ("mid_all", "mid"), ("late_all", "late"))},
    "data": {f"single_all_{d}": J("single", data=d) for d in ("uncal", "halfA", "halfB", "v3")},
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--data", default="", help="'data' grubunda yalniz bu veri kumeleri")
    ap.add_argument("--epochs", type=int, default=30)
    a = ap.parse_args()

    jobs = []
    for g in a.groups.split(","):
        for tag, j in GROUPS[g].items():
            if g == "data" and a.data and j["data"] not in a.data.split(","):
                continue
            for fold in map(int, a.folds.split(",")):
                out = OUT / tag / f"f{fold}_s0"
                if not (out / "metrics.json").exists():
                    jobs.append((tag, fold, out, j))
    combos = []                                           # onbellek gereksinimleri, kuyruk sirasinda
    for _, _, _, j in jobs:
        if (j["data"], j["win"]) not in combos:
            combos.append((j["data"], j["win"]))
    print(f"{len(jobs)} kosu yapilacak, {a.workers} paralel | onbellekler: {combos}", flush=True)

    base = [sys.executable, "-I", str(HERE / "train_hr.py")]
    prepared, prep = set(), None
    running, done, failed, t0, total = [], 0, [], time.time(), len(jobs)
    while jobs or running:
        if prep is None and combos:                      # onbellek hazirligi: ayni anda tek surec
            d, w = combos.pop(0)
            OUT.mkdir(parents=True, exist_ok=True)
            log = open(OUT / f"prepare_{d}_w{w:g}.log", "w", encoding="utf-8")
            prep = (subprocess.Popen(base + ["--prepare", "--out", str(OUT / "_prep"), "--data", d, "--win", str(w)],
                                     stdout=log, stderr=subprocess.STDOUT), log, (d, w))
        if prep is not None and prep[0].poll() is not None:
            prep[1].close()
            if prep[0].returncode == 0:
                prepared.add(prep[2])
            else:
                print(f"  ONBELLEK HATASI {prep[2]}", flush=True)
                jobs = [x for x in jobs if (x[3]["data"], x[3]["win"]) != prep[2]]
                total = done + len(running) + len(jobs)
            prep = None
        for item in [x for x in jobs if (x[3]["data"], x[3]["win"]) in prepared]:
            if len(running) >= a.workers:
                break
            jobs.remove(item)
            tag, fold, out, j = item
            out.mkdir(parents=True, exist_ok=True)
            log = open(out / "train.log", "w", encoding="utf-8")
            cmd = base + ["--kind", j["kind"], "--mods", j["mods"], "--name", tag, "--fold", str(fold), "--seed", "0",
                          "--epochs", str(a.epochs), "--data", j["data"], "--win", str(j["win"]), "--loss", j["loss"],
                          "--balance", str(j["balance"]), "--arch", j["arch"], "--out", str(out), "--no-monitor"]
            running.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log, f"{tag}/f{fold}"))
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
