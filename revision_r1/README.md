# Control experiments of the revised manuscript

This folder holds the code and the result files of the experiments that were added in the
revision of the manuscript: control conditions of the robustness sweep, window length, loss
function and label balancing, a modified source model, the use of the acceleration, a classical
tracker, a second architecture (TCN), the dependence on the calibration, and an independent
dataset with intense movement (IEEE Signal Processing Cup 2015).

The folder is a snapshot of the working code **as it was executed**. It is self-contained and
does not import anything from `matlab/` or `python/` in the repository root. It differs from
the cleaned code in the root in three ways:

- It uses the working names (table below). The networks and data files are the same.
- Comments, messages and activity keys inside the files are partly in Turkish. The header of
  every revision script describes its method and output in English.
- Paths are relative to this folder: the scripts read `revision_r1/data/` and write
  `revision_r1/runs/`.

| Root of the repository | This folder |
|---|---|
| `early_all` (early fusion) | `single_all` |
| fusion kind `early` | `single` |
| `data/sim_train`, cache `sim_train.npz` | `data/sim_v2`, cache `sim_hr_v2.npz` |
| `data/sim_robust` | `data/sim_robust` |
| `python/<script>.py` | `python/scripts/<script>.py` |
| option `legacy_ppg` of `generate_dataset` | option `oldp` (earlier values of the PPG front end, as in the published training set) |

## Contents

```text
matlab/                    device model and generation code with the options of the revision
  run_revision_r1.m        additional simulations (steps: robust, doe, uncal, v3, half)
python/twin/               package: readers, preprocessing (window length as a parameter), models (CNN and TCN)
python/scripts/
  train_hr.py              training of one network (options --win, --loss, --balance, --arch, --data)
  run_revision.py          queue of the 90 additional trainings
  rev_summary.py           subject-level results and paired tests of the additional trainings
  rev_robust.py            control conditions of the robustness sweep
  rev_accswap.py           exchange of the acceleration between windows
  rev_tracker.py           classical acceleration-assisted tracker
  rev_calib_fit.py         recalibration of the artefact law with half of the PPG-DaLiA subjects
  rev_spc.py               zero-shot evaluation on the IEEE Signal Processing Cup 2015 recordings
  rev_complexity.py        parameters, receptive field and multiply-accumulate operations
  rev_signal_stats.py      signal statistics of simulated and real recordings
  revision_metrics.py      subject-level MAPE, baseline statistics, fine-tuning counts
  run_cv.py, summarize_cv.py, eval_wesad.py, calib_compare.py   working versions of the main scripts (imported by the above)
results/                   result files (JSON) from which the tables of the manuscript are built
```

## Experiments, scripts and result files

| Experiment (section of the manuscript) | Simulated data | Training tags (`run_revision.py`) | Evaluation | Result file |
|---|---|---|---|---|
| Electronic noise, skin type sensitivity (4.5, Table 11) | `sim_robust_r1` (step `robust`) | none | `rev_robust.py` | `robust_r1.json` |
| Window length 4, 8, 12 s (4.7.1, Table 12) | `sim_v2` | group `win`: `single_all_w4`, `mid_all_w4`, `late_all_w4`, `..._w12` | `rev_summary.py` | `ablations.json` |
| Loss function, label balancing (4.7.2, Table 13) | `sim_v2` | group `loss`: `single_all_l2`, `single_all_huber`, `single_all_bal` | `rev_summary.py` | `ablations.json` |
| Modified source model (4.7.2, Table 13) | `sim_v3` (step `v3`) | group `data`: `single_all_v3` | `rev_summary.py` | `ablations.json` |
| Acceleration only, decoupled heart rate, exchange (4.7.3, Table 14) | `sim_robust_r1/decoupled` | group `acc`: `acc_only` | `rev_robust.py`, `rev_accswap.py` | `robust_r1.json`, `accswap.json` |
| Classical tracker (4.7.4, Table 15) | none | none | `rev_tracker.py --tune` | `tracker.json`, `tracker_detail.json` |
| Second architecture, TCN (4.7.4, Table 15) | `sim_v2` | group `tcn`: `tcn_single_all`, `tcn_mid_all`, `tcn_late_all` | `rev_summary.py` | `ablations.json` |
| Dependence on the calibration (4.7.5, Table 16) | `sim_calib_r1` (step `doe`), `sim_halfA`, `sim_halfB` (step `half`), `sim_uncal` (step `uncal`) | group `data`: `single_all_halfA`, `single_all_halfB`, `single_all_uncal` | `rev_calib_fit.py`, `rev_summary.py` | `calib_fit.json`, `ablations.json` |
| IEEE Signal Processing Cup 2015 (4.8, Table 17) | none | group `pa`: `single_ppg_acc` | `rev_spc.py --build` | `spc.json` |
| Receptive field and cost (3.8, Table 5) | none | none | `rev_complexity.py` | `complexity.json` |
| Signal statistics (Figure 7) | `sim_v2` | none | `rev_signal_stats.py` | `signal_stats.json` |
| MAPE, baseline statistics, fine-tuning counts (Tables 6 and 8) | none | none | `revision_metrics.py` | `metrics.json` |

Every training is one fold of the five-fold cross-validation with seed 0 (five networks per tag,
90 networks in total). In the result files the reference is the corresponding network of the main
experiment with seed 0. All values are subject-level means; tests are paired Wilcoxon signed-rank
tests over subjects.

## Trained networks and predictions

The weights of the 90 networks, their predictions on the three datasets and all result files are
attached to the release
[v1.1.0](https://github.com/tahaozcelik-hub/wearable-digital-twin-hr-fusion/releases/tag/v1.1.0)
as `runs_revision_r1.zip`. Unpack it in this folder; it creates

```text
revision_r1/runs/revision_r1/train/<tag>/f<fold>_s0/{model.pt, metrics.json, pred.npz}
revision_r1/runs/revision_r1/*.json, *.npy
```

The additional simulated datasets (about 4 GB) are not archived. `run_revision_r1.m` regenerates
them; every random seed follows from the record identity, as in the main datasets.

## How to run

1. Data. Copy or link `data/sim_train` of the main archive to `revision_r1/data/sim_v2` and
   `data/sim_robust` to `revision_r1/data/sim_robust`. Place PPG-DaLiA and WESAD in
   `revision_r1/data/real/` as described in the main README. For Section 4.8, download the
   recordings of the IEEE Signal Processing Cup 2015 in the windowed form of the Monash
   regression archive (<https://doi.org/10.5281/zenodo.3902710>) and unpack them to
   `revision_r1/data/real/spc2015_zenodo/`.
2. Networks of the main experiment. The evaluation scripts read the seed-0 networks of the main
   experiment under the working names. Copy `runs/hr_cv/<model>` and `runs/hr_wesad/pred` of the
   main archive to `revision_r1/runs/`, and rename `early_all` to `single_all` (folder name and
   the prefix of the WESAD prediction files). The files themselves are identical.
3. Simulations (MATLAB R2024b, one MATLAB session at a time):

   ```matlab
   cd revision_r1/matlab
   run_revision_r1({'robust', 'doe', 'uncal', 'v3'})
   % then: python -I python/scripts/rev_calib_fit.py   (writes data/sim_calib_r1/fit.csv)
   run_revision_r1({'half'})
   ```

4. Trainings and evaluations (from `revision_r1/python`):

   ```bash
   python -I scripts/run_revision.py --groups acc,pa,win,loss,tcn,data --workers 3
   python -I scripts/rev_summary.py
   python -I scripts/rev_robust.py
   python -I scripts/rev_accswap.py
   python -I scripts/rev_tracker.py --tune
   python -I scripts/rev_spc.py --build --device cpu
   python -I scripts/rev_complexity.py
   ```

   One training takes about 3 minutes for the CNN with 8 s windows, 4.5 minutes with 12 s windows
   and 7 minutes for the TCN on one NVIDIA GPU with 16 GB. Do not run a second GPU job next to the
   queue with three workers: with 12 s windows the memory of a 16 GB card is nearly used up.

With the archive of step "Trained networks and predictions" unpacked, the trainings can be
skipped and the evaluation scripts recompute the result files from the stored predictions.

## Notes

- The training sets of the revision (`sim_uncal`, `sim_v3`, `sim_halfA`, `sim_halfB`) were
  generated with the same front-end values as the published training set (`oldp` option), so that
  they are comparable with it. The control conditions of the robustness sweep use the checked
  values of `device_params.m`, as the published robustness dataset does.
- The tracker was tuned on the simulated subjects 1 to 50 only; no real recording was used for
  any design choice.
- Training uses mixed precision and is not bit-reproducible; a new training gives slightly
  different numbers. The evaluation scripts are deterministic given the stored predictions.
