# Data formats

## Simulated records

Each record is one MATLAB file (format v7), `sim_sXXXX_rYY.mat`, where `XXXX` is the virtual
subject and `YY` the repeat. A record holds 4 to 6 activity segments of 20 to 60 s each; the
records of the training set last 103 to 329 s.

| Field | Type | Rate | Content |
|---|---|---|---|
| `ppg` | N x 3 int32 | 100 Hz | ADC counts of the green, red and infrared channel (19 bit) |
| `ecg` | N x 1 int32 | 250 Hz | ADC counts of the single-lead ECG (18 bit, signed) |
| `acc` | N x 3 int16 | 50 Hz | ADC counts of the accelerometer (4096 counts per g) |
| `eda` | N x 1 int32 | 4 Hz | ADC counts of the skin conductance (65536 counts = 100 uS) |
| `temp` | N x 1 int16 | 4 Hz | ADC counts of the skin temperature (0.0078125 degC per count) |
| `fs` | struct | | sampling rates of the five signals (Hz) |
| `lab` | struct | 10 Hz | reference labels, see below |
| `ref` | struct | 4 Hz | true skin conductance `eda_uS` and true skin temperature `tskin` |
| `subj` | struct | | parameters of the virtual subject (`make_subject.m`) |
| `scen` | struct | | scenario: activity, duration and ambient light of each segment |
| `P` | struct | | all device parameters of the record, with the derived values in `P.d` |

Fields of `lab`:

| Field | Content |
|---|---|
| `t` | time (s) |
| `hr` | instantaneous heart rate (bpm) |
| `hr_s` | smooth heart rate trajectory (bpm) |
| `rr` | respiratory rate (breaths/min) |
| `act` | activity code: 0 rest, 1 walk, 2 run, 3 hand, 4 stairs, 5 cycle, 6 drive, 7 desk |
| `seg` | index of the scenario segment |
| `spo2` | oxygen saturation of the record (%) |
| `beat_t` | times of the R peaks (s) |
| `edges` | start and end times of the segments (s) |

The heart rate label of an 8 s window is 60 divided by the mean R-R interval of the beats in the
window (`python/twin/sim_io.py`). This matches the label definition of PPG-DaLiA.

## Datasets

| Folder | Subjects | Records | Content |
|---|---|---|---|
| `data/sim_train` | 1-200 | 2400 (133.4 h) | training and cross-validation; `manifest.csv` lists all records |
| `data/sim_robust/<condition>` | 201-240 | 160 per condition | robustness sweep; `conditions.csv` lists the 22 conditions |

The conditions of the robustness sweep are paired. Records with the same file name in two
condition folders have the same heart rate, motion and scenario; only the named factor differs.

| Condition | Changed factor |
|---|---|
| `nominal` | none |
| `oldparams` | earlier optical front-end values (as in `sim_train`) |
| `fitz1` ... `fitz6` | Fitzpatrick skin type I to VI for all subjects |
| `pi050`, `pi025`, `pi012` | perfusion index x 0.5, 0.25, 0.125 |
| `strap05`, `strap2`, `strap4` | strap looseness x 0.5, 2, 4 |
| `amb_dark`, `amb_indoor`, `amb_outdoor`, `amb_4x` | ambient photocurrent 5 nA, 0.3 uA (with flicker), 15 uA, 60 uA |
| `led030`, `led010`, `led003` | DC photocurrent target 0.3, 0.1, 0.03 uA (default 1 uA) |
| `worst` | skin type VI, perfusion x 0.25, strap x 2, ambient 60 uA |

## Run outputs

```text
runs/hr_cv/<model>/f<fold>_s<seed>/
    model.pt        weights of the best epoch (PyTorch state dict)
    metrics.json    training history and test metrics
    pred.npz        sim_idx, sim_pred (simulated test windows), dalia_pred (all PPG-DaLiA windows)
runs/hr_cv/summary.json      tables and statistics on simulation and PPG-DaLiA
runs/hr_wesad/summary.json   tables and statistics on WESAD
runs/hr_wesad/pred/          predictions on all WESAD windows, one file per network
runs/hr_ft/results.jsonl     one line per fine-tuning run
runs/hr_ft/pred/             predictions on the test subject, one file per run
runs/hr_ft/summary.json      tables and statistics of the fine-tuning experiment
runs/hr_robust/summary.json  tables and statistics of the robustness sweep
```

The outputs of the control experiments of the revision (`runs_revision_r1.zip`) are described in
`revision_r1/README.md`.

Model names: `ppg_only`, `early_all`, `mid_all`, `mid_ppg_acc`, `late_all`. Predictions are in bpm
and follow the window order of the caches built by `python/prepare_data.py`.
