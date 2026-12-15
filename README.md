# Digital twin of a wrist-worn multimodal biosensor

Code for the study *"Component-Level Digital Twin of a Wrist-Worn Multimodal Biosensor:
Sim-to-Real Heart Rate Estimation and Robustness Analysis"*.

The repository has two parts:

- **MATLAB/Simulink** (`matlab/`): a model of a wrist device with five sensor chains
  (PPG, ECG, accelerometer, EDA, skin temperature). Each chain is built from data sheet values
  of real components. The model turns virtual subjects and activity scenarios into raw ADC
  recordings with exact reference labels.
- **Python/PyTorch** (`python/`): 1D-CNNs that estimate heart rate from 8 s windows with early,
  mid and late fusion of the sensor signals. The networks are trained on simulated data only and
  tested on two public datasets recorded with a real wrist device, PPG-DaLiA and WESAD.

The control experiments of the revised manuscript (window length, loss function, second
architecture, classical tracker, calibration, noise control, IEEE Signal Processing Cup 2015)
are in [`revision_r1/`](revision_r1/README.md), together with their result files.

## Results

Mean absolute error of the heart rate in bpm (mean over subjects; 5 folds x 3 seeds per model).
All networks are trained on simulated data only.

| Model | Inputs | Parameters | Simulation (200 subjects) | PPG-DaLiA (15 subjects) | WESAD (15 subjects) |
|---|---|---|---|---|---|
| PPG only | PPG | 0.87 M | 4.71 | 7.23 | 5.77 |
| Early fusion | PPG, ACC, EDA, TEMP | 0.88 M | **3.17** | **6.38** | **5.07** |
| Mid fusion | PPG, ACC, EDA, TEMP | 0.86 M | 3.32 | 7.03 | 5.57 |
| Mid fusion | PPG, ACC | 0.85 M | 3.36 | 7.04 | 5.52 |
| Late fusion | PPG, ACC, EDA, TEMP | 0.88 M | 3.78 | 7.23 | 5.88 |
| Spectral peak (no learning) | PPG | - | 15.31 | 16.56 | 11.48 |

The spectral peak row is the error over all windows. The repository also contains the fine-tuning
experiment on PPG-DaLiA (leave one subject out, 1 to 12 real training subjects) and the robustness
sweep over skin type, perfusion, strap looseness, ambient light and LED power (22 paired conditions).

## Repository layout

```text
matlab/
  device_params.m         component values of the device
  derive_params.m         quantities derived for the Simulink blocks
  build_wearable_twin.m   builds the Simulink model (wearable_twin.slx) from code
  make_subject.m          virtual subject
  make_scenario.m         activity scenario of a record
  gen_physiology.m        source signals: pulse, motion, ECG, EDA, temperature, ambient light
  generate_dataset.m      simulates records in parallel
  run_training_set.m      training dataset (200 subjects x 12 records)
  run_robustness.m        robustness dataset (40 subjects x 4 records x 22 conditions)
  run_trial.m             quick end-to-end check with one record
python/
  twin/                   package: data readers, preprocessing, models, statistics
  prepare_data.py         builds the window caches
  train_hr.py             trains one network
  run_cv.py               runs the 5-fold cross-validation with 3 seeds (75 trainings)
  summarize_cv.py         results and statistics on simulation and PPG-DaLiA
  eval_wesad.py           zero-shot test on WESAD
  finetune_dalia.py       fine-tuning experiment on PPG-DaLiA
  summarize_ft.py         results and statistics of the fine-tuning experiment
  eval_robust.py          robustness sweep
  calib_compare.py        motion artefact statistics: simulation against PPG-DaLiA
  validate_ecg_ref.py     checks the ECG-derived reference heart rate
  summarize_sim.py        checks a simulated dataset and writes its record index
docs/DATA.md              format of the simulated records and of the result files
revision_r1/              code and result files of the control experiments of the revision (own README)
```

## Requirements

- MATLAB R2024b with Simulink and Signal Processing Toolbox. Parallel Computing Toolbox is
  optional and speeds up the generation.
- Python 3.9 or newer with the packages in `requirements.txt`. The results were produced with
  NumPy 2.0, SciPy 1.13 and PyTorch 2.7 on one NVIDIA GPU (16 GB). The scripts also run on a CPU
  in full precision; training is then slow and predictions differ by a few tenths of a bpm.

```bash
pip install -r requirements.txt
```

Run all Python scripts from the repository root.

## Data

**Simulated data and trained networks.** The two simulated datasets, the weights of the 75
trained networks and all result files are attached to the
[release v1.0.0](https://github.com/tahaozcelik-hub/wearable-digital-twin-hr-fusion/releases/tag/v1.0.0)
as `sim_train.zip`, `sim_robust.zip` and `runs.zip`. The same archives are deposited on Zenodo:
<https://doi.org/10.5281/zenodo.24886537>. Unpack the archives in the repository root.
This gives:

```text
data/sim_train/           2400 records, 133.4 h
data/sim_robust/<name>/   22 conditions, 160 records each
runs/                     trained networks, predictions and result summaries
```

You can also generate both datasets yourself (see below). The files are identical to the archived ones.

The 90 networks of the control experiments, their predictions and result files are attached to the
[release v1.1.0](https://github.com/tahaozcelik-hub/wearable-digital-twin-hr-fusion/releases/tag/v1.1.0)
as `runs_revision_r1.zip`; see [`revision_r1/README.md`](revision_r1/README.md).

**Real data.** PPG-DaLiA and WESAD are not included. Download them from the UCI Machine Learning
Repository and unpack them so that these folders exist:

```text
data/real/ppg_dalia/PPG_FieldStudy/S1/S1.pkl   ...  S15
data/real/wesad/WESAD/S2/S2.pkl                ...  S17
```

- PPG-DaLiA: <https://archive.ics.uci.edu/dataset/495/ppg+dalia>
- WESAD: <https://archive.ics.uci.edu/dataset/465/wesad+wearable+stress+and+affect+detection>

## How to reproduce

### 1. Generate the simulated data (MATLAB)

```matlab
cd matlab
run_trial            % one record with a printed check, about 10 s
run_training_set     % data/sim_train
run_robustness       % data/sim_robust
```

Every random seed follows from the record identity (subject, repeat), so the output does not
depend on the number of workers or on the order of the records. An interrupted run continues
where it stopped.

### 2. Build the window caches

```bash
python python/prepare_data.py
```

### 3. Train on simulation, test on simulation and PPG-DaLiA

```bash
python python/run_cv.py --workers 3
python python/summarize_cv.py
```

`run_cv.py` trains 5 models x 5 folds x 3 seeds. One training takes about 3 minutes on the GPU
named above. To train a single network:

```bash
python python/train_hr.py --model early_all --fold 0 --seed 0
```

### 4. Zero-shot test on WESAD

```bash
python python/eval_wesad.py
```

### 5. Fine-tuning with real data

```bash
python python/finetune_dalia.py
python python/summarize_ft.py
```

### 6. Robustness sweep

```bash
python python/eval_robust.py
```

### 7. Supporting checks

```bash
python python/validate_ecg_ref.py                    # reference heart rate from the chest ECG
python python/calib_compare.py --sim data/sim_train  # motion artefact: simulation against PPG-DaLiA
python python/summarize_sim.py --sim data/sim_train  # dataset statistics and record index
```

With the archived `runs/` folder you can skip the training and run steps 2, 4 and 6 and both
summary scripts directly.

## Notes on reproducibility

- The simulated records are reproduced bit for bit with MATLAB R2024b.
- The published training set was generated before five front-end values were checked against the
  data sheets. `run_training_set` restores these earlier values; `device_params.m` holds the
  checked ones, which the robustness dataset uses. The condition `oldparams` of the robustness
  sweep measures the effect of the earlier optical values (0.02 to 0.03 bpm).
- Training uses mixed precision on the GPU and is not bit-reproducible, so a new training gives
  slightly different numbers. The summary scripts recompute all tables from the saved predictions.
- The device model is a simulation built from data sheet values. It has not been compared with
  measurements of a physical prototype.

## Citation

If you use the code, please cite this repository; see `CITATION.cff`. If you use the simulated
data or the trained networks, please cite the Zenodo record,
[doi:10.5281/zenodo.24886537](https://doi.org/10.5281/zenodo.24886537).

## Licence

The code is released under the MIT licence. The simulated datasets and the trained networks are
released under CC BY 4.0. PPG-DaLiA and WESAD keep the terms of their authors.
