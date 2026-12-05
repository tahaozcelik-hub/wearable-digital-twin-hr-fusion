"""Paths, model configurations and label names shared by all scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RUNS = ROOT / "runs"
CACHE = DATA / "cache"

SIM_TRAIN = DATA / "sim_train"
SIM_ROBUST = DATA / "sim_robust"
DALIA = DATA / "real" / "ppg_dalia" / "PPG_FieldStudy"
WESAD = DATA / "real" / "wesad" / "WESAD"

SIM_NPZ = CACHE / "sim_train.npz"
DALIA_NPZ = CACHE / "dalia.npz"
WESAD_NPZ = CACHE / "wesad.npz"

CV = RUNS / "hr_cv"

# name: (fusion kind, inputs)
MODELS = {
    "ppg_only": ("early", "ppg"),
    "early_all": ("early", "ppg,acc,eda,temp"),
    "late_all": ("late", "ppg,acc,eda,temp"),
    "mid_all": ("mid", "ppg,acc,eda,temp"),
    "mid_ppg_acc": ("mid", "ppg,acc"),
}

SIM_ACT = ["rest", "walk", "run", "hand", "stairs", "cycle", "drive", "desk"]
DALIA_ACT = ["transition", "sitting", "stairs", "table_soccer", "cycling", "driving", "lunch", "walking", "working"]
WESAD_LABELS = ["transition", "baseline", "stress", "amusement", "meditation", "other"]

HR_BINS = ((40, 70), (70, 90), (90, 110), (110, 130), (130, 150), (150, 210))
