"""Build the window caches used by all experiments.

    python python/prepare_data.py

Reads data/sim_train, PPG-DaLiA and WESAD and writes data/cache/{sim_train, dalia, wesad}.npz.
Existing cache files are kept.
"""
from __future__ import annotations

from twin.config import DALIA, DALIA_NPZ, SIM_NPZ, SIM_TRAIN, WESAD, WESAD_NPZ
from twin.prep import build_dalia_cache, build_sim_cache, build_wesad_cache, ensure_cache


def main() -> None:
    ensure_cache(SIM_NPZ, build_sim_cache, SIM_TRAIN)
    ensure_cache(DALIA_NPZ, build_dalia_cache, DALIA)
    ensure_cache(WESAD_NPZ, build_wesad_cache, WESAD)
    print("caches ready")


if __name__ == "__main__":
    main()
