"""Standalone runner for Paper 1 Block-Based Kalman (BB-Kalman) experiments.

Runs the dedicated BB-Kalman experiment suite on OpenNTN (3GPP TR 38.811) + Sionna 2
and saves all figures, tables, and raw .npz outputs into ``experiments/bb_kalman/results/``:
  - Exp. 4: Small-scale 2x2 dual-pol MIMO BB-Kalman verification & block-length tradeoff
            (OpenNTN NTN-CDL-C, h = 500 km, 0.1% residual Doppler).
  - Exp. 5: Paper 1 Fig. 5 (MSE vs. SNR) on random-topology system-level LEO Massive MIMO
            (OpenNTN SubUrban, 8x8 UPA quick / 16x16 UPA full, B in {1,5,10,20,40,50,100}).

Usage:
    python -m experiments.bb_kalman.run_experiments --mode quick --device auto
    python -m experiments.bb_kalman.run_experiments --mode full --device auto
    python -m experiments.bb_kalman.run_experiments --mode full --device cuda --exps 5
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from experiments.sb_kalman.channel_wrapper import configure_sionna
from experiments.sb_kalman.run_experiments import (
    collect_environment,
    run_experiment_4_bb_kalman_small_mimo,
    run_experiment_5_mmimo_random_bb_mse_vs_snr,
)

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Paper 1 Block-Based Kalman (BB-Kalman) experiments on OpenNTN + Sionna 2"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="'auto' (CUDA RTX GPU if available, else CPU), 'cpu', or 'cuda:0'.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["quick", "full"],
        default="quick",
        help="'quick' for fast CPU verification; 'full' for RTX GPU Monte Carlo (16x16 UPA).",
    )
    parser.add_argument(
        "--upa-side",
        type=int,
        default=None,
        help="UPA side Nx=Ny for Exp. 5 (default: 8 in quick mode, 16 in full mode).",
    )
    parser.add_argument(
        "--exps",
        type=str,
        default="4,5",
        help="Comma-separated BB-Kalman experiments to run: '4', '5', or '4,5' (default).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    exps = {int(e) for e in args.exps.split(",") if e.strip()}
    invalid = exps - {4, 5}
    if invalid:
        raise ValueError(f"Unsupported BB-Kalman experiment IDs {sorted(invalid)}; choose from 4, 5.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    device = configure_sionna(args.device, precision="single", seed=args.seed)
    env = collect_environment(device)
    print("Environment:", json.dumps(env, indent=2))
    with open(RESULTS_DIR / "environment.json", "w") as f:
        json.dump(env, f, indent=2)

    snr_db_list = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 20.0]
    if args.mode == "quick":
        exp4_batch, exp4_nb = 64, 3
        upa5, exp5_topo, exp5_ut, exp5_drops = args.upa_side or 8, 16, 4, 2
    else:
        exp4_batch, exp4_nb = 256, 10
        upa5, exp5_topo, exp5_ut, exp5_drops = args.upa_side or 16, 32, 4, 4

    results = {}
    t0 = time.perf_counter()
    if 4 in exps:
        results.update({
            f"exp4_{k}": v
            for k, v in run_experiment_4_bb_kalman_small_mimo(
                device, snr_db_list, exp4_batch, exp4_nb, args.seed, results_dir=RESULTS_DIR
            ).items()
        })
    if 5 in exps:
        results.update({
            f"exp5_{k}": v
            for k, v in run_experiment_5_mmimo_random_bb_mse_vs_snr(
                device, snr_db_list, upa5, exp5_topo, exp5_ut, exp5_drops, args.seed,
                results_dir=RESULTS_DIR,
            ).items()
        })

    np.savez(RESULTS_DIR / f"bb_kalman_results_{args.mode}.npz", **results)
    print(f"\nTotal time {time.perf_counter() - t0:.1f}s. Figures and results saved to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
