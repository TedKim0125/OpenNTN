# BB-Kalman Channel Tracking on OpenNTN (3GPP TR 38.811) + Sionna 2

Dedicated reproduction of **Block-Based (BB) Kalman Channel Tracking** from:
- **Paper 1**: T. Yue, A. Liu, and X. Liang, *"Block-Based Kalman Channel Tracking for LEO Satellite Communication With Massive MIMO,"* IEEE Commun. Lett., vol. 27, no. 2, pp. 645–649, Feb. 2023.

## Experiments Included
- **Exp. 4 (`--exps 4`)**: Small-scale $2\times 2$ dual-pol MIMO BB-Kalman verification & block-length tradeoff (`NTN-CDL-C`, $h = 500\text{ km}$, $0.1\%$ ephemeris-assisted residual Doppler, $B \in \{1, 2, 4, 5, 8, 10, 20, 40, 50, 100\}$):
  - `exp4_fig1_bb_vs_sb_ber_nmse.png`: BER & NMSE vs. SNR comparing `Perfect CSI`, `SB-Kalman (B=1)`, and `BB-Kalman (B=2, 5, 10, 20)`
  - `exp4_fig2_block_length_tradeoff.png`: BER vs. $B$ (Paper 1 Fig. 4), NMSE vs. $B$ (Paper 1 Fig. 5) with `SB-Kalman (B=1)` horizontal baselines, and Runtime & Updates ($F/B$) vs. $B$
- **Exp. 5 (`--exps 5`)**: Paper 1 Fig. 5 (`MSE v.s. SNR`) on random-topology system-level LEO Massive MIMO (`SubUrban`, $8\times 8$ UPA `quick` / $16\times 16 = 256$ UPA `full`, $B \in \{1, 5, 10, 20, 40, 50, 100\}$):
  - `exp5_fig1_mmimo_random_mse_vs_snr.png`: Mean NMSE vs. SNR and BER vs. SNR across random topologies
  - `exp5_statistics.csv` / `exp5_statistics.md`: Statistical summary & speedup table at `SNR = 10 dB`

## Quick Start (Local PC / NVIDIA RTX GPU)

```bash
# 1. Run BB-Kalman unit tests
pytest experiments/bb_kalman/test_bb_kalman.py -v

# 2. Quick verification (CPU or GPU)
python -m experiments.bb_kalman.run_experiments --mode quick --device auto

# 3. Full-scale RTX GPU run (16x16 = 256 UPA for Exp. 5)
python -m experiments.bb_kalman.run_experiments --mode full --device auto

# 4. Run only Exp. 5 (Paper 1 Fig. 5 on Massive MIMO)
python -m experiments.bb_kalman.run_experiments --mode full --device cuda --exps 5
```

All outputs are written to `experiments/bb_kalman/results/` (git-ignored).
