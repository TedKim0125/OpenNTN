# SB-Kalman & BB-Kalman Channel Tracking on OpenNTN (3GPP TR 38.811) + Sionna 2

Reproduction of **Symbol-Based (SB) Kalman** and **Block-Based (BB) Kalman Channel Tracking** based on:
- **Paper 1**: T. Yue, A. Liu, and X. Liang, *"Block-Based Kalman Channel Tracking for LEO Satellite Communication With Massive MIMO,"* IEEE Commun. Lett., vol. 27, no. 2, pp. 645–649, Feb. 2023.
- **Ref. [14]**: J. Zhu, M. Fei Siyau, and K. Keong Loo, *"Channel Tracking Scheme Using Block-Based Kalman Algorithm for MIMO Wireless Systems,"* IEEE SPAWC, Jun. 2007.

## Compared Methods
- **Perfect CSI**: Genie-known true channel at every symbol (BER lower bound).
- **GA-Kalman**: Genie-Aided SB-Kalman using the true transmitted symbols in $\mathbf{D}_k$ (upper bound of SB-Kalman without decision errors).
- **SB-Kalman (DD, $B=1$)**: Practical Decision-Directed SB-Kalman using hard-detected QPSK symbols in $\mathbf{D}_k$.
- **BB-Kalman (DD, $B > 1$)**: Paper 1 Block-Based Kalman updating once per $B$-symbol block via block-stacked MMSE measurement fusion ($\mathbf{A}_{\text{blk}} = \mathbf{A}_{\text{sym}}^B$).

## Running Locally on Your NVIDIA RTX GPU

The code automatically detects CUDA (`--device auto`) and runs OpenNTN + Sionna 2 + vectorized SB/BB-Kalman on GPU when available.

### 1. Environment Setup (Local PC with NVIDIA RTX GPU)
```bash
# Install CUDA-enabled PyTorch (choose cu124 / cu126 / cu128 matching your NVIDIA driver)
python -m pip install torch --index-url https://download.pytorch.org/whl/cu124
python -m pip install "sionna-no-rt>=2.2.0,<3.0" matplotlib numpy scipy pytest
python -m pip install --no-deps -e .
```

### 2. Verify Unit Tests
```bash
python -m pytest experiments/sb_kalman/test_sb_kalman.py -v
```

### 3. Run Experiments
```bash
# Quick verification (CPU-friendly: 4x4 UPA for Exp. 2(a), 8x8 UPA for Exp. 3 & Exp. 5)
python -m experiments.sb_kalman.run_experiments --mode quick --device auto

# Full-scale RTX GPU run (16x16 = 256 UPA for Exp. 2(a), Exp. 3 & Exp. 5 with large Monte Carlo drops)
python -m experiments.sb_kalman.run_experiments --mode full --device auto

# Run a subset of experiments (e.g., only Exp. 4 and Exp. 5)
python -m experiments.sb_kalman.run_experiments --mode full --device auto --exps 4 5
```

Generated outputs under `experiments/sb_kalman/results/`:
- **Exp. 1 (2×2 Dual-Pol MIMO SB-Kalman, OpenNTN `NTN-CDL-C`, `h = 500 km`)** — 2 figures:
  - `exp1_fig1_tracking_trajectory.png`: Complex-plane tracking trajectories at SNR = 6, 12, 20 dB
  - `exp1_fig2_tracking_performance.png`: Combined 3-panel performance chart (Per-symbol NMSE, BER vs. SNR, Frame-average NMSE vs. SNR)
- **Exp. 2(a) & 2(b) (LEO UPA Downlink & Complexity Scaling, OpenNTN `NTN-CDL-C`)** — 2 figures:
  - `exp2a_fig1_ber_nmse_vs_snr.png`: Exp. 2(a) BER & NMSE vs. SNR (`h = 500 km` vs. `1000 km`)
  - `exp2b_fig1_complexity_scaling.png`: Exp. 2(b) Per-frame wall-clock runtime (`SB-Kalman` vs. `Perfect CSI`) & $\mathbf{P}_k$ covariance memory (`N_t = 2 ... 256`)
- **Exp. 3 (Random-Topology System-Level LEO mMIMO, OpenNTN `DenseUrban` / `Urban` / `SubUrban`)** — 3 figures + tables:
  - `exp3_fig1_ber_vs_snr.png`: 3-panel high-contrast BER vs. SNR (one per scenario)
  - `exp3_fig2_nmse_vs_snr.png`: Mean vs. Median channel NMSE vs. SNR across all 3 scenarios
  - `exp3_fig3_statistics.png`: Empirical CDF of per-link NMSE at SNR = 10 dB
  - `exp3_statistics.csv` / `exp3_statistics.md`: Statistical summary (mean, median, 5th/95th percentiles, outage rate)
- **Exp. 4 (Paper 1 Block-Based Kalman — BB-Kalman Verification on 2×2 Dual-Pol MIMO)** — 2 figures:
  - `exp4_fig1_bb_vs_sb_ber_nmse.png`: BER & NMSE vs. SNR comparing `Perfect CSI`, `SB-Kalman (B=1)`, and `BB-Kalman (B=5, 10, 20)`
  - `exp4_fig2_block_length_tradeoff.png`: BER vs. $B$ (Paper 1 Fig. 4), NMSE vs. $B$ (Paper 1 Fig. 5) with `SB-Kalman (B=1)` horizontal baselines, and Runtime & Updates ($F/B$) vs. $B$
- **Exp. 5 (Paper 1 Fig. 5 `MSE v.s. SNR` on Random-Topology System-Level LEO mMIMO, OpenNTN `SubUrban`)** — 1 figure + tables:
  - `exp5_fig1_mmimo_random_mse_vs_snr.png`: Mean NMSE vs. SNR (`B = 1, 5, 10, 20, 40, 50, 100`) and per-frame wall-clock speedup on $8\times 8$ (`quick`) / $16\times 16$ (`full`) UPA
  - `exp5_statistics.csv` / `exp5_statistics.md`: Per-block-length statistical summary across random links

