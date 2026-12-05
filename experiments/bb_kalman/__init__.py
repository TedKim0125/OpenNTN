"""Block-Based (BB) Kalman Channel Tracking experiments on OpenNTN + Sionna 2.

Reproduces Paper 1 (Yue, Liu, Liang, IEEE Commun. Lett. 2023):
- Exp. 4: Small-scale 2x2 dual-pol MIMO BB-Kalman verification & block-length tradeoff.
- Exp. 5: Paper 1 Fig. 5 (MSE vs. SNR) on random-topology system-level LEO Massive MIMO.
"""

from .bb_kalman import BBKalmanTracker

__all__ = ["BBKalmanTracker"]
