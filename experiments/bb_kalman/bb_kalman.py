"""Block-Based Kalman (BB-Kalman) tracker entry point (Paper 1, Eqs. 8-12).

Provides a dedicated ``BBKalmanTracker`` interface built on the shared vectorized
PyTorch Kalman engine in ``experiments.sb_kalman.sb_kalman`` so SB-Kalman and
BB-Kalman share a single verified mathematical implementation.
"""

from __future__ import annotations

from typing import Optional

from experiments.sb_kalman.config import KalmanConfig
from experiments.sb_kalman.sb_kalman import SBKalmanTracker, TrackingResult


class BBKalmanTracker(SBKalmanTracker):
    """Block-Based Kalman (BB-Kalman) tracker with block-stacked MMSE updates.

    Defaults to ``block_size=10`` when no ``KalmanConfig`` is supplied.
    Supports both MIMO spatial multiplexing (``run_mimo_block_kalman``) and
    Massive MIMO / MISO beamformed downlink (``run_miso_block_kalman``).
    """

    def __init__(self, cfg: Optional[KalmanConfig] = None) -> None:
        if cfg is None:
            cfg = KalmanConfig(block_size=10, a_mode="doppler_aware", init_csi_mode="pilot_ls")
        super().__init__(cfg)


__all__ = ["BBKalmanTracker", "KalmanConfig", "TrackingResult"]
