"""Dedicated unit & integration tests for Block-Based Kalman (BB-Kalman)."""

import torch

from experiments.bb_kalman.bb_kalman import BBKalmanTracker, KalmanConfig
from experiments.sb_kalman.channel_wrapper import OpenNTNChannelWrapper, configure_sionna
from experiments.sb_kalman.config import ChannelConfig, FrameConfig


def test_bb_kalman_mimo_b1_matches_sb_kalman():
    """BB-Kalman with B=1 must match SB-Kalman bit-for-bit on 2x2 OpenNTN CDL-C."""
    device = configure_sionna("cpu", precision="single", seed=101)
    ch_cfg = ChannelConfig(
        model_type="cdl", cdl_profile="C", carrier_frequency=20e9, satellite_height=500e3,
        elevation_angle=30.0, k_factor_db=10.0, ut_speed_kmh=5.0,
        bs_rows=1, bs_cols=1, bs_polarization="dual", bs_polarization_type="cross",
        ut_rows=1, ut_cols=1, ut_polarization="dual", ut_polarization_type="cross",
        doppler_mode="doppler_aware", doppler_residual_ratio=0.001,
    )
    frame_cfg = FrameConfig(data_rate_bps=960e3, frame_length=40)
    wrapper = OpenNTNChannelWrapper(ch_cfg, frame_cfg, device=device, precision="single")
    tracker = BBKalmanTracker(KalmanConfig(block_size=1, a_mode="doppler_aware"))

    H = wrapper.sample_channel(4, 40)
    bits, syms = wrapper.generate_qpsk_symbols(4, 40, 2)
    A = tracker.build_transition_matrix(
        2, frame_cfg.symbol_duration_s, wrapper.estimated_sat_doppler_hz, 92.6, device, wrapper.cdtype
    )

    torch.manual_seed(7)
    res_sb = tracker.run_mimo_multiplexing(
        H, bits, syms, 12.0, wrapper.hard_detect_qpsk, wrapper.calc_ber, A, mode="sb_kalman"
    )
    torch.manual_seed(7)
    res_bb1 = tracker.run_mimo_block_kalman(
        H, bits, syms, 12.0, wrapper.hard_detect_qpsk, wrapper.calc_ber, A, block_size=1, mode="bb_kalman"
    )
    assert abs(res_sb.avg_mse - res_bb1.avg_mse) < 1e-5
    assert abs(res_sb.ber - res_bb1.ber) < 1e-6


def test_bb_kalman_miso_random_topology_suburban():
    """BB-Kalman (B=10) runs cleanly on OpenNTN SubUrban random-topology mMIMO."""
    device = configure_sionna("cpu", precision="single", seed=202)
    ch_cfg = ChannelConfig(
        model_type="sub_urban", carrier_frequency=20e9, satellite_height=500e3,
        elevation_angle=30.0, bs_rows=4, bs_cols=4,
        bs_polarization="single", bs_polarization_type="V", bs_antenna_pattern="38.901",
        ut_rows=1, ut_cols=1, ut_polarization="single", ut_polarization_type="V",
        ut_antenna_pattern="omni", doppler_mode="doppler_aware",
        doppler_residual_ratio=0.001, num_ut=2, ut_speed_min_kmh=0.0,
        ut_speed_max_kmh=30.0, indoor_probability=0.0, sys_los=None, point_bs_at_ut=True,
    )
    frame_cfg = FrameConfig(data_rate_bps=960e3, frame_length=40)
    wrapper = OpenNTNChannelWrapper(ch_cfg, frame_cfg, device=device, precision="single")
    tracker = BBKalmanTracker(KalmanConfig(block_size=10, a_mode="doppler_aware"))

    H = wrapper.sample_channel(2, 40)
    info = wrapper.last_link_info
    A = tracker.build_batched_transition_matrix(
        16, frame_cfg.symbol_duration_s, info["est_sat_doppler_hz"],
        info["ut_max_doppler_hz"], wrapper.cdtype,
    )
    bits, syms = wrapper.generate_qpsk_symbols(H.shape[0], 40, 1)
    res_bb = tracker.run_miso_block_kalman(
        H, bits, syms, 12.0, wrapper.hard_detect_qpsk, wrapper.calc_ber, A, block_size=10, mode="bb_kalman"
    )
    assert res_bb.avg_mse < 0.25
    assert res_bb.ber < 0.05
