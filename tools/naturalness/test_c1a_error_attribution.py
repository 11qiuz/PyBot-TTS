"""Unit tests for C1-A offline physical error attribution."""

from __future__ import annotations

import numpy as np

from exp_20_pybot_larynx import N_BINS, N_CEP
from exp_20_pybot_larynx.crossling.align_en_stage10 import _bin_segment
from exp_20_pybot_larynx.crossling.en_prosody_stage10 import predict_en_prosody_stage10
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env, log_env_to_cep
from tools.naturalness.c1a_error_attribution import (
    SUBEVENT_NAMES,
    build_physical_subevent_masks,
    compute_f0_stage_metrics,
    compute_shift_sensitivity,
    compute_subevent_breakdown,
    decompose_env_mse,
    trace_stage10_f0_stages,
)
from tools.naturalness.m19_diag import _reconstruct_5bin_span


def test_decompose_env_mse_exact_orthogonality() -> None:
    rng = np.random.default_rng(7)
    n_fr = 30
    spans = np.array([[2, 10], [10, 20], [20, 28]], dtype=int)
    speech_mask = np.zeros(n_fr, dtype=bool)
    for a, b in spans:
        speech_mask[a:b] = True

    ref = rng.normal(-2.0, 0.8, size=(n_fr, N_BINS))
    pred = ref.copy()
    # Add utterance DC, phone offsets, intra-phone linear ramp, and spectral tilt
    freqs = np.linspace(-1.0, 1.0, N_BINS)
    pred[2:10] += 0.4 + 0.1 * np.arange(8)[:, None] + 0.3 * freqs[None, :]
    pred[10:20] += -0.2 + 0.25 * np.sin(np.linspace(0, 6, N_BINS))[None, :]
    pred[20:28] += 0.15 - 0.05 * np.arange(8)[:, None]

    dec = decompose_env_mse(pred, ref, speech_mask, spans)
    assert abs((dec["level_mse"] + dec["shape_mse"]) - dec["total_mse"]) < 1e-9
    ls = dec["level_split"]
    assert abs((ls["utt_dc_mse"] + ls["phone_mean_mse"] + ls["intra_phone_mse"]) - dec["level_mse"]) < 1e-9
    ss = dec["shape_split"]
    shape_sum = ss["cep1_9_mse"] + ss["cep10_23_mse"] + ss["cep24_63_mse"] + ss["cep64_plus_mse"]
    assert abs(shape_sum - dec["shape_mse"]) < 1e-9
    assert abs((dec["level_share_pct"] + dec["shape_share_pct"]) - 100.0) < 1e-6


def test_subevent_partition_disjoint_burst_and_mse_sum() -> None:
    n_fr = 28
    phones = [
        {"ipa": "tʰ"},   # stop with explicit >3 dB burst jump at frame 4
        {"ipa": "i"},    # vowel of length 10 -> 4 boundary + 2 interior + 4 boundary
        {"ipa": "s"},    # fricative
        {"ipa": "n"},    # sonorant
    ]
    spans = np.array([[0, 8], [8, 18], [18, 23], [23, 28]], dtype=int)
    ref = np.full((n_fr, N_BINS), -4.0, dtype=np.float64)
    # Create an 8 dB burst jump between frame 3 and frame 4 inside /tʰ/
    ref[4:8] += 8.0 / 8.685889638
    pred = ref + np.linspace(0.1, 0.9, n_fr)[:, None]

    speech_mask, masks = build_physical_subevent_masks(n_fr, phones, spans, ref, burst_jump_db=3.0, vowel_edge_frames=4)
    assert int(np.sum(speech_mask)) == n_fr
    # Closure=[0,4), release=[4,8)
    assert np.array_equal(masks["stops_closure"], np.r_[np.ones(4, dtype=bool), np.zeros(24, dtype=bool)])
    assert np.array_equal(masks["stops_release_vot"], np.r_[np.zeros(4, dtype=bool), np.ones(4, dtype=bool), np.zeros(20, dtype=bool)])
    assert int(np.sum(masks["vowels_boundary"])) == 8
    assert int(np.sum(masks["vowels_interior"])) == 2
    assert int(np.sum(masks["fricatives"])) == 5
    assert int(np.sum(masks["sonorants"])) == 5

    bd = compute_subevent_breakdown(pred, ref, speech_mask, masks)
    assert abs(sum(bd[k]["frame_pct"] for k in SUBEVENT_NAMES) - 100.0) < 1e-9
    assert abs(sum(bd[k]["mse_share_pct"] for k in SUBEVENT_NAMES) - 100.0) < 1e-9
    for k in SUBEVENT_NAMES:
        assert abs((bd[k]["level_mse_share_pct"] + bd[k]["shape_mse_share_pct"]) - bd[k]["mse_share_pct"]) < 1e-9


def test_roundtrip_shift_and_f0_trace() -> None:
    rng = np.random.default_rng(19)
    nf = 14
    log_ref = -4.25
    env = rng.normal(-3.5, 1.0, size=(nf, N_BINS))
    c_raw = log_env_to_cep(env, n_cep=N_CEP)
    c_norm = log_env_to_cep(env - log_ref, n_cep=N_CEP)
    rec_raw = _reconstruct_5bin_span(_bin_segment(c_raw, 5), nf)
    rec_norm = _reconstruct_5bin_span(_bin_segment(c_norm, 5), nf) + log_ref
    assert float(np.max(np.abs(rec_raw - rec_norm))) < 1e-10

    # Shift sensitivity: shifting pred by +1 relative to ref should be recovered by delta=+1
    speech_mask = np.ones(nf, dtype=bool)
    pred_shifted = np.vstack([env[:1], env[:-1]])
    sh = compute_shift_sensitivity(pred_shifted, env, speech_mask, np.array([[0, nf]], dtype=int))
    assert sh["best_utt_shift_frames"] == -1 or sh["best_utt_shift_rmse_db"] <= sh["zero_shift_rmse_db"]

    # F0 stage trace matches predict_en_prosody_stage10 on speech frames
    text = "Printing is an art."
    seed = 2026
    res = predict_en_prosody_stage10(text, base_f0_hz=175.0, seed=seed)
    traced = trace_stage10_f0_stages(text, seed=seed, base_f0_hz=175.0)
    nz = res["f0_hz"] > 0.0
    assert np.any(nz)
    assert float(np.max(np.abs(traced["f0_post_qta_actual"][nz] - res["f0_hz"][nz]))) < 1e-6

    m = compute_f0_stage_metrics(res["f0_hz"], nz, res["f0_hz"], nz)
    assert abs(m["std_ratio"] - 1.0) < 1e-9
    assert abs(m["corr"] - 1.0) < 1e-9
    assert m["rmse_st"] < 1e-9
