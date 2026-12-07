"""Unit tests for Step 2 Pilot (G2/G3 Audit + Zero-Leakage 200-Utt Viterbi Pilot)."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest

from exp_20_pybot_larynx import HOP, N_BAP, N_BINS, SR
from exp_20_pybot_larynx.clone.unit_selection import (
    UnitRecord,
    UnitSelectionVoiceBank,
    _CMED_DIM,
    _FREQS,
    _SEAM_CEP_DIM,
)
from exp_20_pybot_larynx.crossling.en_articulation import VOICELESS_OBSTRUENTS, resolve_en_allophone
from exp_20_pybot_larynx.crossling.knowledge_en_stage10 import normalize_stress
from exp_20_pybot_larynx.larynx.synth import LarynxControl, log_env_to_cep
from exp_v9_timbre_v3.eq_decoupler import normalize_env_shared_band
from tools.naturalness.en_nat_step1 import DEV_KEYS, RULER_MANIFEST
from tools.naturalness.en_nat_step2_pilot import (
    OUT,
    apply_pilot_arm,
    verify_pilot_zero_leakage,
)
from tools.naturalness.m14_data import PAIRED
from tools.naturalness.m14_localize import phone_components
from tools.naturalness.m14_probe import DB_PER_NEPER


def _make_synthetic_bank_and_plans():
    rng = np.random.default_rng(123)
    phone_plans = [
        {"ipa": "t", "phone": "t", "stress": None, "start_fr": 0, "end_fr": 8, "prev_cls": 0, "next_cls": 8, "is_pause": False},
        {"ipa": "æ", "phone": "æ", "stress": 1, "start_fr": 8, "end_fr": 24, "prev_cls": 2, "next_cls": 2, "is_pause": False},
        {"ipa": "p", "phone": "p", "stress": None, "start_fr": 24, "end_fr": 32, "prev_cls": 8, "next_cls": 0, "is_pause": False},
    ]
    n_fr = 32
    f0 = np.zeros(n_fr, dtype=np.float64)
    voiced = np.zeros(n_fr, dtype=bool)
    voiced[8:24] = True
    f0[8:24] = 195.0
    base_env = np.full((n_fr, N_BINS), -5.0, dtype=np.float64)
    base_bap = np.full((n_fr, N_BAP), 0.25, dtype=np.float64)
    ctrl = LarynxControl(f0_hz=f0, voiced=voiced, log_env=base_env, bap=base_bap, n_samples=n_fr * HOP)

    records: list[UnitRecord] = []
    envs: list[np.ndarray] = []
    baps: list[np.ndarray] = []
    offset = 0
    freq_axis = np.linspace(0.0, 1.0, N_BINS)
    for rec_var in range(3):
        for s_idx, p in enumerate(phone_plans):
            ipa = str(p["ipa"])
            allo = str(p["phone"])
            stress = int(normalize_stress(p["stress"], allo))
            lkeys = tuple(dict.fromkeys((f"en:{allo}|s{stress}", f"en:{allo}", f"en:{ipa}")))
            r_len = 8 if ipa in ("t", "p") else 16
            t = np.linspace(-1.0, 1.0, r_len)[:, None]
            tilt = (1.1 + 0.3 * rec_var) * t * (freq_axis[None, :] - 0.35)
            bump = 0.7 * np.sin(2.0 * np.pi * (freq_axis[None, :] * (2.0 + 0.4 * s_idx) + 0.35 * t))
            seg_e = -5.0 + tilt + bump + 0.08 * rng.standard_normal((r_len, N_BINS))
            sn = normalize_env_shared_band(seg_e, _FREQS)
            cep = log_env_to_cep(sn, n_cep=1 + _SEAM_CEP_DIM)
            records.append(
                UnitRecord(
                    unit_key=lkeys[0],
                    utt_idx=rec_var,
                    span_idx=s_idx,
                    stress_or_tone=stress,
                    prev_cls=int(p["prev_cls"]),
                    next_cls=int(p["next_cls"]),
                    is_unvoiced=(ipa in VOICELESS_OBSTRUENTS),
                    env_offset=offset,
                    env_len=r_len,
                    dur_ms=float(r_len * (HOP * 1000.0 / SR)),
                    f0_med_hz=195.0 if ipa == "æ" else 0.0,
                    voiced_frac=1.0 if ipa == "æ" else 0.0,
                    purity_err=0.0,
                    c_med=np.median(cep[:, 1 : 1 + _CMED_DIM], axis=0).astype(np.float32),
                    entry_cep=cep[0, 1 : 1 + _SEAM_CEP_DIM].astype(np.float32),
                    exit_cep=cep[-1, 1 : 1 + _SEAM_CEP_DIM].astype(np.float32),
                    lookup_keys=lkeys,
                )
            )
            envs.append(seg_e.astype(np.float32))
            baps.append(np.full((r_len, N_BAP), 0.30, dtype=np.float32))
            offset += r_len
    bank = UnitSelectionVoiceBank("syn_lj", "en", records, np.vstack(envs), np.vstack(baps), ["u0", "u1", "u2"])
    return ctrl, phone_plans, bank


def test_zero_leakage_catches_overlap_and_passes_disjoint() -> None:
    split_data = json.loads((PAIRED / "split.json").read_text(encoding="utf-8"))
    ruler_mf = json.loads(RULER_MANIFEST.read_text(encoding="utf-8"))
    heldout = [{"id": "LJ050-0001", "text": "Disjoint heldout sentence."}]
    disjoint = [{"id": "LJ001-0001", "text": "Completely unseen clean training prompt."}]
    res = verify_pilot_zero_leakage(
        disjoint,
        train_ids={"LJ001-0001"},
        heldout_utts=heldout,
        split_data=split_data,
        ruler_mf=ruler_mf,
    )
    assert res["overlap_bdl_dev_texts"] == 0

    dev_text = next(t["text"] for t in ruler_mf["trials"] if t["key"] == DEV_KEYS[0])
    with pytest.raises(AssertionError):
        verify_pilot_zero_leakage(
            [{"id": "LJ001-0002", "text": dev_text}],
            train_ids={"LJ001-0002"},
            heldout_utts=heldout,
            split_data=split_data,
            ruler_mf=ruler_mf,
        )


def test_pilot_arms_distinct_finite_bap_preserved_and_placebo_motion_matched() -> None:
    ctrl, phone_plans, bank = _make_synthetic_bank_and_plans()
    spans_arr = np.asarray([(int(p["start_fr"]), int(p["end_fr"])) for p in phone_plans], dtype=int)
    active = np.ones(len(ctrl.voiced), dtype=bool)

    outs = {}
    diags = {}
    for arm in ("Base", "Matched_mean", "Viterbi_traj", "Local_rev_placebo"):
        c_arm, d_arm = apply_pilot_arm(ctrl, phone_plans, bank, arm)
        assert np.all(np.isfinite(c_arm.log_env))
        assert len(c_arm.voiced) == len(ctrl.voiced)
        assert np.array_equal(c_arm.bap, ctrl.bap)
        assert np.array_equal(c_arm.voiced, ctrl.voiced)
        assert d_arm["bap_max_diff"] == 0.0
        outs[arm] = c_arm
        diags[arm] = d_arm

    # Mean vs Viterbi vs Reversed placebo must be audibly/numerically distinct
    assert np.max(np.abs(outs["Viterbi_traj"].log_env - outs["Base"].log_env)) > 0.2
    assert np.max(np.abs(outs["Viterbi_traj"].log_env - outs["Matched_mean"].log_env)) > 0.05
    assert np.max(np.abs(outs["Viterbi_traj"].log_env - outs["Local_rev_placebo"].log_env)) > 0.2

    # Local_rev_placebo keeps nearly the exact same within-phone motion amplitude as Viterbi_traj (vowel interior)
    v_sp = np.asarray([[8, 24]], dtype=int)
    v_mask = np.zeros(len(ctrl.voiced), dtype=bool)
    v_mask[8:24] = True
    _, mot_vit = phone_components(outs["Viterbi_traj"].log_env, v_sp, v_mask, ctrl.voiced)
    _, mot_rev = phone_components(outs["Local_rev_placebo"].log_env, v_sp, v_mask, ctrl.voiced)
    rms_vit = float(np.sqrt(np.mean((mot_vit[v_mask] * DB_PER_NEPER) ** 2)))
    rms_rev = float(np.sqrt(np.mean((mot_rev[v_mask] * DB_PER_NEPER) ** 2)))
    assert abs(rms_vit - rms_rev) / max(1e-6, rms_vit) < 0.08


def test_step1_audit_and_bank_zero_ml_artifacts_when_generated() -> None:
    step1_audit = OUT / "step1_g2_g3_audit.json"
    if step1_audit.is_file():
        doc = json.loads(step1_audit.read_text(encoding="utf-8"))
        assert doc["n_sentences"] == 10
        assert doc["n_paired_stop_vowel"] == 32
        assert doc["means"]["eqms_window_ms"] <= doc["means"]["g2_total_window_ms"]
        assert doc["means"]["eqms_window_ms"] <= doc["means"]["g3_total_window_ms"]

    pilot_audit = OUT / "pilot_audit.json"
    if pilot_audit.is_file():
        pdoc = json.loads(pilot_audit.read_text(encoding="utf-8"))
        assert pdoc["runtime_neural_weights_mb"] == 0.0
        assert pdoc["all_wav_sanity_ok"] is True
        assert pdoc["max_duration_drift_s"] <= 0.005
