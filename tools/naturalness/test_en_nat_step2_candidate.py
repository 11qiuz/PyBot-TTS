"""Unit tests for Step 2 pure-text 0.0 MB English naturalness candidate."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from exp_20_pybot_larynx import HOP, N_BAP, N_BINS
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from pybot_webui.crossling import EnglishPhoneSpan
from tools.naturalness.en_nat_step2_candidate import (
    BLIND_LETTERS,
    N_PHASE_PROS,
    N_PHASE_SHAPE,
    N_SCALARS_PROS,
    N_SCALARS_SHAPE,
    N_SHAPE,
    LinearTable,
    Step2Model,
    build_step2_dev_html,
    make_step2_phone_transform,
    verify_zero_leakage_splits,
)
from tools.naturalness.m14_data import PAIRED


def _dummy_model() -> Step2Model:
    terms = {"ipa/æ": 0, "ipa/t": 1, "man/vowel": 2}
    rng = np.random.default_rng(7)
    dur_beta = 0.08 * rng.standard_normal((1, N_SCALARS_PROS + len(terms), 1))
    f0_beta = 0.4 * rng.standard_normal((N_PHASE_PROS, N_SCALARS_PROS + len(terms), 1))
    en_beta = 0.15 * rng.standard_normal((N_PHASE_PROS, N_SCALARS_PROS + len(terms), 1))
    shp_beta = 0.08 * rng.standard_normal((N_PHASE_SHAPE, N_SCALARS_SHAPE + len(terms), N_SHAPE))
    return Step2Model(
        dur_table=LinearTable(terms, dur_beta, N_SCALARS_PROS),
        f0_table=LinearTable(terms, f0_beta, N_SCALARS_PROS),
        energy_table=LinearTable(terms, en_beta, N_SCALARS_PROS),
        shape_table=LinearTable(terms, shp_beta, N_SCALARS_SHAPE),
    )


def test_zero_leakage_split_passes() -> None:
    sp = json.loads((PAIRED / "split.json").read_text(encoding="utf-8"))
    verify_zero_leakage_splits(sp)


def test_model_save_load_roundtrip_and_zero_neural_weights(tmp_path: Path) -> None:
    m = _dummy_model()
    p = tmp_path / "m.npz"
    m.save(p)
    m2 = Step2Model.load(p)
    assert m2.shape_table.terms == m.shape_table.terms
    assert np.allclose(m2.shape_table.beta, m.shape_table.beta, atol=1e-6)
    with np.load(p, allow_pickle=False) as d:
        # Only compact float32/int32 linear Ridge arrays — zero torch/ONNX/NN tensors
        assert set(d.files) == {
            "dur_terms", "dur_beta", "dur_n_scalars",
            "f0_terms", "f0_beta", "f0_n_scalars",
            "energy_terms", "energy_beta", "energy_n_scalars",
            "shape_terms", "shape_beta", "shape_n_scalars",
        }


def test_step2_transform_preserves_bap_voiced_and_global_ltas() -> None:
    text = "The test cat sat."
    # Use Stage 10 phone_spans matching plan_en_v2("The test cat sat.") cleanly or synthetic spans
    from exp_20_pybot_larynx.crossling.en_frontend_v2 import plan_en_v2

    phones = plan_en_v2(text)["phones"]
    spans: list[EnglishPhoneSpan] = []
    cur = 4
    voiced_flags = []
    for ph in phones:
        dur = 12 if ph.get("is_vowel") else 8
        spans.append(EnglishPhoneSpan(str(ph["ipa"]), cur, cur + dur))
        voiced_flags.append((cur, cur + dur, bool(ph.get("is_vowel"))))
        cur += dur
    n_fr = cur + 4
    f0 = np.zeros(n_fr, dtype=np.float64)
    voiced = np.zeros(n_fr, dtype=bool)
    for a, b, is_v in voiced_flags:
        if is_v:
            voiced[a:b] = True
            f0[a:b] = 120.0
    bap = np.full((n_fr, N_BAP), 0.31, dtype=np.float64)
    env = np.full((n_fr, N_BINS), -5.2, dtype=np.float64)
    ctrl = LarynxControl(f0_hz=f0, voiced=voiced, log_env=env, bap=bap, n_samples=n_fr * HOP)

    m = _dummy_model()
    diag_env: dict = {}
    out_env = make_step2_phone_transform(text, m, mode="env", diag_out=diag_env)(ctrl, spans)
    assert len(out_env.voiced) == n_fr
    assert np.array_equal(out_env.voiced, ctrl.voiced)
    assert np.array_equal(out_env.bap, ctrl.bap)
    assert diag_env["global_ltas_shift_db"] < 0.02

    diag_joint: dict = {}
    out_joint = make_step2_phone_transform(text, m, mode="joint", diag_out=diag_joint)(ctrl, spans)
    v = out_joint.voiced & (out_joint.f0_hz > 40.0)
    assert abs(float(np.median(out_joint.f0_hz[v])) - 120.0) < 3.0
    assert diag_joint["global_ltas_shift_db"] < 0.02


def test_step2_blind_html_has_no_label_leakage(tmp_path: Path) -> None:
    dummy = tmp_path / "x.wav"
    dummy.write_bytes(b"RIFF\x00\x00\x00\x00WAVEfmt ")
    items = [
        {
            "blind_id": "p01",
            "key": "bdl_a0523",
            "text": "Sample test.",
            "wav_paths": {o: str(dummy) for o in BLIND_LETTERS},
        }
    ]
    out_h = tmp_path / "listen_dev_blind.html"
    build_step2_dev_html(items, out_h)
    raw = out_h.read_text(encoding="utf-8")
    for s in ("Base", "Cand_env", "Cand_joint", "bdl_a0523"):
        assert s not in raw
    assert '"options": ["A", "B", "C"]' in raw
