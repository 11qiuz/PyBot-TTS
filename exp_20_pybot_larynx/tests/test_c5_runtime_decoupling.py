"""Regression tests for C5 runtime decoupling from probe_*/verify_* research scripts."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np

from exp_20_pybot_larynx import HOP, N_BAP, N_BINS, REPO_ROOT, SR
from exp_20_pybot_larynx.clone import calibration_utils as cu
from exp_20_pybot_larynx.larynx.synth import LarynxControl


def _imported_module_names(py_path: Path) -> list[str]:
    tree = ast.parse(py_path.read_text(encoding="utf-8"))
    mods: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            mods.append(base)
            mods.extend(f"{base}.{alias.name}" if base else alias.name for alias in node.names)
    return mods


def test_runtime_has_zero_probe_or_verify_imports() -> None:
    """Active production runtime modules must never import any probe_* or verify_* script."""
    targets: list[Path] = [
        REPO_ROOT / "webui.py",
        REPO_ROOT / "english_voice.py",
    ]
    targets.extend(
        p for p in sorted((REPO_ROOT / "pybot_webui").glob("*.py")) if not p.name.startswith("test_")
    )
    for rel in (
        "renderer.py",
        "base_selector.py",
        "knowledge_ipa_native.py",
        "native_rules.py",
        "schema.py",
        "ja_frontend.py",
        "ko_frontend.py",
        "vowel_hiatus.py",
    ):
        targets.append(REPO_ROOT / "exp_20_pybot_larynx/multilingual" / rel)
    for rel in (
        "calibration_utils.py",
        "arctic_spectral_calibration.py",
        "zh_output_calibration.py",
        "bilingual_id_common.py",
        "prosody_style.py",
        "unit_selection.py",
        "adapter.py",
        "profile.py",
        "xling_profile.py",
        "speaking_habit.py",
        "local_expert_field.py",
        "scaled_timbre_field.py",
        "hq_refine.py",
    ):
        targets.append(REPO_ROOT / "exp_20_pybot_larynx/clone" / rel)

    offenders: list[tuple[str, str]] = []
    for p in targets:
        assert p.is_file(), f"Missing runtime target {p}"
        for mod in _imported_module_names(p):
            for seg in mod.split("."):
                if seg.startswith("probe_") or seg.startswith("verify_"):
                    offenders.append((p.relative_to(REPO_ROOT).as_posix(), mod))

    assert not offenders, f"Found forbidden runtime probe_/verify_ imports: {offenders}"


def test_calibration_utils_bit_equivalent_to_frozen_originals() -> None:
    """Verify extracted runtime helpers match the frozen research implementations bit-for-bit."""
    from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import output_shape as orig_output_shape
    from exp_20_pybot_larynx.clone.probe_english_envelope import (
        alignment_features as orig_alignment_features,
        frame_map as orig_frame_map,
    )
    from exp_20_pybot_larynx.clone.probe_studio_en_base_floor import (
        measured_controls as orig_measured_controls,
    )
    from exp_20_pybot_larynx.clone.verify_clone_melcd import (
        _active_slice as orig_active_slice,
        _rms_norm as orig_rms_norm,
    )

    rng = np.random.default_rng(2026)
    n_fr = 60
    t = np.arange(n_fr * HOP, dtype=np.float64) / float(SR)
    wav = 0.15 * np.sin(2.0 * np.pi * 180.0 * t) + 0.05 * np.sin(2.0 * np.pi * 540.0 * t)
    wav = wav + 0.01 * rng.normal(size=len(wav))
    wav[:400] = 0.0
    wav[-400:] = 0.0

    # rms_norm & active_slice
    assert np.allclose(cu.rms_norm(wav, target_dbfs=-20.0), orig_rms_norm(wav, target_dbfs=-20.0), atol=1e-12)
    assert np.allclose(cu.active_slice(wav, None, None), orig_active_slice(wav, None, None), atol=1e-12)

    # measured_controls
    c_new = cu.measured_controls(wav)
    c_old = orig_measured_controls(wav)
    assert np.array_equal(c_new.voiced, c_old.voiced)
    assert np.allclose(c_new.f0_hz, c_old.f0_hz, atol=1e-12)
    assert np.allclose(c_new.log_env, c_old.log_env, atol=1e-12)
    assert np.allclose(c_new.bap, c_old.bap, atol=1e-12)

    # alignment_features
    af_new, act_new = cu.alignment_features(wav, c_new)
    af_old, act_old = orig_alignment_features(wav, c_old)
    assert np.array_equal(act_new, act_old)
    assert np.allclose(af_new, af_old, atol=1e-12)

    # frame_map
    dst = LarynxControl(
        np.full(n_fr, 180.0),
        np.arange(n_fr) >= 5,
        np.zeros((n_fr, N_BINS)),
        np.zeros((n_fr, N_BAP)),
        n_samples=n_fr * HOP,
    )
    src = LarynxControl(
        np.full(n_fr, 190.0),
        np.arange(n_fr) >= 4,
        rng.normal(size=(n_fr, N_BINS)),
        np.zeros((n_fr, N_BAP)),
        n_samples=n_fr * HOP,
    )
    dst_ix = np.arange(n_fr, dtype=int)
    src_ix = np.clip(np.arange(n_fr, dtype=int) - 1, 0, n_fr - 1)
    fm_new = cu.frame_map(dst, src, dst_ix, src_ix)
    fm_old = orig_frame_map(dst, src, dst_ix, src_ix)
    assert np.array_equal(fm_new.valid, fm_old.valid)
    assert np.allclose(fm_new.sample(src.log_env), fm_old.sample(src.log_env), atol=1e-12)

    # output_shape
    os_new = cu.output_shape(wav, n_fr)
    os_old = orig_output_shape(wav, n_fr)
    assert np.allclose(os_new, os_old, atol=1e-12)
