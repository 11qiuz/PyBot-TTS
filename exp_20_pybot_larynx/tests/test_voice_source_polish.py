"""Unit tests and objective anti-buzz verification for `voice_source_polish`."""
from __future__ import annotations

from dataclasses import replace as dc_replace
import json
from pathlib import Path
import unittest

import numpy as np
from scipy.fft import rfftfreq

from exp_20_pybot_larynx import HOP, N_BINS, N_FFT, SR
from exp_20_pybot_larynx.acoustics.knowledge_stage7 import DEFAULT_UV_LEVEL_BOOST_DB_S7
from exp_20_pybot_larynx.clone.profile import VoiceCloneProfile, extract_clone_profile, load_base_speaker_profile
from exp_20_pybot_larynx.clone.unit_selection import plan_en_spans_and_control, plan_zh_spans_and_control
from exp_20_pybot_larynx.clone.verify_clone_forensics import measure_physical_forensics
from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice, _read_wav, _rms_norm
from exp_20_pybot_larynx.clone.verify_studio_pairs import evaluation_sets
from exp_20_pybot_larynx.clone.voice_source_polish import polish_voice_source
from exp_20_pybot_larynx.judge import compute_voiced_hnr_db, evaluate_utterance
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env, synthesize_larynx_v2
try:
    from exp_20_pybot_larynx.samples.english_buzz_20261127.measure import measures as buzz_measures
except ImportError:
    buzz_measures = None
from exp_v5_eval.metrics import check_wav_sanity
from exp_v15_bznsyp_tts.index_bznsyp_v15 import load_speaker_assets_v15

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SPARKLE_MANIFEST = REPO_ROOT / "exp_20_pybot_larynx" / "samples_stage13_multilingual" / "sparkle_demo" / "sparkle_manifest.json"
SPARKLE_PROFILE = REPO_ROOT / "pybot_webui" / "clone_profiles" / "hsr_sparkle_zh.json"


def _bap_j95(ctrl: LarynxControl) -> float:
    vm = ctrl.voiced & (ctrl.f0_hz > 40.0)
    adj = vm[:-1] & vm[1:]
    if not np.any(adj):
        return 0.0
    return float(np.percentile(np.abs(ctrl.bap[1:][adj] - ctrl.bap[:-1][adj]), 95))


def _measure_pair(
    ctrl: LarynxControl,
    phasor: np.ndarray | None,
    subharm: float,
    ref_wav: np.ndarray,
    *,
    seed: int = 11,
) -> dict[str, float]:
    wav = synthesize_larynx_v2(
        ctrl,
        glottal_mode="dynamic_coherent",
        coherent_phasor=phasor,
        subharm_strength=subharm,
        uv_level_boost_db=DEFAULT_UV_LEVEL_BOOST_DB_S7,
        seed=seed,
    )
    w_n = _rms_norm(wav, target_dbfs=-20.0)
    r_n = _rms_norm(ref_wav, target_dbfs=-20.0)
    san = check_wav_sanity(w_n, SR, expected_sr=SR)
    if not san["ok"]:
        raise AssertionError(f"Sanity check failed: {san}")
    ev = evaluate_utterance(w_n, r_n, rtf=0.0, sr=SR)
    hnr_ref = compute_voiced_hnr_db(r_n, sr=SR)
    fm = measure_physical_forensics(w_n, sr=SR)
    rm = measure_physical_forensics(r_n, sr=SR)
    bm = buzz_measures(w_n)
    bm_r = buzz_measures(r_n)
    return {
        "mel_lsd_db": float(ev["mel_lsd_db"]),
        "hnr_db": float(ev["hnr_voiced_db"]),
        "hnr_ref_db": float(hnr_ref) if hnr_ref is not None else 0.0,
        "hnr_err_db": abs(float(ev["hnr_voiced_db"]) - float(hnr_ref)) if hnr_ref is not None else 0.0,
        "clicks_gt8": float(ev["clicks_gt8"]),
        "bap_j95": _bap_j95(ctrl),
        "hir_0_1k_db": float(fm["hir_0_1k_db"]),
        "hir_ref_db": float(rm["hir_0_1k_db"]),
        "rho_high": float(bm["rho_high"]),
        "rho_high_ref": float(bm_r["rho_high"]),
        "v_high_db": float(bm["v_high"]),
        "v_air_db": float(bm["v_air"]),
    }


class TestVoiceSourcePolish(unittest.TestCase):
    def test_invariants_edge_cases_and_vocal_tract_preservation(self) -> None:
        base = load_base_speaker_profile()
        freqs = rfftfreq(N_FFT, 1.0 / SR)
        n_fr = 60
        f0 = np.full(n_fr, 180.0, dtype=np.float64)
        voi = np.ones(n_fr, dtype=bool)
        voi[:10] = False
        f0[:10] = 0.0
        env = np.repeat((-4.0 - 0.1 * (freqs / 1000.0))[None, :], n_fr, axis=0)
        bap = np.full((n_fr, 6), 0.30, dtype=np.float64)
        ctrl = LarynxControl(f0_hz=f0, voiced=voi, log_env=env, bap=bap, n_samples=n_fr * HOP)
        raw_ph = np.exp(1j * (0.4 * np.sin(freqs / 800.0) + 0.35 * (freqs > 3500.0)))

        ctrl_orig = ctrl.copy()
        ph_orig = raw_ph.copy()

        # strength=0.0 is an exact non-mutating copy
        c0, p0, d0 = polish_voice_source(ctrl, base, coherent_phasor=raw_ph, strength=0.0)
        np.testing.assert_array_equal(c0.bap, ctrl_orig.bap)
        np.testing.assert_array_equal(c0.rd, ctrl_orig.rd)
        np.testing.assert_allclose(p0, ph_orig)
        self.assertEqual(d0["ml_weights_mb"], 0.0)

        # Polishing preserves vocal-tract log_env, f0_hz, voiced, and does not mutate inputs
        c1, p1, d1 = polish_voice_source(ctrl, base, coherent_phasor=raw_ph, strength=0.85)
        np.testing.assert_array_equal(ctrl.bap, ctrl_orig.bap)
        np.testing.assert_array_equal(raw_ph, ph_orig)
        np.testing.assert_array_equal(c1.log_env, ctrl.log_env)
        np.testing.assert_array_equal(c1.f0_hz, ctrl.f0_hz)
        np.testing.assert_array_equal(c1.voiced, ctrl.voiced)
        self.assertIsNotNone(p1)
        assert p1 is not None
        np.testing.assert_allclose(np.abs(p1), np.ones(N_BINS), atol=1e-6)
        # Static high-band (>3.5 kHz) phase locking must be strongly damped
        hi_ang_before = float(np.mean(np.abs(np.angle(raw_ph[freqs > 3500.0]))))
        hi_ang_after = float(np.mean(np.abs(np.angle(p1[freqs > 3500.0]))))
        self.assertLess(hi_ang_after, 0.25 * hi_ang_before)
        self.assertEqual(d1["ml_weights_mb"], 0.0)

        # Edge cases: empty control, all-unvoiced, None phasor, NaN values
        empty = LarynxControl(
            f0_hz=np.zeros(0), voiced=np.zeros(0, dtype=bool),
            log_env=np.zeros((0, N_BINS)), bap=np.zeros((0, 6)),
        )
        ce, pe, _ = polish_voice_source(empty, base, coherent_phasor=None, strength=0.85)
        self.assertEqual(len(ce.f0_hz), 0)
        self.assertIsNone(pe)

        uv_only = LarynxControl(
            f0_hz=np.zeros(12), voiced=np.zeros(12, dtype=bool),
            log_env=np.full((12, N_BINS), -8.0), bap=np.ones((12, 6)),
        )
        cu, _, _ = polish_voice_source(uv_only, base, strength=0.85)
        np.testing.assert_array_equal(cu.bap, uv_only.bap)

        bad_ctrl = ctrl.copy()
        bad_ctrl.rd[15] = np.nan
        bad_ctrl.jitter_frac[16] = np.inf
        bad_ph = raw_ph.copy()
        bad_ph[10] = np.nan + 0j
        cb, pb, _ = polish_voice_source(bad_ctrl, base, coherent_phasor=bad_ph, strength=0.85)
        self.assertTrue(np.all(np.isfinite(cb.rd)))
        self.assertTrue(np.all(np.isfinite(cb.jitter_frac)))
        self.assertTrue(np.all(np.isfinite(pb)))

    def test_bass_male_and_soprano_anti_buzz_guardrails(self) -> None:
        base = load_base_speaker_profile()
        n_fr = 80
        voi = np.ones(n_fr, dtype=bool)
        env = np.full((n_fr, N_BINS), -4.5, dtype=np.float64)
        # Simulate halved/spiky BAP + pressed Rd + high jitter/shimmer
        rng = np.random.default_rng(7)
        bap_noisy = np.clip(0.42 + 0.14 * rng.standard_normal((n_fr, 6)), 0.05, 0.60)
        bap_noisy[:, 0] = 0.11

        # 1) Bass male (~105 Hz) with pressed Rd=0.78
        male_prof = dc_replace(
            base,
            f0_median_hz=105.0,
            hnr_median_db=8.8,
            bap6_voiced_median=[0.20, 0.80, 0.92, 0.97, 0.985, 0.985],
            creak_subharm_score=0.07,
        )
        ctrl_m = LarynxControl(
            f0_hz=np.full(n_fr, 105.0), voiced=voi, log_env=env, bap=bap_noisy.copy(),
            rd=np.full(n_fr, 0.78), jitter_frac=np.full(n_fr, 0.012), shimmer_frac=np.full(n_fr, 0.065),
            n_samples=n_fr * HOP,
        )
        pm, _, dm = polish_voice_source(ctrl_m, male_prof, strength=0.85)
        self.assertGreaterEqual(float(np.min(pm.rd)), 1.02)
        self.assertGreaterEqual(float(np.median(pm.bap[:, 3])), 0.72)
        self.assertLess(_bap_j95(pm), 0.55 * _bap_j95(ctrl_m))
        self.assertGreater(dm["recommended_subharm_strength"], 0.0)
        self.assertLessEqual(dm["recommended_subharm_strength"], 0.14)

        # 2) High soprano (280-380 Hz) with pressed Rd=0.80, noisy bap0=0.11, high jit/shim
        sop_prof = dc_replace(
            base,
            f0_median_hz=285.0,
            hnr_median_db=12.0,
            ope_h1_h2_db=6.0,
            bap6_voiced_median=[0.02, 0.50, 0.83, 0.94, 0.98, 0.985],
            creak_subharm_score=0.0,
        )
        ctrl_s = LarynxControl(
            f0_hz=np.linspace(275.0, 375.0, n_fr), voiced=voi, log_env=env, bap=bap_noisy.copy(),
            rd=np.full(n_fr, 0.80), jitter_frac=np.full(n_fr, 0.0095), shimmer_frac=np.full(n_fr, 0.055),
            n_samples=n_fr * HOP,
        )
        ps, _, ds = polish_voice_source(ctrl_s, sop_prof, strength=0.85)
        self.assertGreaterEqual(float(np.median(ps.rd)), 1.18)
        self.assertLessEqual(float(np.median(ps.bap[:, 0])), 0.040)
        self.assertGreaterEqual(float(np.median(ps.bap[:, 4])), 0.86)
        self.assertLessEqual(float(np.median(ps.jitter_frac)), 0.0035)
        self.assertLessEqual(float(np.median(ps.shimmer_frac)), 0.017)
        self.assertEqual(ds["recommended_subharm_strength"], 0.0)

    def test_objective_anti_buzz_on_rms_ssb0502_and_sparkle_c0_v10(self) -> None:
        sets = {(lang, spk): (pr, tg) for lang, spk, pr, tg in evaluation_sets(False)}
        if ("en", "rms") not in sets or ("zh", "SSB0502") not in sets or not SPARKLE_MANIFEST.exists() or buzz_measures is None:
            self.skipTest("Benchmark corpora not available")

        coh = np.asarray(load_speaker_assets_v15()["glottal_bank"].coherent_phasor, dtype=np.complex128)
        cases: list[tuple[str, LarynxControl, np.ndarray | None, float, VoiceCloneProfile, np.ndarray]] = []

        # RMS (bass male)
        en_pr, en_tg = sets[("en", "rms")]
        rms_items = [_rms_norm(_active_slice(_read_wav(r.path), r.start, r.stop), -20.0) for r in en_pr[:3]]
        rms_prof = extract_clone_profile(rms_items, name="rms", profile_id="t_rms", orig_sr_hint=16000)
        rms_ref = _rms_norm(_active_slice(_read_wav(en_tg[0].path), en_tg[0].start, en_tg[0].stop), -20.0)
        e0, f0, v0, b0 = analyze_true_harmonic_env(rms_ref, bap_scale=0.50)
        cases.append(("rms_C0", LarynxControl(f0, v0, e0, b0, n_samples=len(rms_ref)), coh, 0.0, rms_prof, rms_ref))
        cd: dict[str, object] = {}
        rms_v10, rms_ph, _ = plan_en_spans_and_control(en_tg[0].text, clone_profile=rms_prof, clone_diag_out=cd)
        cases.append(("rms_V10", rms_v10, rms_ph, float(cd.get("recommended_subharm_strength", 0.0) or 0.0), rms_prof, rms_ref))

        # SSB0502 (ZH female)
        zh_pr, zh_tg = sets[("zh", "SSB0502")]
        ssb_items = [_rms_norm(_active_slice(_read_wav(r.path), r.start, r.stop), -20.0) for r in zh_pr[:3]]
        ssb_prof = extract_clone_profile(ssb_items, name="SSB0502", profile_id="t_ssb", orig_sr_hint=SR)
        ssb_ref = _rms_norm(_active_slice(_read_wav(zh_tg[0].path), zh_tg[0].start, zh_tg[0].stop), -20.0)
        e0, f0, v0, b0 = analyze_true_harmonic_env(ssb_ref, bap_scale=0.50)
        cases.append(("SSB0502_C0", LarynxControl(f0, v0, e0, b0, n_samples=len(ssb_ref)), coh, 0.0, ssb_prof, ssb_ref))
        cd = {}
        ssb_v10, ssb_ph, _ = plan_zh_spans_and_control(zh_tg[0].text, clone_profile=ssb_prof, clone_diag_out=cd)
        cases.append(("SSB0502_V10", ssb_v10, ssb_ph, float(cd.get("recommended_subharm_strength", 0.0) or 0.0), ssb_prof, ssb_ref))

        # Sparkle s1_a (high soprano)
        sp_prof = VoiceCloneProfile.from_json(SPARKLE_PROFILE.read_text(encoding="utf-8"))
        row0 = json.loads(SPARKLE_MANIFEST.read_text(encoding="utf-8"))["utterances"][0]
        sp_wav = _read_wav(SPARKLE_MANIFEST.parent / row0["wav_path"])
        sp_ref = _rms_norm(sp_wav[int(float(row0["start_s"]) * SR) : int(float(row0["end_s"]) * SR)], -20.0)
        e0, f0, v0, b0 = analyze_true_harmonic_env(sp_ref, bap_scale=0.50)
        cases.append(("Sparkle_C0", LarynxControl(f0, v0, e0, b0, n_samples=len(sp_ref)), coh, 0.0, sp_prof, sp_ref))
        cd = {}
        sp_v10, sp_ph, _ = plan_zh_spans_and_control(row0["text"], clone_profile=sp_prof, clone_diag_out=cd)
        cases.append(("Sparkle_V10", sp_v10, sp_ph, float(cd.get("recommended_subharm_strength", 0.0) or 0.0), sp_prof, sp_ref))

        for name, ctrl, ph, subh, prof, ref in cases:
            raw_m = _measure_pair(ctrl, ph, subh, ref, seed=1)
            pol_ctrl, pol_ph, diag = polish_voice_source(ctrl, prof, coherent_phasor=ph, strength=0.85)
            pol_subh = min(subh, diag["recommended_subharm_strength"]) if diag["recommended_subharm_strength"] > 0 else 0.0
            pol_m = _measure_pair(pol_ctrl, pol_ph, pol_subh, ref, seed=1)
            print(
                f"\n  [{name}] mel={raw_m['mel_lsd_db']:.3f}->{pol_m['mel_lsd_db']:.3f} "
                f"hnr_err={raw_m['hnr_err_db']:.2f}->{pol_m['hnr_err_db']:.2f} "
                f"ck8={raw_m['clicks_gt8']:.6f}->{pol_m['clicks_gt8']:.6f} "
                f"bj95={raw_m['bap_j95']:.4f}->{pol_m['bap_j95']:.4f} "
                f"hir={raw_m['hir_0_1k_db']:.1f}->{pol_m['hir_0_1k_db']:.1f} "
                f"rho_hi={raw_m['rho_high']:.3f}->{pol_m['rho_high']:.3f}(ref={raw_m['rho_high_ref']:.3f}) "
                f"v_hi={pol_m['v_high_db']:.1f} v_air={pol_m['v_air_db']:.1f}",
                flush=True,
            )

            # Universal anti-buzz & sanity assertions:
            # 1. Click-free output
            self.assertLessEqual(pol_m["clicks_gt8"], 0.00005, f"{name}: clicks={pol_m['clicks_gt8']}")
            # 2. Frame-to-frame BAP smoothness strictly improved (or already < 0.04)
            self.assertLess(pol_m["bap_j95"], max(0.042, raw_m["bap_j95"]), f"{name}: bj95={pol_m['bap_j95']}")
            # 3. High-band metallic periodicity (rho_high) substantially reduced toward reference
            self.assertLess(pol_m["rho_high"], raw_m["rho_high"] * 0.85, f"{name}: rho_hi {raw_m['rho_high']}->{pol_m['rho_high']}")
            # 4. Vocal-tract Mel-LSD preserved within tight tolerance
            self.assertLessEqual(pol_m["mel_lsd_db"], raw_m["mel_lsd_db"] + 0.25, f"{name}: mel {raw_m['mel_lsd_db']}->{pol_m['mel_lsd_db']}")
            # 5. Speaker-specific HNR / HIR / high-band balance checks
            self.assertTrue(np.isfinite(pol_m["v_high_db"]) and np.isfinite(pol_m["v_air_db"]))
            if name in ("SSB0502_V10", "Sparkle_V10"):
                self.assertLess(pol_m["hnr_err_db"], raw_m["hnr_err_db"], f"{name}: hnr_err {raw_m['hnr_err_db']}->{pol_m['hnr_err_db']}")
            if name == "Sparkle_V10":
                self.assertGreater(pol_m["hir_0_1k_db"], raw_m["hir_0_1k_db"] + 2.0, f"{name}: hir {raw_m['hir_0_1k_db']}->{pol_m['hir_0_1k_db']}")
            if name == "rms_V10":
                self.assertLess(pol_m["rho_high"], 0.05, f"{name}: rho_hi={pol_m['rho_high']}")


if __name__ == "__main__":
    unittest.main()
