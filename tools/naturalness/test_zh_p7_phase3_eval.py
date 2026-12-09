"""Unit tests for Stage P7 Phase 3 auditor, integrator, and benchmark harness."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from tools.naturalness.zh_p7_phase3_eval import (
    PHASE35_ARMS,
    PHASE36_ARMS,
    PHASE37_ARMS,
    PHASE38_ARMS,
    PHASE3_ALL_ARMS,
    audit_audio_realism,
    audit_npz_zero_pickle_and_size,
    audit_prior_zero_leakage,
    audit_source_modules_zero_ml,
    build_phase35_arms,
    build_phase36_arms,
    build_phase37_arms,
    build_phase38_arms,
    build_phase3_arms,
    summarize_phase3_rankings,
)


def test_audit_npz_zero_pickle_and_size_checks_object_and_size(tmp_path: Path) -> None:
    clean_p = tmp_path / "clean.npz"
    np.savez(clean_p, w=np.zeros((4, 4), dtype=np.float32), speakers=np.array(["aishell_01", "aishell_02"]))
    r_clean = audit_npz_zero_pickle_and_size(clean_p, max_mb=3.0)
    assert r_clean["ok"] is True
    assert r_clean["has_object_dtype"] is False

    obj_p = tmp_path / "obj.npz"
    np.savez(obj_p, bad=np.array([{"a": 1}], dtype=object))
    try:
        r_obj = audit_npz_zero_pickle_and_size(obj_p, max_mb=3.0)
        assert r_obj["ok"] is False
    except ValueError:
        # np.load(..., allow_pickle=False) raises ValueError on object arrays, which is also a clean fail.
        pass

    big_p = tmp_path / "big.npz"
    np.savez(big_p, w=np.ones((2, 2), dtype=np.float32))
    r_big = audit_npz_zero_pickle_and_size(big_p, max_mb=0.00001)
    assert r_big["ok"] is False


def test_audit_prior_zero_leakage_detects_forbidden_speaker_and_text(tmp_path: Path) -> None:
    clean_p = tmp_path / "prior_clean.npz"
    np.savez(clean_p, speakers=np.array(["SSB0011", "SSB0012"]), mean=np.zeros(4, dtype=np.float32))
    assert audit_prior_zero_leakage(clean_p)["leakage_ok"] is True

    leak_spk = tmp_path / "prior_leak_spk.npz"
    np.savez(leak_spk, speakers=np.array(["SSB0011", "SSB0073"]), mean=np.zeros(4, dtype=np.float32))
    r_spk = audit_prior_zero_leakage(leak_spk)
    assert r_spk["leakage_ok"] is False
    assert any("SSB0073" in item for item in r_spk["leaked_items"])

    from tools.naturalness.zh_nat_p6_bank import load_p6_zh_eval_texts

    dev10, _ = load_p6_zh_eval_texts()
    leak_txt = tmp_path / "prior_leak_txt.npz"
    np.savez(leak_txt, texts=np.array([dev10[0][1]]), mean=np.zeros(4, dtype=np.float32))
    r_txt = audit_prior_zero_leakage(leak_txt)
    assert r_txt["leakage_ok"] is False


def test_audit_source_modules_zero_ml(tmp_path: Path) -> None:
    good = tmp_path / "good.py"
    good.write_text("import numpy as np\nfrom scipy.signal import butter\n", encoding="utf-8")
    assert audit_source_modules_zero_ml([good])["ok"] is True

    bad = tmp_path / "bad.py"
    bad.write_text("import numpy as np\nimport torch\n", encoding="utf-8")
    r_bad = audit_source_modules_zero_ml([bad])
    assert r_bad["ok"] is False
    assert str(bad) in r_bad["violations"]


def test_summarize_phase3_rankings_orders_by_composite_score() -> None:
    scored = {}
    for sp in ("welt", "ssb0073", "sparkle", "ssb0005"):
        scored[f"{sp}/arm_a"] = {"sim_target": 0.40, "sim_src_base": 0.30, "margin_src": 0.10, "cer": 0.20, "delta_f0_st": 0.1}
        scored[f"{sp}/arm_b"] = {"sim_target": 0.55, "sim_src_base": 0.25, "margin_src": 0.30, "cer": 0.10, "delta_f0_st": 0.2}
    rk = summarize_phase3_rankings(scored, ("arm_a", "arm_b"))
    assert [r["arm"] for r in rk] == ["arm_b", "arm_a"]
    assert rk[0]["mean_sim"] == 0.55
    assert rk[0]["mean_cer"] == 0.1


def test_build_phase3_arms_composes_all_tracks_without_missing_banks(monkeypatch) -> None:
    import tools.naturalness.zh_p7_phase3_eval as p3

    monkeypatch.setattr(p3, "_bank_patches", lambda *a, **kw: [nullcontext()])
    monkeypatch.setattr(p3, "_v2_arm_patches", lambda *a, **kw: (None, [nullcontext()]))

    class _DummyPatch:
        def __init__(self, *a, **kw) -> None:
            pass

        def __enter__(self) -> None:
            return None

        def __exit__(self, *a) -> bool:
            return False

    monkeypatch.setattr(p3, "_P72ClonePatch", _DummyPatch)
    mod_a = SimpleNamespace(_P73AEigenPatch=_DummyPatch)
    mod_c = SimpleNamespace(_P73CGlottalPatch=_DummyPatch)

    tgt_meta = {}
    p72_def = {}
    p72_r = {}
    routed = {}
    eig_def = {}
    eig_r = {}
    glot = {}
    for sp, ts in p3.TARGET_SPECS.items():
        tgt_meta[sp] = {**ts, "prof": object(), "wavs": [], "src_stats": {}}
        p72_def[sp] = {}
        p72_r[sp] = {}
        routed_bank = "studio_zh_male_500" if sp == "welt" else ts["default_bank"]
        routed[sp] = {"info": {"bank_name": routed_bank, "base_policy": ts["policy"]}, "patches": [nullcontext()], "src_stats": {}}
        eig_def[sp] = {"src_stats": {}, "tgt_model": {}, "pair_model": {}}
        eig_r[sp] = {"src_stats": {}, "tgt_model": {}, "pair_model": {}}
        glot[sp] = {}

    ctx = {
        "tgt_meta": tgt_meta,
        "p72_default_models": p72_def,
        "p72_routed_models": p72_r,
        "routed_by_sp": routed,
        "eigen_default_models": eig_def,
        "eigen_routed_models": eig_r,
        "glottal_by_sp": glot,
        "mod_a": mod_a,
        "mod_c": mod_c,
    }
    arms = build_phase3_arms(ctx, include_baselines=True)
    names = {a["arm"] for a in arms}
    assert names == set(PHASE3_ALL_ARMS)
    welt_routed = [a for a in arms if a["speaker"] == "welt" and a["arm"] == "3A+3B+3C_balanced"]
    assert len(welt_routed) == 1
    assert welt_routed[0]["src_bank"] == "studio_zh_male_500"


def test_real_track_patches_compose_and_restore_cleanly() -> None:
    from contextlib import ExitStack
    from exp_20_pybot_larynx.clone import xling_profile as _xp
    from exp_20_pybot_larynx.multilingual import renderer as _mr
    from tools.naturalness.zh_p7_eigenvtract_prior import _P73AEigenPatch
    from tools.naturalness.zh_p7_glottal_rules import _P73CGlottalPatch
    from tools.naturalness.zh_p7_multiprototype_router import _RateClarityPatch
    from tools.naturalness.zh_p7_phase3_eval import _make_eigen_patch, _make_glottal_patch

    orig_xling = _xp.apply_xling_clone_to_control
    orig_build = _mr.build_multilingual_native_utterance
    orig_v2 = _mr.synthesize_larynx_v2

    mod_a = SimpleNamespace(_P73AEigenPatch=_P73AEigenPatch)
    mod_c = SimpleNamespace(_P73CGlottalPatch=_P73CGlottalPatch)

    p_rate = _RateClarityPatch(rate_comp=1.1359, post_presence_np=0.0, uv_crisp_np=0.08)
    p_eig = _make_eigen_patch(mod_a, src_stats={}, tgt_model={}, pair_model={}, strength=0.90, preset="bandsplit_crisp")
    p_glot = _make_glottal_patch(mod_c, tgt_glottal={"rd_med": 0.9}, strength=0.85)

    assert p_eig.strength_override == 0.90
    assert p_eig.preset == "bandsplit_crisp"
    assert abs(p_glot.strength_scale - (0.85 / 0.90)) < 1e-6

    with ExitStack() as stack:
        stack.enter_context(p_rate)
        stack.enter_context(p_eig)
        stack.enter_context(p_glot)
        assert _xp.apply_xling_clone_to_control is not orig_xling
        assert _mr.build_multilingual_native_utterance is not orig_build
        assert _mr.synthesize_larynx_v2 is not orig_v2

    assert _xp.apply_xling_clone_to_control is orig_xling
    assert _mr.build_multilingual_native_utterance is orig_build
    assert _mr.synthesize_larynx_v2 is orig_v2


def test_build_phase35_arms_has_all_presets(monkeypatch) -> None:
    import tools.naturalness.zh_p7_phase3_eval as p3

    monkeypatch.setattr(p3, "_bank_patches", lambda *a, **kw: [nullcontext()])

    class _DummyPatch:
        def __init__(self, *a, **kw) -> None:
            self.args = a
            self.kw = kw

        def __enter__(self) -> None:
            return None

        def __exit__(self, *a) -> bool:
            return False

    mod_a = SimpleNamespace(_P73AEigenPatch=_DummyPatch)
    mod_c = SimpleNamespace(_P73CGlottalPatch=_DummyPatch)
    tgt_meta, routed, eig_r, glot = {}, {}, {}, {}
    for sp, ts in p3.TARGET_SPECS.items():
        tgt_meta[sp] = {**ts, "prof": object(), "wavs": [], "src_stats": {}}
        routed_bank = "studio_zh_male_500" if sp == "welt" else ts["default_bank"]
        routed[sp] = {"info": {"bank_name": routed_bank, "base_policy": ts["policy"]}, "patches": [nullcontext()], "src_stats": {}}
        eig_r[sp] = {"src_stats": {}, "tgt_model": {}, "pair_model": {}}
        glot[sp] = {}
    ctx = {
        "tgt_meta": tgt_meta,
        "routed_by_sp": routed,
        "routed_legacy_by_sp": routed,
        "eigen_routed_models": eig_r,
        "glottal_by_sp": glot,
        "mod_a": mod_a,
        "mod_c": mod_c,
    }
    arms = build_phase35_arms(ctx)
    assert {a["arm"] for a in arms} == set(PHASE35_ARMS)
    assert len(arms) == len(PHASE35_ARMS) * 4


def test_audit_audio_realism_detects_cliff_and_passes_smooth_ref() -> None:
    from exp_20_pybot_larynx import SR

    t = np.arange(int(SR * 1.2), dtype=np.float64) / float(SR)
    # Rich harmonic signal with gentle cosine fade (zero sudden drop)
    ref = np.zeros_like(t)
    for k in range(1, 28):
        ref += (1.0 / (k ** 1.3)) * np.sin(2.0 * np.pi * (110.0 * k) * t)
    env = np.minimum(1.0, t / 0.04) * np.minimum(1.0, (1.2 - t) / 0.04)
    ref_smooth = ref * env

    res_ok = audit_audio_realism(ref_smooth, ref_smooth)
    assert res_ok["drop18"] == 0 and res_ok["drop24"] == 0
    assert abs(res_ok["hi_lo_err_db"]) < 0.05
    assert res_ok["realism_ok"] is True
    for k in ("crest_db", "para_aw_rng_db", "j6_aw", "syl_aw_sd_db", "loudness_ok"):
        assert k in res_ok
    assert res_ok["crest_db"] <= 16.5 and res_ok["loudness_ok"] is True

    # Introduce an abrupt 5ms cliff in the middle
    cliff = ref_smooth.copy()
    mid = len(cliff) // 2
    cliff[mid : mid + 480] = 0.0
    res_cliff = audit_audio_realism(cliff, ref_smooth)
    assert res_cliff["drop18"] >= 1 and res_cliff["drop24"] >= 1
    assert res_cliff["realism_ok"] is False


def test_build_phase36_arms_has_expected_three_arms() -> None:
    class _DummyPatch:
        def __init__(self, *a, **kw) -> None:
            self.args = a
            self.kw = kw

        def __enter__(self) -> None:
            return None

        def __exit__(self, *a) -> bool:
            return False

    mod_a = SimpleNamespace(_P73AEigenPatch=_DummyPatch)
    mod_c = SimpleNamespace(_P73CGlottalPatch=_DummyPatch)
    import tools.naturalness.zh_p7_phase3_eval as p3

    tgt_meta, routed, eig_r, glot = {}, {}, {}, {}
    for sp, ts in p3.TARGET_SPECS.items():
        tgt_meta[sp] = {**ts, "prof": object(), "wavs": [], "src_stats": {}}
        routed_bank = "studio_zh_male_500" if sp == "welt" else ts["default_bank"]
        routed[sp] = {"info": {"bank_name": routed_bank, "base_policy": ts["policy"]}, "patches": [nullcontext()], "src_stats": {}}
        eig_r[sp] = {"src_stats": {}, "tgt_model": {}, "pair_model": {}}
        glot[sp] = {"subharm_strength": 0.08, "creak_prob": 0.4}
    ctx = {
        "tgt_meta": tgt_meta,
        "routed_by_sp": routed,
        "eigen_routed_models": eig_r,
        "glottal_by_sp": glot,
        "mod_a": mod_a,
        "mod_c": mod_c,
    }
    arms = build_phase36_arms(ctx)
    assert {a["arm"] for a in arms} == set(PHASE36_ARMS)
    assert len(arms) == len(PHASE36_ARMS) * 4
    nosub = [a for a in arms if a["arm"] == "p736_smooth_no_subharm" and a["speaker"] == "welt"][0]
    tgt_g = nosub["patches"][-1].kw.get("tgt_glottal", nosub["patches"][-1].args[0] if nosub["patches"][-1].args else {})
    assert tgt_g["subharm_strength"] == 0.0


def test_build_phase37_arms_preserves_p736_baseline_and_enables_manifold_loudness() -> None:
    from tools.naturalness.zh_p7_eigenvtract_prior import _P73AEigenPatch
    from tools.naturalness.zh_p7_glottal_rules import _P73CGlottalPatch
    import tools.naturalness.zh_p7_phase3_eval as p3

    mod_a = SimpleNamespace(_P73AEigenPatch=_P73AEigenPatch)
    mod_c = SimpleNamespace(_P73CGlottalPatch=_P73CGlottalPatch)

    tgt_meta, routed, eig_r, glot = {}, {}, {}, {}
    for sp, ts in p3.TARGET_SPECS.items():
        tgt_meta[sp] = {**ts, "prof": object(), "wavs": [], "src_stats": {}}
        routed_bank = "studio_zh_male_500" if sp == "welt" else ts["default_bank"]
        routed[sp] = {"info": {"bank_name": routed_bank, "base_policy": ts["policy"]}, "patches": [nullcontext()], "src_stats": {}}
        eig_r[sp] = {"src_stats": {}, "tgt_model": {}, "pair_model": {}}
        glot[sp] = {"subharm_strength": 0.08, "creak_prob": 0.4}
    ctx = {
        "tgt_meta": tgt_meta,
        "routed_by_sp": routed,
        "eigen_routed_models": eig_r,
        "glottal_by_sp": glot,
        "mod_a": mod_a,
        "mod_c": mod_c,
    }
    arms = build_phase37_arms(ctx)
    assert {a["arm"] for a in arms} == set(PHASE37_ARMS)
    assert len(arms) == len(PHASE37_ARMS) * 4

    w_old = [a for a in arms if a["arm"] == "p736_smooth_no_subharm" and a["speaker"] == "welt"][0]
    w_cln = [a for a in arms if a["arm"] == "p737_clean_loud" and a["speaker"] == "welt"][0]
    w_tim = [a for a in arms if a["arm"] == "p737_timbre_hi" and a["speaker"] == "welt"][0]

    assert w_old["patches"][-2].preset == "natural_smooth"
    assert w_old["patches"][-1].stabilize_loudness is False and w_old["patches"][-1].limit_crest is False
    assert w_cln["patches"][-2].preset == "natural_smooth_aw" and w_cln["patches"][-2].strength_override == 0.90
    assert w_cln["patches"][-1].stabilize_loudness is True and w_cln["patches"][-1].limit_crest is True
    assert w_tim["patches"][-2].preset == "manifold_hi" and w_tim["patches"][-2].strength_override == 0.92
    assert w_tim["patches"][-1].stabilize_loudness is True and w_tim["patches"][-1].limit_crest is True


def test_build_phase38_arms_wires_traj_presets_and_clone_rate() -> None:
    from tools.naturalness.zh_p7_eigenvtract_prior import _P73AEigenPatch
    from tools.naturalness.zh_p7_glottal_rules import _P73CGlottalPatch
    import tools.naturalness.zh_p7_phase3_eval as p3

    mod_a = SimpleNamespace(_P73AEigenPatch=_P73AEigenPatch)
    mod_c = SimpleNamespace(_P73CGlottalPatch=_P73CGlottalPatch)

    tgt_meta, routed, eig_r, glot = {}, {}, {}, {}
    for sp, ts in p3.TARGET_SPECS.items():
        tgt_meta[sp] = {**ts, "prof": object(), "wavs": [], "src_stats": {}}
        routed_bank = "studio_zh_male_500" if sp == "welt" else ts["default_bank"]
        routed[sp] = {"info": {"bank_name": routed_bank, "base_policy": ts["policy"]}, "patches": [nullcontext()], "src_stats": {}}
        eig_r[sp] = {"src_stats": {}, "tgt_model": {}, "pair_model": {}}
        glot[sp] = {"subharm_strength": 0.08, "creak_prob": 0.4}
    ctx = {
        "tgt_meta": tgt_meta,
        "routed_by_sp": routed,
        "eigen_routed_models": eig_r,
        "glottal_by_sp": glot,
        "mod_a": mod_a,
        "mod_c": mod_c,
    }
    arms = build_phase38_arms(ctx)
    assert {a["arm"] for a in arms} == set(PHASE38_ARMS)
    assert len(arms) == len(PHASE38_ARMS) * 4

    w_base = [a for a in arms if a["arm"] == "p737_clean_loud" and a["speaker"] == "welt"][0]
    w_cln = [a for a in arms if a["arm"] == "p738_clean_traj" and a["speaker"] == "welt"][0]
    w_tim = [a for a in arms if a["arm"] == "p738_timbre_traj" and a["speaker"] == "welt"][0]

    assert w_base["clone_rate"] is False and w_base["patches"][-2].preset == "natural_smooth_aw"
    assert w_cln["clone_rate"] is False and w_cln["patches"][-2].preset == "clean_traj"
    assert w_cln["patches"][-2].strength_override == 0.90
    assert w_cln["patches"][-1].stabilize_loudness is True and w_cln["patches"][-1].limit_crest is True
    assert w_tim["clone_rate"] is False and w_tim["patches"][-2].preset == "manifold_traj"
    assert w_tim["patches"][-2].strength_override == 0.92
    assert w_tim["patches"][-1].stabilize_loudness is True and w_tim["patches"][-1].limit_crest is True



