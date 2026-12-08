"""Stage P7 Phase 1.5 & 2: Exact Same-Domain (`H_voc`) Fix + 12-Class Articulatory-Conditioned Viterbi."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import html as html_lib
import json
import math
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import soundfile as sf

from exp_20_pybot_larynx import EXP_DIR, N_BINS, N_FFT, REPO_ROOT, SR
from exp_20_pybot_larynx.clone.adapter import (
    _build_3formant_knots,
    _viterbi_select_pool,
    _warp_log_env_3formant,
    _warp_log_env_pivot,
    estimate_clone_vtln,
)
from exp_20_pybot_larynx.clone.lsf_ops import (
    compute_lsf_formant_gap_med_2band,
    enforce_lsf_spacing,
    env_to_lpc,
    lpc_to_log_env,
    lpc_to_lsf_fast,
    lsf_to_lpc_batch,
    sharpen_lsf_formant_gaps_2band,
)
from exp_20_pybot_larynx.clone.profile import (
    N_VOICED_ANCHORS,
    VoiceCloneProfile,
    compute_canonical_voiced_coords,
    extract_clone_profile,
    extract_clone_profile_from_wavs,
    log_env_to_mel_dct,
    normalize_env_shared_band,
    voiced_anchor_weights,
)
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env, log_env_to_cep
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env, synthesize_larynx_v2
from exp_20_pybot_larynx.multilingual.knowledge_ipa_native import MultilingualIPAKnowledge
from exp_20_pybot_larynx.multilingual.renderer import build_multilingual_native_utterance
from exp_v5_eval.metrics import check_wav_sanity
from pybot_webui.engine import LarynxStudioEngine

from .en_nat_p4_welt_demo import STORY_PAIRS, _build_welt_ref_preview, _concat_with_pauses, _synth_paras
from .en_nat_step2_clone_ab import _l2_norm, _to_16k
from .en_nat_step3_diag import _synth_s13
from .invisible_gf_zh_demo import _build_sparkle_ref_preview
from .m14_probe import equalized_wavs
from .m15_lj_data import read_json, write_json
from .zh_nat_p6_bank import (
    OUT_ROOT as P6_OUT_ROOT,
    _audio_data_uri,
    _bank_patches,
    _human_ref_acoustic_stats,
    _read_24k_pcm,
    _run_stage_b_controls,
    _score_zh_arms,
    load_p6_zh_eval_texts,
)
from .zh_nat_p6_male_v2 import BANK_NAME as MALE_V2_BANK, V2_F5_DIR, _v2_arm_patches
from .zh_nat_p6_studio_male import audit_s_sh_separation
from .zh_p7_highorder_clone import (
    OUT_ROOT,
    SRC_FEMALE_REF,
    SRC_MALE_REF,
    _materialize_p7_refs,
    apply_monge_ot,
    fit_monge_ot,
)

P72_MODES: tuple[str, ...] = (
    "p72_a1_samedom_cep64_ot",
    "p72_a2_lpc48_viterbi_med",
    "p72_a3_lpc48_viterbi_hi",
    "p72_a4_class12_cep64_viterbi",
    "p72_a5_class12_strong_viterbi",
)

_FREQS = np.fft.rfftfreq(N_FFT, 1.0 / SR)
_HI_TAPER = np.where(_FREQS > 9000.0, np.clip(1.0 - (_FREQS - 9000.0) / 2500.0, 0.0, 1.0), 1.0)
_FALLBACK_CALIB_TEXTS: tuple[str, ...] = (
    "今天上午的会议主要讨论了明年的技术规划与产品研发进度。",
    "春风吹过湖面，岸边的柳树抽出嫩绿的新芽，空气格外清新。",
    "请把这份文件整理完毕后，在下午三点之前发送给项目负责人。",
    "经过反复测试与调整，新版声学引擎在清晰度上取得了明显提升。",
    "图书馆里非常安静，只有翻动书页和键盘敲击的轻微声音。",
    "晚饭后我们沿着河边散步，讨论周末去郊外爬山的具体安排。",
    "科学研究需要严谨的数据支撑，任何结论都应当经过反复验证。",
    "夜深了，城市的霓虹灯渐渐熄灭，只剩下路灯安静地照亮街道。",
    "他习惯每天早晨先泡一杯热茶，然后浏览当天的国内外新闻。",
    "在面对复杂工程问题时，把大目标拆解成可测量的阶段更为有效。",
    "雨过天晴，远处的山峰被薄雾笼罩，呈现出深浅不一的蓝色。",
    "大家分工合作，仅用两天时间就完成了整个展台的搭建工作。",
    "从长期来看，保持代码结构清晰比追求一时的小聪明重要得多。",
    "高速列车平稳地穿过隧道，车厢里的乘客大多在休息或看书。",
    "如果遇到参数异常，系统应当第一时间报错而不是悄悄掩盖问题。",
    "周末的农贸市场热闹非凡，新鲜蔬果和地方小吃摆满了长长的摊位。",
)


def _load_calib_texts(n: int = 20) -> list[str]:
    prompts_p = REPO_ROOT.parent / ".cache" / "colab_inputs" / "pybot-p6-zh-inputs" / "prompts_p6_zh.json"
    if prompts_p.is_file():
        doc = json.loads(prompts_p.read_text(encoding="utf-8"))
        items = doc.get("subsets", {}).get("f5_zh_male_500", {}).get("items") or []
        texts = [str(x["text"]) for x in items[:n] if x.get("text")]
        if len(texts) >= 12:
            return texts
    return list(_FALLBACK_CALIB_TEXTS[:n])


def build_same_domain_source_stats(
    bank_name: str,
    *,
    out_root: Path = OUT_ROOT,
    max_frames: int = 3500,
    force: bool = False,
) -> dict[str, Any]:
    """Synthesize from `bank_name` and extract exact `(ctrl_domain <-> re_an_domain)` bias `h_voc`."""
    out_root.mkdir(parents=True, exist_ok=True)
    cache_p = out_root / f"src_samedom_{bank_name}.npz"
    bdir = P6_OUT_ROOT / bank_name
    src_prof = VoiceCloneProfile.from_json((bdir / f"{bank_name}_zh_profile.json").read_text(encoding="utf-8"))

    if cache_p.is_file() and not force:
        d = np.load(cache_p, allow_pickle=False)
        return {
            "bank_name": bank_name,
            "env": np.asarray(d["re_an_env"], dtype=np.float64),
            "h_voc": np.asarray(d["h_voc"], dtype=np.float64),
            "prof": src_prof,
            "f0_med_hz": float(src_prof.f0_median_hz),
            "f1_med_hz": float(src_prof.f1_median_hz),
            "f2_med_hz": float(src_prof.f2_median_hz),
            "f3_med_hz": float(src_prof.f3_median_hz),
        }

    kb = MultilingualIPAKnowledge.load(bdir / f"knowledge_{bank_name}.npz")
    dry_prof = VoiceCloneProfile.from_json((bdir / f"{bank_name}_dry_profile.json").read_text(encoding="utf-8"))
    coh = dry_prof.reconstruct_coherent_phasor()
    texts = _load_calib_texts(20)

    ctrl_list, re_list = [], []
    for idx, txt in enumerate(texts):
        seed = 9700 + idx
        ctrl, _ = build_multilingual_native_utterance(txt, knowledge=kb, seam_params=None, seed=seed)
        vm_c = np.asarray(ctrl.voiced, dtype=bool) & (np.asarray(ctrl.f0_hz, dtype=np.float64) > 40.0)
        if np.any(vm_c):
            ctrl_list.append(normalize_env_shared_band(ctrl.log_env[vm_c], _FREQS))
        wav = synthesize_larynx_v2(ctrl, glottal_mode="dynamic_coherent", coherent_phasor=coh, uv_level_boost_db=0.35, seed=seed)
        le_r, f0_r, v_r, _ = analyze_true_harmonic_env(wav, sr=SR)
        vm_r = np.asarray(v_r, dtype=bool) & (np.asarray(f0_r, dtype=np.float64) > 40.0)
        if np.any(vm_r):
            re_list.append(normalize_env_shared_band(le_r[vm_r], _FREQS))

    ctrl_all = np.vstack(ctrl_list)
    re_all = np.vstack(re_list)
    h_voc_raw = np.mean(ctrl_all, axis=0) - np.mean(re_all, axis=0)
    h_voc = cep_to_log_env(log_env_to_cep(h_voc_raw[None, :], n_cep=48), n_bins=N_BINS)[0]
    if len(re_all) > int(max_frames):
        re_all = re_all[np.linspace(0, len(re_all) - 1, int(max_frames), dtype=int)]

    np.savez(cache_p, re_an_env=re_all.astype(np.float32), h_voc=h_voc.astype(np.float32))
    return {
        "bank_name": bank_name,
        "env": re_all,
        "h_voc": h_voc,
        "prof": src_prof,
        "f0_med_hz": float(src_prof.f0_median_hz),
        "f1_med_hz": float(src_prof.f1_median_hz),
        "f2_med_hz": float(src_prof.f2_median_hz),
        "f3_med_hz": float(src_prof.f3_median_hz),
    }


def extract_contiguous_target_pool(
    wavs: list[np.ndarray],
    tgt_prof: VoiceCloneProfile,
    *,
    lpc_order: int = 48,
    n_cep: int = 64,
    max_frames: int = 3500,
    grid_n: int = 384,
) -> dict[str, Any]:
    """Extract contiguous voiced runs (`next_idx` intact) with `LPC-48 + cep64 + BAP + 4D coord`."""
    envs_runs: list[np.ndarray] = []
    baps_runs: list[np.ndarray] = []
    total = 0

    for w in wavs:
        le, f0, v, bap = analyze_true_harmonic_env(np.asarray(w, dtype=np.float64), sr=SR)
        vm = np.asarray(v, dtype=bool) & (np.asarray(f0, dtype=np.float64) > 40.0)
        dv = np.diff(np.pad(vm.astype(np.int8), (1, 1)))
        for s_i, e_i in zip(np.where(dv == 1)[0], np.where(dv == -1)[0]):
            if int(e_i - s_i) < 4:
                continue
            envs_runs.append(normalize_env_shared_band(le[s_i:e_i], _FREQS))
            baps_runs.append(np.clip(bap[s_i:e_i], 0.004, 0.985))
            total += int(e_i - s_i)
            if total >= int(max_frames):
                break
        if total >= int(max_frames):
            break

    if not envs_runs:
        raise RuntimeError("Target enrollment has no contiguous voiced runs >= 4 frames")

    env = np.vstack(envs_runs)[:max_frames]
    bap_pool = np.vstack(baps_runs)[:max_frames]
    n_pool = len(env)
    next_idx = np.full(n_pool, -1, dtype=np.int32)
    pos = 0
    for run in envs_runs:
        take = min(len(run), n_pool - pos)
        if take <= 0:
            break
        if take > 1:
            next_idx[pos : pos + take - 1] = np.arange(pos + 1, pos + take, dtype=np.int32)
        pos += take

    cep64 = log_env_to_cep(env, n_cep=n_cep)
    a_t, g_t = env_to_lpc(env, order=lpc_order, n_fft=N_FFT)
    lsf = lpc_to_lsf_fast(a_t, grid_n=grid_n)
    res = env - lpc_to_log_env(a_t, g_t, n_fft=N_FFT)
    mel14 = log_env_to_mel_dct(env, n_dim=48, sr=SR)[:, 1:15]
    gap_med_2b = compute_lsf_formant_gap_med_2band(lsf, sr=SR)

    tf1 = float(getattr(tgt_prof, "f1_median_hz", 480.0) or 480.0)
    tf2 = float(getattr(tgt_prof, "f2_median_hz", 1600.0) or 1600.0)
    tf3 = float(getattr(tgt_prof, "f3_median_hz", 2700.0) or 2700.0)
    raw_art = compute_canonical_voiced_coords(env, _FREQS, tf1, tf2, tf3)
    art_mu = np.mean(raw_art, axis=0)
    art_sd = np.maximum(np.std(raw_art, axis=0), 0.08)
    z_art = (raw_art - art_mu[None, :]) / art_sd[None, :]
    w12 = voiced_anchor_weights(z_art)

    return {
        "prof": tgt_prof,
        "env": env,
        "env_mean": np.mean(env, axis=0),
        "cep64": cep64,
        "lsf": lsf,
        "res": res,
        "mel14": mel14,
        "bap_pool": bap_pool,
        "bap_med": np.median(bap_pool, axis=0),
        "next_idx": next_idx,
        "gap_med_2b": gap_med_2b,
        "f1_med_hz": tf1,
        "f2_med_hz": tf2,
        "f3_med_hz": tf3,
        "art_mu": art_mu,
        "art_sd": art_sd,
        "z_art": z_art,
        "w12": w12,
        "lpc_order": int(lpc_order),
        "n_cep": int(n_cep),
        "grid_n": int(grid_n),
    }


def _warp_with_spec(
    env: np.ndarray,
    *,
    knots_3f: tuple[np.ndarray, np.ndarray] | None,
    alpha_raw: float,
    strength: float,
) -> np.ndarray:
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 1e-4 or len(env) == 0:
        return env.copy()
    if knots_3f is not None:
        raw_out_k, src_k = knots_3f
        eff_out_k = src_k + s * (raw_out_k - src_k)
        return _warp_log_env_3formant(env, eff_out_k, src_k, sr=SR, n_fft=N_FFT)
    if abs(float(alpha_raw) - 1.0) > 1e-4:
        a_eff = 1.0 + s * (float(alpha_raw) - 1.0)
        return _warp_log_env_pivot(env, a_eff, sr=SR, n_fft=N_FFT)
    return env.copy()


def _weighted_mean_std(X: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ws = max(float(np.sum(w)), 1e-9)
    wn = (w / ws)[:, None]
    mu = np.sum(wn * X, axis=0)
    var = np.sum(wn * ((X - mu[None, :]) ** 2), axis=0)
    return mu, np.sqrt(np.maximum(var, 1e-6))


def fit_p72_pair_model(
    src_stats: dict[str, Any],
    tgt_pool: dict[str, Any],
    *,
    lpc_order: int = 48,
    n_cep: int = 64,
    grid_n: int = 384,
) -> dict[str, Any]:
    """Fit same-domain VTLN + 12-class `cep64` residuals + class-constrained `LPC-48` Viterbi model."""
    src_prof = src_stats["prof"]
    tgt_prof = tgt_pool["prof"]
    alpha_raw, vtln_info = estimate_clone_vtln(src_prof, tgt_prof)
    knots_3f = _build_3formant_knots(src_prof, tgt_prof, alpha_raw, strength=1.0, sr=SR)

    src_w = normalize_env_shared_band(
        _warp_with_spec(src_stats["env"], knots_3f=knots_3f, alpha_raw=alpha_raw, strength=1.0),
        _FREQS,
    )
    src_w_mean = np.mean(src_w, axis=0)
    src_w_cep64 = log_env_to_cep(src_w, n_cep=n_cep)
    a_sw, g_sw = env_to_lpc(src_w, order=lpc_order, n_fft=N_FFT)
    src_w_lsf = lpc_to_lsf_fast(a_sw, grid_n=grid_n)
    src_w_mel14 = log_env_to_mel_dct(src_w, n_dim=48, sr=SR)[:, 1:15]

    raw_ltas = np.clip(tgt_pool["env_mean"] - src_w_mean, -1.6, 1.6)
    ltas64 = cep_to_log_env(log_env_to_cep(raw_ltas[None, :], n_cep=n_cep), n_bins=N_BINS)[0] * _HI_TAPER

    ot_cep_lo = fit_monge_ot(src_w_cep64[:, 1:25], tgt_pool["cep64"][:, 1:25], reg=0.12, max_eig_ratio=2.3)
    ot_cep_hi = fit_monge_ot(src_w_cep64[:, 25:n_cep], tgt_pool["cep64"][:, 25:n_cep], reg=0.10, max_eig_ratio=2.6)
    ot_lsf = fit_monge_ot(src_w_lsf, tgt_pool["lsf"], reg=0.12, max_eig_ratio=2.2)

    # Articulatory 4D coordinates for source (warped domain) & 12-class conditional cep64 shifts
    sf1, sf2, sf3 = src_stats["f1_med_hz"], src_stats["f2_med_hz"], src_stats["f3_med_hz"]
    if knots_3f is not None:
        sf1, sf2, sf3 = float(knots_3f[0][1]), float(knots_3f[0][2]), float(knots_3f[0][3])
    src_raw_art = compute_canonical_voiced_coords(src_w, _FREQS, sf1, sf2, sf3)
    src_art_mu = np.mean(src_raw_art, axis=0)
    src_art_sd = np.maximum(np.std(src_raw_art, axis=0), 0.08)
    src_z_art = (src_raw_art - src_art_mu[None, :]) / src_art_sd[None, :]
    src_w12 = voiced_anchor_weights(src_z_art)

    glob_delta_cep = np.mean(tgt_pool["cep64"][:, 1:n_cep], axis=0) - np.mean(src_w_cep64[:, 1:n_cep], axis=0)
    class_delta_cep = np.zeros((N_VOICED_ANCHORS, n_cep - 1), dtype=np.float64)
    class_sd_ratio = np.ones((N_VOICED_ANCHORS, n_cep - 1), dtype=np.float64)
    for k in range(N_VOICED_ANCHORS):
        ws = src_w12[:, k]
        wt = tgt_pool["w12"][:, k]
        n_eff = min(float(np.sum(ws)), float(np.sum(wt)))
        sh = float(n_eff / (n_eff + 25.0)) if n_eff >= 8.0 else 0.0
        if sh <= 1e-4:
            continue
        mu_s_k, sd_s_k = _weighted_mean_std(src_w_cep64[:, 1:n_cep], ws)
        mu_t_k, sd_t_k = _weighted_mean_std(tgt_pool["cep64"][:, 1:n_cep], wt)
        res_mu = np.clip((mu_t_k - mu_s_k) - glob_delta_cep, -0.75, 0.75)
        rat_sd = np.clip(sd_t_k / np.maximum(sd_s_k, 0.03) - 1.0, -0.35, 0.45)
        class_delta_cep[k] = sh * res_mu
        class_sd_ratio[k] = 1.0 + sh * rat_sd

    # Build Viterbi query/pool feature space (`lsf48[:24]` + `mel14 * 0.65`) aligned into target geometry via OT
    k_lf = min(24, int(tgt_pool["lsf"].shape[1]))
    tgt_lsf_sd = np.maximum(np.std(tgt_pool["lsf"][:, :k_lf], axis=0), 0.015)
    tgt_mel_sd = np.maximum(np.std(tgt_pool["mel14"], axis=0), 0.04)
    pool_f_spec = np.hstack(
        [
            tgt_pool["lsf"][:, :k_lf] / tgt_lsf_sd[None, :],
            (tgt_pool["mel14"] / tgt_mel_sd[None, :]) * 0.65,
        ]
    )
    src_f_spec = np.hstack(
        [
            src_w_lsf[:, :k_lf] / tgt_lsf_sd[None, :],
            (src_w_mel14 / tgt_mel_sd[None, :]) * 0.65,
        ]
    )
    ot_feat_vit = fit_monge_ot(src_f_spec, pool_f_spec, reg=0.12, max_eig_ratio=2.3)

    return {
        "lpc_order": int(lpc_order),
        "n_cep": int(n_cep),
        "grid_n": int(grid_n),
        "h_voc": src_stats["h_voc"],
        "knots_3f": knots_3f,
        "alpha_raw": float(alpha_raw),
        "vtln_info": vtln_info,
        "ltas64": ltas64,
        "ot_cep_lo": ot_cep_lo,
        "ot_cep_hi": ot_cep_hi,
        "ot_lsf": ot_lsf,
        "src_f1": float(sf1),
        "src_f2": float(sf2),
        "src_f3": float(sf3),
        "src_art_mu": src_art_mu,
        "src_art_sd": src_art_sd,
        "class_delta_cep": class_delta_cep,
        "class_sd_ratio": class_sd_ratio,
        "k_lf": int(k_lf),
        "tgt_lsf_sd": tgt_lsf_sd,
        "tgt_mel_sd": tgt_mel_sd,
        "ot_feat_vit": ot_feat_vit,
        "pool_f_spec": pool_f_spec,
        "pool_z_art": tgt_pool["z_art"],
        "tgt_lsf_pool": tgt_pool["lsf"],
        "tgt_res_pool": tgt_pool["res"],
        "tgt_bap_pool": tgt_pool["bap_pool"],
        "tgt_bap_med": tgt_pool["bap_med"],
        "next_idx": tgt_pool["next_idx"],
        "gap_med_2b": tgt_pool["gap_med_2b"],
    }


def apply_p72_spectral(
    raw_v_env: np.ndarray,
    pair_model: dict[str, Any],
    *,
    mode: str,
    strength: float = 0.90,
    v_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Apply Phase 1.5 / 2 same-domain cloning to voiced frames `(N_v, 513)` -> `(ctrl_env, bap_hi)`."""
    arr = np.asarray(raw_v_env, dtype=np.float64)
    if len(arr) == 0 or float(strength) <= 1e-4:
        return arr.copy(), None
    if mode not in P72_MODES:
        raise ValueError(f"Unknown P72 mode: {mode!r}")

    s = float(np.clip(strength, 0.0, 1.0))
    pre_pwr = np.sum(np.exp(2.0 * arr), axis=1)
    h_voc = pair_model["h_voc"]
    n_cep = int(pair_model["n_cep"])
    lpc_order = int(pair_model["lpc_order"])
    grid_n = int(pair_model["grid_n"])

    # Map synthesis-domain ctrl -> true-harmonic re_an domain before VTLN & spectral operations
    x_re = normalize_env_shared_band(arr, _FREQS) - h_voc[None, :]
    w_re = _warp_with_spec(x_re, knots_3f=pair_model["knots_3f"], alpha_raw=pair_model["alpha_raw"], strength=s)
    s_w = normalize_env_shared_band(w_re, _FREQS)

    opt_bap_hi: np.ndarray | None = None
    bap_w_eff = 0.70

    if mode == "p72_a1_samedom_cep64_ot":
        c_in = log_env_to_cep(s_w, n_cep=n_cep)
        c_out = c_in.copy()
        c_out[:, 1:25] = apply_monge_ot(c_in[:, 1:25], *pair_model["ot_cep_lo"], blend=0.65 * s)
        c_out[:, 25:n_cep] = apply_monge_ot(c_in[:, 25:n_cep], *pair_model["ot_cep_hi"], blend=min(1.0, 0.95 * s))
        y_re = cep_to_log_env(c_out, n_bins=N_BINS)
        b_med = np.asarray(pair_model["tgt_bap_med"][1:], dtype=np.float64)
        opt_bap_hi = np.broadcast_to(b_med[None, :], (len(arr), len(b_med))).copy()
        bap_w_eff = 0.55
    else:
        raw_art = compute_canonical_voiced_coords(s_w, _FREQS, pair_model["src_f1"], pair_model["src_f2"], pair_model["src_f3"])
        z_art_q = (raw_art - pair_model["src_art_mu"][None, :]) / pair_model["src_art_sd"][None, :]
        w12_q = voiced_anchor_weights(z_art_q)

        # Anchor-conditioned cep64 correction (Phase 2) OR global LTAS64 (Phase 1.5)
        is_class12 = mode in ("p72_a4_class12_cep64_viterbi", "p72_a5_class12_strong_viterbi")
        if is_class12:
            c_base = log_env_to_cep(s_w + (0.90 * s * pair_model["ltas64"])[None, :], n_cep=n_cep)
            c_base[:, 1:n_cep] += s * (w12_q @ pair_model["class_delta_cep"])
            # Apply soft class variance scaling (when batch has >= 16 frames) + c25..63 fine OT
            if len(c_base) >= 16:
                mu_b = np.mean(c_base[:, 1:n_cep], axis=0)
                rat = w12_q @ pair_model["class_sd_ratio"]
                c_base[:, 1:n_cep] = mu_b[None, :] + (c_base[:, 1:n_cep] - mu_b[None, :]) * (1.0 + s * (rat - 1.0))
            c_base[:, 25:n_cep] = apply_monge_ot(c_base[:, 25:n_cep], *pair_model["ot_cep_hi"], blend=min(1.0, 0.85 * s))
            s_cond = normalize_env_shared_band(cep_to_log_env(c_base, n_bins=N_BINS), _FREQS)
        else:
            s_cond = normalize_env_shared_band(s_w + (0.90 * s * pair_model["ltas64"])[None, :], _FREQS)

        a_q, g_q = env_to_lpc(s_cond, order=lpc_order, n_fft=N_FFT)
        lsf_q = lpc_to_lsf_fast(a_q, grid_n=grid_n)
        res_q = s_cond - lpc_to_log_env(a_q, g_q, n_fft=N_FFT)

        if mode in ("p72_a2_lpc48_viterbi_med", "p72_a4_class12_cep64_viterbi"):
            w_ot, lsf_xfer, res_xfer, gap_sh, bap_w_eff = 0.70 * s, 0.55 * s, 0.50 * s, 0.65 * s, 0.72
        else:
            w_ot, lsf_xfer, res_xfer, gap_sh, bap_w_eff = 0.80 * s, 0.78 * s, 0.72 * s, 0.85 * s, 0.80
        if mode == "p72_a5_class12_strong_viterbi":
            lsf_xfer, res_xfer, gap_sh = 0.82 * s, 0.75 * s, 0.90 * s

        lsf_ot = enforce_lsf_spacing(np.sort(apply_monge_ot(lsf_q, *pair_model["ot_lsf"], blend=w_ot), axis=1), min_sep=0.007)

        # Build query features from `s_w` aligned via `ot_feat_vit` into target geometry
        a_swq, _ = env_to_lpc(s_w, order=lpc_order, n_fft=N_FFT)
        lsf_swq = lpc_to_lsf_fast(a_swq, grid_n=grid_n)
        mel_swq = log_env_to_mel_dct(s_w, n_dim=48, sr=SR)[:, 1:15]
        k_lf = int(pair_model["k_lf"])
        q_f_raw = np.hstack([lsf_swq[:, :k_lf] / pair_model["tgt_lsf_sd"][None, :], (mel_swq / pair_model["tgt_mel_sd"][None, :]) * 0.65])
        q_f_spec = apply_monge_ot(q_f_raw, *pair_model["ot_feat_vit"], blend=min(1.0, s))

        if is_class12:
            w_art = 1.35 if mode == "p72_a4_class12_cep64_viterbi" else 1.48
            q_f = np.hstack([q_f_spec, z_art_q * w_art])
            pool_f = np.hstack([pair_model["pool_f_spec"], pair_model["pool_z_art"] * w_art])
        else:
            q_f = q_f_spec
            pool_f = pair_model["pool_f_spec"]

        pool_fn2 = np.sum(pool_f * pool_f, axis=1)
        d2 = np.maximum(np.sum(q_f * q_f, axis=1, keepdims=True) + pool_fn2[None, :] - 2.0 * (q_f @ pool_f.T), 0.0)

        idx_sel = np.zeros(len(arr), dtype=np.int32)
        pool_next = pair_model["next_idx"]
        if v_mask is not None and np.count_nonzero(v_mask) == len(arr):
            dv = np.diff(np.pad(np.asarray(v_mask, dtype=np.int8), (1, 1)))
            pos = 0
            for s_i, e_i in zip(np.where(dv == 1)[0], np.where(dv == -1)[0]):
                sl = int(e_i - s_i)
                if sl > 0:
                    idx_sel[pos : pos + sl] = _viterbi_select_pool(d2[pos : pos + sl], pool_f, q_f[pos : pos + sl], pool_next, k_cand=16, lam_slope=0.35, beta_contig=1.5)
                pos += sl
        else:
            idx_sel = _viterbi_select_pool(d2, pool_f, q_f, pool_next, k_cand=16, lam_slope=0.35, beta_contig=1.5)

        lsf_mix = (1.0 - lsf_xfer) * lsf_ot + lsf_xfer * pair_model["tgt_lsf_pool"][idx_sel]
        if v_mask is not None and len(lsf_mix) >= 3 and np.count_nonzero(v_mask) == len(arr):
            dv = np.diff(np.pad(np.asarray(v_mask, dtype=np.int8), (1, 1)))
            pos = 0
            for s_i, e_i in zip(np.where(dv == 1)[0], np.where(dv == -1)[0]):
                sl = int(e_i - s_i)
                if sl >= 3:
                    seg_idx = idx_sel[pos : pos + sl]
                    seg_raw = lsf_mix[pos : pos + sl].copy()
                    for j in range(1, sl - 1):
                        if pool_next[seg_idx[j - 1]] != seg_idx[j] or pool_next[seg_idx[j]] != seg_idx[j + 1]:
                            lsf_mix[pos + j] = 0.10 * seg_raw[j - 1] + 0.80 * seg_raw[j] + 0.10 * seg_raw[j + 1]
                pos += sl
        lsf_mix = enforce_lsf_spacing(np.sort(lsf_mix, axis=1), min_sep=0.007)
        if gap_sh > 0.0:
            lsf_mix = sharpen_lsf_formant_gaps_2band(lsf_mix, pair_model["tgt_lsf_pool"], sr=SR, strength=gap_sh, min_sep=0.007, ref_gap_meds=pair_model["gap_med_2b"])

        res_mix = (1.0 - res_xfer) * res_q + res_xfer * pair_model["tgt_res_pool"][idx_sel]
        y_re = lpc_to_log_env(lsf_to_lpc_batch(lsf_mix), g_q, n_fft=N_FFT) + res_mix
        opt_bap_hi = pair_model["tgt_bap_pool"][idx_sel, 1:]

    # Map cleanly back to ctrl synthesis domain & preserve utterance frame power
    ctrl_out = y_re + h_voc[None, :]
    post_pwr = np.sum(np.exp(2.0 * ctrl_out), axis=1)
    ctrl_out = ctrl_out + (0.5 * np.log(np.maximum(pre_pwr, 1e-18) / np.maximum(post_pwr, 1e-18)))[:, None]
    ctrl_out = np.clip(np.nan_to_num(ctrl_out, nan=0.0, posinf=5.0, neginf=-16.0), -16.0, 5.0)
    if opt_bap_hi is not None:
        return ctrl_out, np.asarray((opt_bap_hi, bap_w_eff), dtype=object)  # packed or split cleanly below
    return ctrl_out, None


def apply_p72_spectral_split(
    raw_v_env: np.ndarray,
    pair_model: dict[str, Any],
    *,
    mode: str,
    strength: float = 0.90,
    v_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, float]:
    """Clean typed wrapper returning `(ctrl_out, opt_bap_hi, bap_w_eff)`."""
    ctrl_out, packed = apply_p72_spectral(raw_v_env, pair_model, mode=mode, strength=strength, v_mask=v_mask)
    if packed is None:
        return ctrl_out, None, 0.0
    bap_hi, bw = packed[0], float(packed[1])
    return ctrl_out, np.asarray(bap_hi, dtype=np.float64), bw


class _P72ClonePatch:
    """Reusable context manager applying same-domain P7 Phase 1.5/2 spectral cloning cleanly."""

    def __init__(self, pair_model: dict[str, Any], *, mode: str) -> None:
        self.pair_model = pair_model
        self.mode = mode
        self._patcher: Any = None

    def __enter__(self) -> Any:
        from exp_20_pybot_larynx.clone import xling_profile as _xp

        real_fn = _xp.apply_xling_clone_to_control
        pair_model = self.pair_model
        mode = self.mode

        def _wrapped(ctrl: Any, *args: Any, **kwargs: Any):
            raw_env = np.asarray(ctrl.log_env, dtype=np.float64).copy()
            raw_tilt = None if getattr(ctrl, "glottal_tilt_db_per_oct", None) is None else np.asarray(ctrl.glottal_tilt_db_per_oct, dtype=np.float64).copy()
            v_mask = np.asarray(ctrl.voiced, dtype=bool) & (np.asarray(ctrl.f0_hz, dtype=np.float64) > 40.0)
            strength = float(kwargs.get("strength", 0.90))
            clone_f0 = bool(kwargs.get("clone_f0", True))

            rt_kw = dict(kwargs)
            rt_kw["quality_tier"] = "realtime"
            out_ctrl, eff_ph, clone_meta = real_fn(ctrl, *args, **rt_kw)
            if clone_f0 and strength > 1e-4 and np.any(v_mask):
                new_v_env, opt_bap_hi, bw = apply_p72_spectral_split(
                    raw_env[v_mask],
                    pair_model,
                    mode=mode,
                    strength=strength,
                    v_mask=v_mask,
                )
                out_ctrl.log_env[v_mask] = new_v_env
                if raw_tilt is not None:
                    out_ctrl.glottal_tilt_db_per_oct = raw_tilt
                if opt_bap_hi is not None:
                    wb = float(np.clip(bw * strength, 0.0, 0.90))
                    out_ctrl.bap[v_mask, 1:] = np.clip(
                        (1.0 - wb) * out_ctrl.bap[v_mask, 1:] + wb * opt_bap_hi,
                        0.005,
                        0.99,
                    )
                clone_meta = {**clone_meta, "p72_mode": mode}
            return out_ctrl, eff_ph, clone_meta

        self._patcher = patch.object(_xp, "apply_xling_clone_to_control", _wrapped)
        return self._patcher.__enter__()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> Any:
        patcher = self._patcher
        self._patcher = None
        return patcher.__exit__(exc_type, exc, tb) if patcher is not None else False


def _load_p72_context(out_root: Path = OUT_ROOT) -> tuple[LarynxStudioEngine, dict[str, list[Path]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    ref_map = _materialize_p7_refs(out_root)
    eng = LarynxStudioEngine()
    eng.ensure_ready()

    ssb73_prof = extract_clone_profile_from_wavs(ref_map["ssb0073"], name="p7_ssb0073", profile_id="p7_eval_ssb0073")
    ssb5_prof = extract_clone_profile_from_wavs(ref_map["ssb0005"], name="p7_ssb0005", profile_id="p7_eval_ssb0005")
    with eng._clone_lock:
        eng._clone_profiles[ssb73_prof.profile_id] = ssb73_prof
        eng._clone_profiles[ssb5_prof.profile_id] = ssb5_prof
        welt_prof = eng._clone_profiles["hsr_welt_zh"]
        sparkle_prof = eng._clone_profiles["hsr_sparkle_zh"]

    src_m = build_same_domain_source_stats(MALE_V2_BANK, out_root=out_root)
    src_f = build_same_domain_source_stats("f5_zh_female_500", out_root=out_root)

    tgt_meta = {
        "welt": {"gender": "male", "foil": "ssb0073", "pid": "hsr_welt_zh", "policy": "male_s16", "prof": welt_prof, "src_stats": src_m},
        "ssb0073": {"gender": "male", "foil": "welt", "pid": "p7_eval_ssb0073", "policy": "male_s16", "prof": ssb73_prof, "src_stats": src_m},
        "sparkle": {"gender": "female", "foil": "ssb0005", "pid": "hsr_sparkle_zh", "policy": "female_sf", "prof": sparkle_prof, "src_stats": src_f},
        "ssb0005": {"gender": "female", "foil": "sparkle", "pid": "p7_eval_ssb0005", "policy": "female_sf", "prof": ssb5_prof, "src_stats": src_f},
    }
    pair_models: dict[str, dict[str, Any]] = {}
    for sp, tm in tgt_meta.items():
        wavs = [_read_24k_pcm(p)[0] for p in ref_map[sp]]
        pool = extract_contiguous_target_pool(wavs, tm["prof"])
        pair_models[sp] = fit_p72_pair_model(tm["src_stats"], pool)

    return eng, ref_map, tgt_meta, pair_models


def verify_hvoc_closure(
    eng: LarynxStudioEngine,
    tgt_meta: dict[str, dict[str, Any]],
    pair_models: dict[str, dict[str, Any]],
    *,
    max_abs_err_np: float = 0.35,
    log=print,
) -> dict[str, float]:
    """Synthesize a test sentence under `p72_a1_samedom_cep64_ot`, re-analyze, and assert residual tilt <= 0.35 Np."""
    dev10, _ = load_p6_zh_eval_texts()
    m_patches = _bank_patches(P6_OUT_ROOT, MALE_V2_BANK, "male")
    out: dict[str, float] = {}
    with ExitStack() as stack:
        for cm in m_patches:
            stack.enter_context(cm)
        stack.enter_context(_P72ClonePatch(pair_models["welt"], mode="p72_a1_samedom_cep64_ot"))
        rec = _synth_s13(eng, dev10[0][1], profile_id="hsr_welt_zh", base_voice_policy="male_s16", quality_tier="realtime", deep_habit=False, clone_f0=True, clone_rate=False)
    le_out, f0_out, v_out, _ = analyze_true_harmonic_env(rec.samples, sr=SR)
    vm = np.asarray(v_out, dtype=bool) & (np.asarray(f0_out, dtype=np.float64) > 40.0)
    syn_mean = np.mean(normalize_env_shared_band(le_out[vm], _FREQS), axis=0)
    tgt_mean = np.mean(pair_models["welt"]["tgt_lsf_pool"], axis=0)
    tgt_env_mean = tgt_mean  # compare directly against welt target env_mean below
    src_env = tgt_meta["welt"]["src_stats"]["env"]
    raw_ref_w, _ = _read_24k_pcm(_materialize_p7_refs(OUT_ROOT)["welt"][0])
    le_rw, f0_rw, v_rw, _ = analyze_true_harmonic_env(raw_ref_w, sr=SR)
    tgt_mean_env = np.mean(normalize_env_shared_band(le_rw[np.asarray(v_rw) & (f0_rw > 40.0)], _FREQS), axis=0)
    del tgt_env_mean, src_env

    m_core = (_FREQS >= 120.0) & (_FREQS <= 8000.0)
    diff = syn_mean[m_core] - tgt_mean_env[m_core]
    mean_abs = float(np.mean(np.abs(diff)))
    mean_signed = float(np.mean(diff))
    out = {"welt_core_mean_abs_np": round(mean_abs, 4), "welt_core_mean_signed_np": round(mean_signed, 4)}
    log(f"[P7.2-HvocCheck] welt [120-8000Hz] mean_abs={mean_abs:.4f} Np, mean_signed={mean_signed:+.4f} Np", flush=True)
    if abs(mean_signed) > max_abs_err_np:
        raise RuntimeError(f"H_voc closure check FAILED: |mean_signed|={abs(mean_signed):.4f} > {max_abs_err_np}")
    return out


def run_phase2_ablation(*, out_root: Path = OUT_ROOT, skip_judge: bool = False, log=print) -> dict[str, Any]:
    """Evaluate all 4 targets on ZH_DEV10 across P6 baselines + 5 P7.2 same-domain/Phase-2 arms."""
    from . import zh_nat_p6_bank as _p6b

    out_root.mkdir(parents=True, exist_ok=True)
    dev10, _ = load_p6_zh_eval_texts()
    eng, ref_map, tgt_meta, pair_models = _load_p72_context(out_root)
    hvoc_chk = verify_hvoc_closure(eng, tgt_meta, pair_models, log=log)
    human_stats = {sp: _human_ref_acoustic_stats(ps) for sp, ps in ref_map.items()}

    m_patches = _bank_patches(P6_OUT_ROOT, MALE_V2_BANK, "male")
    f_patches = _bank_patches(P6_OUT_ROOT, "f5_zh_female_500", "sf")

    arms: list[dict[str, Any]] = []
    for sp, tm in tgt_meta.items():
        base_ps = m_patches if tm["gender"] == "male" else f_patches
        arms.append({"speaker": sp, "foil": tm["foil"], "arm": "p6_default_hq", "mode": "s13", "pid": tm["pid"], "policy": tm["policy"], "quality_tier": "hq", "patches": base_ps})
        if tm["gender"] == "male":
            _, v2_hi_ps = _v2_arm_patches(P6_OUT_ROOT, "v2_coral_hi_no_refine")
            arms.append({"speaker": sp, "foil": tm["foil"], "arm": "p6_v2_coral_hi", "mode": "s13", "pid": tm["pid"], "policy": tm["policy"], "quality_tier": "hq", "patches": v2_hi_ps})
        for p72m in P72_MODES:
            arms.append({
                "speaker": sp,
                "foil": tm["foil"],
                "arm": p72m,
                "mode": "s13",
                "pid": tm["pid"],
                "policy": tm["policy"],
                "quality_tier": "realtime",
                "patches": [*base_ps, _P72ClonePatch(pair_models[sp], mode=p72m)],
            })

    captured_w16: list[np.ndarray] = []
    real_to_16k = _p6b._to_16k

    def _cap_to_16k(w24: np.ndarray) -> np.ndarray:
        w16 = real_to_16k(w24)
        captured_w16.append(w16)
        return w16

    with patch.object(_p6b, "_to_16k", _cap_to_16k):
        scored, human_sim = _score_zh_arms(eng, arms, dev10, ref_map, human_stats, skip_judge=skip_judge, log=log)

    if not skip_judge:
        from tools.judge.judge_cli import JudgeModels, load_audio_16k_mono

        if len(captured_w16) != len(arms) * len(dev10):
            raise RuntimeError(f"Captured audio count mismatch: {len(captured_w16)} vs {len(arms) * len(dev10)}")
        jm = JudgeModels(load_asr=False)
        src_embs = {
            "male": jm.embed(load_audio_16k_mono(SRC_MALE_REF)),
            "female": jm.embed(load_audio_16k_mono(SRC_FEMALE_REF)),
        }
        n_utt = len(dev10)
        for idx_a, spec in enumerate(arms):
            key = spec.get("key") or f"{spec['speaker']}/{spec['arm']}"
            row = scored[key]
            src_emb = src_embs[tgt_meta[spec["speaker"]]["gender"]]
            slice_w = captured_w16[idx_a * n_utt : (idx_a + 1) * n_utt]
            ss = float(np.mean([float(np.dot(jm.embed(w16), src_emb)) for w16 in slice_w]))
            row["sim_src_base"] = round(ss, 4)
            row["margin_src"] = round(float(row.get("sim_target", 0.0)) - ss, 4)

    rank_rows: list[dict[str, Any]] = []
    for m in P72_MODES:
        rs = [scored[f"{sp}/{m}"] for sp in tgt_meta if "sim_target" in scored.get(f"{sp}/{m}", {})]
        if len(rs) != len(tgt_meta):
            continue
        m_sim = float(np.mean([r["sim_target"] for r in rs]))
        m_src = float(np.mean([r["sim_src_base"] for r in rs]))
        m_mar = float(np.mean([r["margin_src"] for r in rs]))
        m_cer = float(np.mean([r["cer"] for r in rs]))
        sc = m_sim + 0.35 * m_mar - 0.85 * m_cer
        rank_rows.append({"arm": m, "score": round(sc, 4), "mean_sim": round(m_sim, 4), "mean_src": round(m_src, 4), "mean_margin_src": round(m_mar, 4), "mean_cer": round(m_cer, 4)})
    rank_rows.sort(key=lambda x: x["score"], reverse=True)
    best_p72 = rank_rows[0]["arm"] if rank_rows else "p72_a4_class12_cep64_viterbi"
    hi_sim_p72 = str(max(rank_rows, key=lambda x: x["mean_sim"])["arm"]) if rank_rows else best_p72

    controls = {
        "welt": _run_stage_b_controls(eng, tgt_meta["welt"]["prof"], base_policy="male_s16", patches=[*m_patches, _P72ClonePatch(pair_models["welt"], mode=best_p72)]),
        "sparkle": _run_stage_b_controls(eng, tgt_meta["sparkle"]["prof"], base_policy="female_sf", patches=[*f_patches, _P72ClonePatch(pair_models["sparkle"], mode=best_p72)]),
    }
    if not (controls["welt"]["all_ok"] and controls["sparkle"]["all_ok"]):
        raise RuntimeError(f"Stage B controls FAILED in P7 Phase 2: {controls}")

    s_sh_m = audit_s_sh_separation(P6_OUT_ROOT / MALE_V2_BANK / f"knowledge_{MALE_V2_BANK}.npz", min_delta_hz=1800.0)
    s_sh_f = audit_s_sh_separation(P6_OUT_ROOT / "f5_zh_female_500" / "knowledge_f5_zh_female_500.npz", min_delta_hz=1800.0)

    doc = {
        "schema": "zh-nat-p7-phase2-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_neural_weights_mb": 0.0,
        "hvoc_check": hvoc_chk,
        "best_arm": best_p72,
        "highest_sim_arm": hi_sim_p72,
        "ranking": rank_rows,
        "controls": controls,
        "base_s_sh_audit": {"male_v2": s_sh_m, "female_p6": s_sh_f},
        "human_reference": {sp: {**human_stats[sp], **human_sim.get(sp, {})} for sp in ref_map},
        "arms": scored,
    }
    write_json(out_root / "p7_phase2_eval.json", doc)

    md = [
        "# Stage P7 Phase 1.5 & 2 同域修正 + 12类音素条件化高阶克隆评测（`0.0 MB` 权重）",
        "",
        f"- `H_voc` 闭环检查：`welt [120-8000Hz]` `mean_signed={hvoc_chk['welt_core_mean_signed_np']:+.4f} Np`, `mean_abs={hvoc_chk['welt_core_mean_abs_np']:.4f} Np`",
        f"- 综合推荐最佳：**`{best_p72}`** | 最高相似度方案：**`{hi_sim_p72}`**",
        f"- 可控性 Stage B (`8/8`)：male=`{controls['welt']['all_ok']}`, female=`{controls['sparkle']['all_ok']}`",
        "",
        "| 目标 / 方案 | FB | `F0` (`Δst`) | `CER_norm` (`ed`) | `sim_target` | `sim_src_base` | `margin_src` | `margin_foil` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, r in scored.items():
        cer_s = f"{r['cer']} ({r['total_edits']})" if "cer" in r else "-"
        md.append(
            f"| `{key}` | {r.get('dp_fallbacks', '-')} | {r['f0_med_hz']} (`{r['delta_f0_st']:+.2f}`) | "
            f"{cer_s} | {r.get('sim_target', '-')} | {r.get('sim_src_base', '-')} | {r.get('margin_src', '-')} | {r.get('margin', '-')} |"
        )
    (out_root / "p7_phase2_eval.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return doc


def build_p72_preview_html(*, out_root: Path = OUT_ROOT, log=print) -> Path:
    """Build equalized `-20 dBFS` HTML A/B comparison page (`REF / F5-335M / P6 / P7.2-BEST / P7.2-HI`)."""
    from tools.judge.judge_cli import JudgeModels, load_audio_16k_mono

    out_root.mkdir(parents=True, exist_ok=True)
    wav_dir = out_root / "p7_phase2_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    eval_p = out_root / "p7_phase2_eval.json"
    eval_doc = read_json(eval_p) if eval_p.is_file() else {}
    best_p72 = str(eval_doc.get("best_arm") or "p72_a4_class12_cep64_viterbi")
    hi_p72 = str(eval_doc.get("highest_sim_arm") or "p72_a5_class12_strong_viterbi")
    pair = [best_p72, hi_p72] if hi_p72 != best_p72 else [best_p72, "p72_a1_samedom_cep64_ot" if best_p72 != "p72_a1_samedom_cep64_ot" else "p72_a3_lpc48_viterbi_hi"]

    zh_ex = [zh for zh, _ in STORY_PAIRS[:6]]
    eng, ref_map, _, pair_models = _load_p72_context(out_root)
    m_patches = _bank_patches(P6_OUT_ROOT, MALE_V2_BANK, "male")
    f_patches = _bank_patches(P6_OUT_ROOT, "f5_zh_female_500", "sf")
    _, v2_hi_patches = _v2_arm_patches(P6_OUT_ROOT, "v2_coral_hi_no_refine")

    welt_ref_p = wav_dir / "welt_ref_preview.wav"
    sparkle_ref_p = wav_dir / "sparkle_ref_preview.wav"
    welt_dur = _build_welt_ref_preview(welt_ref_p)
    sparkle_dur = _build_sparkle_ref_preview(sparkle_ref_p)

    def _run_pl(pid: str, policy: str, qt: str, patches: list[Any]) -> np.ndarray:
        pl = {"engine_mode": "multilingual_s13", "quality_tier": qt, "base_voice_policy": policy, "deep_habit": False, "clone_profile_id": pid, "clone_f0": True, "clone_rate": False}
        with ExitStack() as stack:
            for cm in patches:
                stack.enter_context(cm)
            return _synth_paras(eng, zh_ex, pl)

    def _concat_f5(subset: str) -> np.ndarray:
        return _concat_with_pauses([_read_24k_pcm(V2_F5_DIR / subset / f"story_{i + 1:02d}.flac")[0] for i in range(6)], pause_s=0.45)

    log(f"[P7.2-Preview] Synthesizing Welt & Sparkle long-form WAVs ({pair})...", flush=True)
    raw_waves = {
        "welt_f5_ceiling": _concat_f5("f5_story_welt"),
        "welt_p6_best": _run_pl("hsr_welt_zh", "male_s16", "hq", v2_hi_patches),
        f"welt_{pair[0]}": _run_pl("hsr_welt_zh", "male_s16", "realtime", [*m_patches, _P72ClonePatch(pair_models["welt"], mode=pair[0])]),
        f"welt_{pair[1]}": _run_pl("hsr_welt_zh", "male_s16", "realtime", [*m_patches, _P72ClonePatch(pair_models["welt"], mode=pair[1])]),
        "sparkle_f5_ceiling": _concat_f5("f5_story_sparkle"),
        "sparkle_p6_best": _run_pl("hsr_sparkle_zh", "female_sf", "hq", f_patches),
        f"sparkle_{pair[0]}": _run_pl("hsr_sparkle_zh", "female_sf", "realtime", [*f_patches, _P72ClonePatch(pair_models["sparkle"], mode=pair[0])]),
        f"sparkle_{pair[1]}": _run_pl("hsr_sparkle_zh", "female_sf", "realtime", [*f_patches, _P72ClonePatch(pair_models["sparkle"], mode=pair[1])]),
    }
    equalized_wavs(wav_dir, raw_waves, target_db=-20.0)

    jm = JudgeModels(load_asr=False)
    centroids = {
        "welt": _l2_norm(np.mean(np.stack([jm.embed(load_audio_16k_mono(p)) for p in ref_map["welt"]], axis=0), axis=0)),
        "sparkle": _l2_norm(np.mean(np.stack([jm.embed(load_audio_16k_mono(p)) for p in ref_map["sparkle"]], axis=0), axis=0)),
        "src_male": jm.embed(load_audio_16k_mono(SRC_MALE_REF)),
        "src_female": jm.embed(load_audio_16k_mono(SRC_FEMALE_REF)),
    }

    uris = {"welt_ref": _audio_data_uri(welt_ref_p), "sparkle_ref": _audio_data_uri(sparkle_ref_p)}
    meta_stats: dict[str, dict[str, Any]] = {}
    for k in raw_waves:
        p = wav_dir / f"{k}.wav"
        arr, _ = sf.read(p, dtype="float64")
        if not check_wav_sanity(arr, SR)["ok"]:
            raise RuntimeError(f"Preview WAV sanity failed: {p}")
        sp = "welt" if k.startswith("welt_") else "sparkle"
        src_k = "src_male" if sp == "welt" else "src_female"
        emb = jm.embed(_to_16k(arr))
        meta_stats[k] = {
            "dur": round(len(arr) / float(SR), 2),
            "sim_tgt": round(float(np.dot(emb, centroids[sp])), 4),
            "sim_src": round(float(np.dot(emb, centroids[src_k])), 4),
        }
        uris[k] = _audio_data_uri(p)

    def _card(title: str, sub: str, key: str, badge: str) -> str:
        st = meta_stats.get(key)
        st_s = f" | {st['dur']}s | sim_tgt={st['sim_tgt']} | sim_src={st['sim_src']}" if st else ""
        return (
            f"<div class='card'><div class='row'><span class='badge'>{html_lib.escape(badge)}</span>"
            f"<b>{html_lib.escape(title)}</b><span class='meta'>{html_lib.escape(sub + st_s)}</span></div>"
            f"<audio controls preload='metadata' src='{uris[key]}'></audio></div>"
        )

    ev_rows = []
    for k, r in (eval_doc.get("arms") or {}).items():
        ev_rows.append(
            f"<tr><td><code>{html_lib.escape(k)}</code></td><td>{r.get('cer', '-')} ({r.get('total_edits', '-')})</td>"
            f"<td>{r.get('sim_target', '-')}</td><td>{r.get('sim_src_base', '-')}</td><td>{r.get('margin_src', '-')}</td></tr>"
        )

    html_text = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>Stage P7 Phase 2 同域修正 + 12类条件化 Viterbi 对比试听（Welt + Sparkle）</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f141a; color: #e6edf3; max-width: 980px; margin: 28px auto; padding: 0 18px; line-height: 1.55; }}
  h1, h2 {{ color: #79c0ff; }}
  .panel {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 16px; margin-bottom: 18px; }}
  .card {{ background: #0d1117; border: 1px solid #2b313a; border-radius: 8px; padding: 12px; margin: 10px 0; }}
  .row {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 8px; }}
  .badge {{ background: #238636; color: #fff; padding: 2px 8px; border-radius: 999px; font-size: 12px; }}
  .meta {{ color: #8b949e; font-size: 13px; }}
  audio {{ width: 100%; height: 38px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ border-bottom: 1px solid #2b313a; padding: 6px 8px; text-align: left; }}
  th {{ color: #79c0ff; }}
</style>
</head>
<body>
<h1>Stage P7 Phase 1.5 & 2：同域修正 + 12类条件化高阶克隆试听（-20 dBFS）</h1>
<p class="meta">生成时间：{datetime.now(timezone.utc).isoformat()} | 运行时 0.0 MB 权重 | 综合最佳：<code>{html_lib.escape(pair[0])}</code> | 高相似度：<code>{html_lib.escape(pair[1])}</code></p>
<div class="panel">
  <h2>一、瓦尔特·杨（Welt / hsr_welt_zh）对比</h2>
  {_card("真人原声参考（Welt 干声）", f"{welt_dur}s", "welt_ref", "REF")}
  {_card("335M F5-TTS 上限参照", "神经网络对照", "welt_f5_ceiling", "F5-335M")}
  {_card("P6 基线最佳（v2_coral_hi_no_refine）", "0.0 MB 旧克隆器", "welt_p6_best", "P6-BEST")}
  {_card(f"P7.2 综合最佳（{pair[0]}）", "0.0 MB 同域+条件化", f"welt_{pair[0]}", "P7.2-BEST")}
  {_card(f"P7.2 高相似度对照（{pair[1]}）", "0.0 MB 同域+条件化", f"welt_{pair[1]}", "P7.2-HI")}
</div>
<div class="panel">
  <h2>二、花火（Sparkle / hsr_sparkle_zh）对比</h2>
  {_card("真人原声参考（Sparkle 干声）", f"{sparkle_dur}s", "sparkle_ref", "REF")}
  {_card("335M F5-TTS 上限参照", "神经网络对照", "sparkle_f5_ceiling", "F5-335M")}
  {_card("P6 基线最佳（f5_zh_female_500 nopool）", "0.0 MB 旧克隆器", "sparkle_p6_best", "P6-BEST")}
  {_card(f"P7.2 综合最佳（{pair[0]}）", "0.0 MB 同域+条件化", f"sparkle_{pair[0]}", "P7.2-BEST")}
  {_card(f"P7.2 高相似度对照（{pair[1]}）", "0.0 MB 同域+条件化", f"sparkle_{pair[1]}", "P7.2-HI")}
</div>
<div class="panel">
  <h2>三、ZH_DEV10 4说话人定量结果</h2>
  <table><thead><tr><th>方案</th><th>CER_norm (ed)</th><th>sim_target</th><th>sim_src_base</th><th>margin_src</th></tr></thead>
  <tbody>{''.join(ev_rows)}</tbody></table>
</div>
</body>
</html>
"""
    out_html = out_root / "p7_phase2_preview.html"
    out_html.write_text(html_text, encoding="utf-8")
    log(f"[P7.2-Preview] Wrote {out_html} ({out_html.stat().st_size / (1024.0 * 1024.0):.2f} MB)", flush=True)
    return out_html


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage P7 Phase 1.5 & 2 benchmark.")
    ap.add_argument("action", choices=("phase2", "preview-html", "all"))
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    ap.add_argument("--skip-judge", action="store_true")
    args = ap.parse_args()

    if args.action in ("phase2", "all"):
        run_phase2_ablation(out_root=args.out_root, skip_judge=args.skip_judge)
        print((args.out_root / "p7_phase2_eval.md").read_text(encoding="utf-8"), flush=True)
    if args.action in ("preview-html", "all"):
        build_p72_preview_html(out_root=args.out_root)


if __name__ == "__main__":
    main()
