#!/usr/bin/env python3
"""Generate standalone no-spoiler blind A/B listening page `docs/voice-cue-14-m5-xling.html` (-20 dBFS).

Compares M4 baseline WAVs (cached under `samples/{p0_baseline,p3_ceiling,p4b_ko}/` or supplied via `--m4-dir`)
against M5 updated native KB + P3c / opt-in M5 GMM-OT variants across:
1. Native Mandarin (`zh`)
2. Native Korean (`ko`)
3. Cross-lingual `zh -> en` (`ascend_17`)
4. Cross-lingual `en -> zh` (`bdl`)
5. Cross-lingual `zh -> ja` (`sparkle`)
6. Cross-lingual `zh -> ko` (`sparkle`)

Saves the blind answer key strictly outside HTML to `exp_20_pybot_larynx/samples/m5_xling/blind_key.json`.
"""
from __future__ import annotations

import argparse
import base64
from dataclasses import replace as dc_replace
from fractions import Fraction
import html
import io
import json
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp_20_pybot_larynx import SR  # noqa: E402
from exp_20_pybot_larynx.clone.gmm_ot import GMMOTConfig  # noqa: E402
from exp_20_pybot_larynx.clone.profile import extract_clone_profile  # noqa: E402
from exp_20_pybot_larynx.clone.render_bilingual_id import render_c0  # noqa: E402
from exp_20_pybot_larynx.clone.xling_profile import (  # noqa: E402
    DEFAULT_XLING_CLONE_CONFIG,
    M5_GMM_OT_CANDIDATE_CONFIG,
    XlingCloneConfig,
)
from exp_20_pybot_larynx.multilingual.renderer import (  # noqa: E402
    DEFAULT_SEAM_PARAMS,
    register_default_frontends,
    synthesize_multilingual_native,
)

XLING_EVAL_JSON = REPO_ROOT / "exp_20_pybot_larynx" / "eval_sets" / "xling_v1.json"
JA_EVAL_JSON = REPO_ROOT / "exp_20_pybot_larynx" / "eval_sets" / "ja_v1.json"
KO_EVAL_JSON = REPO_ROOT / "exp_20_pybot_larynx" / "eval_sets" / "ko_v1.json"

P0_DIR = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "p0_baseline"
P3_DIR = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "p3_ceiling"
P4B_DIR = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "p4b_ko"
M5_DIR = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "m5_xling"
OUT_HTML = REPO_ROOT / "docs" / "voice-cue-14-m5-xling.html"


def _resolve(p: str) -> Path:
    cand = Path(p)
    return cand if cand.is_absolute() else (REPO_ROOT / cand)


def _normalize_wav_dbfs(wav: np.ndarray, sr: int, target_dbfs: float = -20.0) -> tuple[np.ndarray, int]:
    x = np.asarray(wav, dtype=np.float64)
    if x.ndim > 1:
        x = np.mean(x, axis=1)
    if int(sr) != SR:
        frac = Fraction(SR, int(sr)).limit_denominator(100)
        x = resample_poly(x, frac.numerator, frac.denominator)
        sr = SR
    rms = float(np.sqrt(np.mean(np.square(x)))) if x.size else 0.0
    if rms > 1e-6:
        cur_db = 20.0 * np.log10(rms)
        x = x * (10.0 ** ((target_dbfs - cur_db) / 20.0))
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak > 0.98:
        x = x * (0.98 / peak)
    return x, int(sr)


def _arr_to_data_uri(wav: np.ndarray, sr: int = SR, target_dbfs: float = -20.0) -> str:
    x, sr_out = _normalize_wav_dbfs(wav, sr, target_dbfs=target_dbfs)
    buf = io.BytesIO()
    sf.write(buf, np.asarray(x, dtype=np.float32), sr_out, format="WAV", subtype="PCM_16")
    return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _wav_to_data_uri(path: Path, target_dbfs: float = -20.0) -> str:
    x, sr = sf.read(str(path), dtype="float64")
    return _arr_to_data_uri(x, sr=int(sr), target_dbfs=target_dbfs)


def _read_24k(path: Path) -> np.ndarray:
    x, sr = sf.read(str(path), dtype="float64")
    x24, _ = _normalize_wav_dbfs(x, int(sr), target_dbfs=-20.0)
    return x24


def _resolve_xling_cfg(preset: str) -> XlingCloneConfig:
    norm = str(preset).strip().lower()
    if norm == "p3c":
        return DEFAULT_XLING_CLONE_CONFIG
    if norm == "m5_gmm_ot_hiatus":
        return dc_replace(M5_GMM_OT_CANDIDATE_CONFIG, protect_vowel_hiatus=True)
    if norm == "m5_manner_gated":
        return dc_replace(
            M5_GMM_OT_CANDIDATE_CONFIG,
            use_synth_source_for_xling=False,
            protect_vowel_hiatus=True,
            gmm_ot_cfg=GMMOTConfig(
                lo_start=4,
                alpha_lo_vowel=0.08,
                alpha_lo_glide=0.04,
                alpha_lo_nasal=0.03,
                alpha_lo_obstruent=0.02,
                alpha_lo_unknown=0.04,
                cap_lo_l2_vowel=0.18,
                cap_lo_l2_glide=0.12,
                cap_lo_l2_nasal=0.08,
                cap_lo_l2_obstruent=0.05,
                cap_lo_l2_unknown=0.10,
                state_mean_alpha=0.75,
                state_shrink_c=64.0,
                reg_rel_mid=0.28,
                reg_rel_hi=0.38,
                alpha_mid=0.95,
                alpha_hi=0.58,
                manner_mid_scale_glide=0.70,
                manner_mid_scale_nasal=0.50,
                manner_mid_scale_obstruent=0.20,
            ),
        )
    raise ValueError(f"Unknown --m5-preset={preset!r}; expected 'p3c', 'm5_gmm_ot_hiatus', or 'm5_manner_gated'.")


def _render_or_load(
    cand_path: Path,
    *,
    text: str,
    target_enroll_wavs: list[Path] | None = None,
    target_enroll_lang: str | None = None,
    xling_cfg: XlingCloneConfig | None = None,
    seed: int = 2026,
    force_synth: bool = False,
) -> Path:
    if cand_path.is_file() and not force_synth:
        return cand_path
    register_default_frontends()
    tgt_prof = None
    if target_enroll_wavs:
        waves = [_read_24k(p) for p in target_enroll_wavs]
        tgt_prof = extract_clone_profile(waves, name=cand_path.stem, profile_id=cand_path.stem, orig_sr_hint=SR)
    wav, _, _ = synthesize_multilingual_native(
        text,
        seam_params=DEFAULT_SEAM_PARAMS,
        target_profile=tgt_prof,
        clone_strength=0.90,
        xling_clone=bool(tgt_prof is not None),
        target_enroll_lang=target_enroll_lang,
        xling_cfg=xling_cfg,
        seed=seed,
    )
    cand_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(cand_path), np.asarray(wav, dtype=np.float32), SR, subtype="PCM_16")
    return cand_path


def _find_cached_m4(candidates: list[Path]) -> Path | None:
    for p in candidates:
        if p.is_file():
            return p
    return None


def build_html(
    *,
    out_html: Path = OUT_HTML,
    m5_dir: Path = M5_DIR,
    m5_preset: str = "p3c",
    force_synth: bool = False,
    seed: int = 20261203,
) -> Path:
    """Assemble blind A/B comparison page `docs/voice-cue-14-m5-xling.html` & `blind_key.json`."""
    xling_eval = json.loads(XLING_EVAL_JSON.read_text(encoding="utf-8"))
    ja_eval = json.loads(JA_EVAL_JSON.read_text(encoding="utf-8"))
    ko_eval = json.loads(KO_EVAL_JSON.read_text(encoding="utf-8"))
    xling_cfg = _resolve_xling_cfg(m5_preset)
    m5_wavs = m5_dir / "wavs"

    # 1. Native ZH (fixed_texts_zh[0])
    zh_txt = str(xling_eval["fixed_texts_zh"][0])
    m4_zh = _find_cached_m4(
        [
            P0_DIR / "wavs" / "s13_native" / "zh_fixed_zh_00.wav",
            P0_DIR / "wavs" / "s13_native" / "zh_fixed_00.wav",
            P0_DIR / "wavs" / "native" / "zh_00.wav",
            m5_dir / "m4_cached" / "zh_00.wav",
        ]
    )
    if m4_zh is None:
        raise FileNotFoundError("Missing cached M4 native ZH WAV under samples/p0_baseline or samples/m5_xling/m4_cached")
    m5_zh = _render_or_load(m5_wavs / "zh_native_00.wav", text=zh_txt, seed=2026, force_synth=force_synth)

    # 2. Native KO (kss_heldout[2])
    kss_it = ko_eval["kss_heldout"][2]
    kss_id = str(kss_it["id"])
    kss_txt = str(kss_it["text"])
    kss_ref = _resolve(kss_it["ref_wav"])
    m4_ko = _find_cached_m4(
        [
            P4B_DIR / "sf_kss_50" / f"{kss_id}.wav",
            m5_dir / "m4_cached" / f"{kss_id}.wav",
        ]
    )
    if m4_ko is None:
        raise FileNotFoundError(f"Missing cached M4 native KO WAV ({P4B_DIR / 'sf_kss_50' / (kss_id + '.wav')})")
    m5_ko_gate = m5_dir / "ko" / "sf_kss_50" / f"{kss_id}.wav"
    m5_ko = m5_ko_gate if (m5_ko_gate.is_file() and not force_synth) else _render_or_load(
        m5_wavs / f"ko_native_{kss_id}.wav", text=f"[ko]{kss_txt}[/ko]", seed=2026, force_synth=force_synth
    )

    # 3. Cross-lingual zh -> en (ascend_17)
    a17_enr = [_resolve(x["wav"]) for x in xling_eval["targets"]["ascend_17"]["enroll_zh"]]
    a17_txt = next(x["text"] for x in xling_eval["targets"]["ascend_17"]["synth_texts_en"] if x["id"] == "test_00002")
    m4_a17 = P3_DIR / "wavs" / "xling" / "ascend_17" / "en_test_00002.wav"
    m5_a17_gate = m5_dir / "p3" / "wavs" / "xling" / "ascend_17" / "en_test_00002.wav"
    m5_a17 = m5_a17_gate if (m5_preset == "p3c" and m5_a17_gate.is_file() and not force_synth) else _render_or_load(
        m5_wavs / "ascend_17_en.wav",
        text=a17_txt,
        target_enroll_wavs=a17_enr,
        target_enroll_lang="zh",
        xling_cfg=xling_cfg,
        seed=2026,
        force_synth=force_synth,
    )

    # 4. Cross-lingual en -> zh (bdl)
    bdl_enr = [_resolve(x["wav"]) for x in xling_eval["targets"]["bdl"]["enroll_en"]]
    bdl_txt = next(x["text"] for x in xling_eval["targets"]["bdl"]["synth_texts_zh"] if x["id"] == "fixed_zh_00")
    m4_bdl = P3_DIR / "wavs" / "xling" / "bdl" / "zh_fixed_zh_00.wav"
    m5_bdl_gate = m5_dir / "p3" / "wavs" / "xling" / "bdl" / "zh_fixed_zh_00.wav"
    m5_bdl = m5_bdl_gate if (m5_preset == "p3c" and m5_bdl_gate.is_file() and not force_synth) else _render_or_load(
        m5_wavs / "bdl_zh.wav",
        text=bdl_txt,
        target_enroll_wavs=bdl_enr,
        target_enroll_lang="en",
        xling_cfg=xling_cfg,
        seed=2026,
        force_synth=force_synth,
    )

    # 5. Cross-lingual zh -> ja (sparkle)
    sp_ja_enr = [_resolve(x["wav"]) for x in ja_eval["xling_zh_to_ja"]["enroll_wavs"]]
    sp_ja_txt = str(ja_eval["xling_zh_to_ja"]["texts_ja"][3])
    m4_sp_ja = P3_DIR / "wavs" / "ja" / "sparkle" / "xja_03.wav"
    m5_sp_ja_gate = m5_dir / "p3" / "wavs" / "ja" / "sparkle" / "xja_03.wav"
    m5_sp_ja = m5_sp_ja_gate if (m5_preset == "p3c" and m5_sp_ja_gate.is_file() and not force_synth) else _render_or_load(
        m5_wavs / "sparkle_ja.wav",
        text=f"[ja]{sp_ja_txt}[/ja]",
        target_enroll_wavs=sp_ja_enr,
        target_enroll_lang="zh",
        xling_cfg=xling_cfg,
        seed=2026,
        force_synth=force_synth,
    )

    # 6. Cross-lingual zh -> ko (sparkle)
    sp_ko_idx = 3
    sp_ko_enr = [_resolve(x["wav"]) for x in ko_eval["xling_zh_to_ko"]["enroll_wavs"]]
    sp_ko_txt = str(ko_eval["xling_zh_to_ko"]["texts_ko"][sp_ko_idx])
    m4_sp_ko = P4B_DIR / "sparkle_clone" / f"xko_{sp_ko_idx:02d}.wav"
    m5_sp_ko_gate = m5_dir / "ko" / "sparkle_clone" / f"xko_{sp_ko_idx:02d}.wav"
    m5_sp_ko = m5_sp_ko_gate if (m5_preset == "p3c" and m5_sp_ko_gate.is_file() and not force_synth) else _render_or_load(
        m5_wavs / "sparkle_ko.wav",
        text=f"[ko]{sp_ko_txt}[/ko]",
        target_enroll_wavs=sp_ko_enr,
        target_enroll_lang="zh",
        xling_cfg=xling_cfg,
        seed=2026,
        force_synth=force_synth,
    )

    # Ensure C0 references exist even when cached C0 isn't on disk
    c0_zh_uri = (
        _wav_to_data_uri(P0_DIR / "wavs" / "c0" / "ascend_17" / "en_test_00002.wav")
        if (P0_DIR / "wavs" / "c0" / "ascend_17" / "en_test_00002.wav").is_file()
        else _arr_to_data_uri(render_c0(_read_24k(a17_enr[0]), seed=2026), sr=SR)
    )
    c0_bdl_uri = (
        _wav_to_data_uri(P0_DIR / "wavs" / "c0" / "bdl" / "en_bdl_0012.wav")
        if (P0_DIR / "wavs" / "c0" / "bdl" / "en_bdl_0012.wav").is_file()
        else _arr_to_data_uri(render_c0(_read_24k(bdl_enr[0]), seed=2026), sr=SR)
    )
    c0_sp_uri = (
        _wav_to_data_uri(P0_DIR / "wavs" / "c0" / "sparkle" / "zh_VO_ZH_Archive_Sparkle_1.wav")
        if (P0_DIR / "wavs" / "c0" / "sparkle" / "zh_VO_ZH_Archive_Sparkle_1.wav").is_file()
        else _arr_to_data_uri(render_c0(_read_24k(sp_ja_enr[0]), seed=2026), sr=SR)
    )

    raw_groups: list[dict[str, Any]] = [
        {
            "group_id": 1,
            "pair": "zh_native_00",
            "title": "第 1 组：原生中文底座清晰度对比（zh native）",
            "prompt": zh_txt,
            "ref_label": None,
            "ref_uri": None,
            "c0_label": None,
            "c0_uri": None,
            "cand_m4": ("M4 基线 (Stage 15 ZH)", m4_zh),
            "cand_m5": ("M5 更新中文声库规则", m5_zh),
        },
        {
            "group_id": 2,
            "pair": f"ko_native_{kss_id}",
            "title": "第 2 组：原生韩语底座清晰度对比（ko native）",
            "prompt": kss_txt,
            "ref_label": "KSS 真人发音对照（仅作韩语清晰度参考）",
            "ref_uri": _wav_to_data_uri(kss_ref),
            "c0_label": None,
            "c0_uri": None,
            "cand_m4": ("M4 基线 (Stage 15 KO)", m4_ko),
            "cand_m5": ("M5 更新韩语前端与声库", m5_ko),
        },
        {
            "group_id": 3,
            "pair": "ascend_17 zh->en",
            "title": "第 3 组：跨语种 中 -> 英（ascend_17 女声, zh -> en）",
            "prompt": a17_txt,
            "ref_label": "真实参考音频（ascend_17 中文）",
            "ref_uri": _wav_to_data_uri(a17_enr[0]),
            "c0_label": "声码器上限参考 C0（TrueHarmEnv 再合成）",
            "c0_uri": c0_zh_uri,
            "cand_m4": ("M4 P3c 基线", m4_a17),
            "cand_m5": (f"M5 ({m5_preset})", m5_a17),
        },
        {
            "group_id": 4,
            "pair": "bdl en->zh",
            "title": "第 4 组：跨语种 英 -> 中（bdl 男声, en -> zh）",
            "prompt": bdl_txt,
            "ref_label": "真实参考音频（bdl 英语）",
            "ref_uri": _wav_to_data_uri(bdl_enr[0]),
            "c0_label": "英语声码器上限参考 C0（音质上限对照）",
            "c0_uri": c0_bdl_uri,
            "cand_m4": ("M4 P3c 基线", m4_bdl),
            "cand_m5": (f"M5 ({m5_preset})", m5_bdl),
        },
        {
            "group_id": 5,
            "pair": "sparkle zh->ja",
            "title": "第 5 组：跨语种 中 -> 日（Sparkle, zh -> ja）",
            "prompt": sp_ja_txt,
            "ref_label": "真实参考音频（Sparkle 中文）",
            "ref_uri": _wav_to_data_uri(sp_ja_enr[0]),
            "c0_label": "中文声码器上限参考 C0",
            "c0_uri": c0_sp_uri,
            "cand_m4": ("M4 P3c 基线", m4_sp_ja),
            "cand_m5": (f"M5 ({m5_preset})", m5_sp_ja),
        },
        {
            "group_id": 6,
            "pair": "sparkle zh->ko",
            "title": "第 6 组：跨语种 中 -> 韩（Sparkle, zh -> ko）",
            "prompt": sp_ko_txt,
            "ref_label": "真实参考音频（Sparkle 中文）",
            "ref_uri": _wav_to_data_uri(sp_ko_enr[0]),
            "c0_label": "中文声码器上限参考 C0",
            "c0_uri": c0_sp_uri,
            "cand_m4": ("M4 P4b+P3c 基线", m4_sp_ko),
            "cand_m5": (f"M5 ({m5_preset} + 更新 KO 声库)", m5_sp_ko),
        },
    ]

    rng = random.Random(seed)
    cards_html: list[str] = []
    blind_key: dict[str, Any] = {"seed": seed, "m5_preset": m5_preset, "groups": []}

    for g in raw_groups:
        swap = rng.choice([False, True])
        if swap:
            tag_a, label_a, path_a = "m5", *g["cand_m5"]
            tag_b, label_b, path_b = "m4", *g["cand_m4"]
        else:
            tag_a, label_a, path_a = "m4", *g["cand_m4"]
            tag_b, label_b, path_b = "m5", *g["cand_m5"]

        uri_a = _wav_to_data_uri(path_a)
        uri_b = _wav_to_data_uri(path_b)
        gid = g["group_id"]

        ref_cells: list[str] = []
        if g["ref_uri"] is not None:
            ref_cells.append(
                f"""
            <div class="ref-box">
              <div class="tag">{html.escape(g["ref_label"])}</div>
              <audio controls preload="none" src="{g["ref_uri"]}"></audio>
            </div>"""
            )
        if g["c0_uri"] is not None:
            ref_cells.append(
                f"""
            <div class="ref-box c0">
              <div class="tag">{html.escape(g["c0_label"])}</div>
              <audio controls preload="none" src="{g["c0_uri"]}"></audio>
            </div>"""
            )
        ref_grid = f'<div class="ref-grid">{"".join(ref_cells)}</div>' if ref_cells else ""

        cards_html.append(
            f"""
        <section class="card" data-group="{gid}">
          <h2>{html.escape(g["title"])}</h2>
          <p class="prompt">合成文本：{html.escape(g["prompt"])}</p>
          {ref_grid}
          <div class="ab-grid">
            <div class="slot">
              <div class="tag">盲测样本 A</div>
              <audio controls preload="none" src="{uri_a}"></audio>
            </div>
            <div class="slot">
              <div class="tag">盲测样本 B</div>
              <audio controls preload="none" src="{uri_b}"></audio>
            </div>
          </div>
          <div class="vote-row">
            <label><input type="radio" name="g{gid}" value="A"> 选 A</label>
            <label><input type="radio" name="g{gid}" value="B"> 选 B</label>
            <label><input type="radio" name="g{gid}" value="TIE"> 平局 / 难分</label>
            <label><input type="radio" name="g{gid}" value="NONE"> 都不行</label>
          </div>
        </section>
        """
        )

        blind_key["groups"].append(
            {
                "group": gid,
                "pair": g["pair"],
                "prompt": g["prompt"],
                "A": {"system": tag_a, "label": label_a, "wav": str(path_a)},
                "B": {"system": tag_b, "label": label_b, "wav": str(path_b)},
            }
        )

    n_groups = len(raw_groups)
    doc = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>PyBot-TTS M5 跨语种清晰度与音色盲测 (voice-cue-14-m5-xling)</title>
  <style>
    :root {{ color-scheme: dark; }}
    body {{
      font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
      max-width: 920px; margin: 28px auto; padding: 0 18px 48px;
      background: #0f1218; color: #e6ebf5; line-height: 1.55;
    }}
    h1 {{ font-size: 1.45rem; margin-bottom: 6px; }}
    .sub {{ color: #9aa7bd; font-size: 0.92rem; margin-bottom: 22px; }}
    .card {{
      background: #171c26; border: 1px solid #273042; border-radius: 10px;
      padding: 16px 18px; margin-bottom: 16px;
    }}
    .card h2 {{ font-size: 1.06rem; margin: 0 0 8px; color: #b7cff8; }}
    .prompt {{ background: #10141c; border-radius: 6px; padding: 8px 12px; margin: 0 0 12px; }}
    .ref-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 12px; }}
    .ref-box {{ padding: 8px 10px; background: #121822; border-left: 3px solid #4c7dff; border-radius: 4px; }}
    .ref-box.c0 {{ border-left-color: #36c28e; }}
    .ab-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
    .slot {{ background: #121720; padding: 10px; border-radius: 8px; border: 1px solid #242d3d; }}
    .tag {{ font-size: 0.84rem; color: #9eb0cc; margin-bottom: 6px; }}
    audio {{ width: 100%; }}
    .vote-row {{ display: flex; flex-wrap: wrap; gap: 18px; margin-top: 12px; font-size: 0.92rem; }}
    .actions {{ margin-top: 18px; display: flex; gap: 12px; align-items: center; }}
    button {{
      background: #2f6bff; color: #fff; border: 0; border-radius: 8px;
      padding: 9px 16px; font-size: 0.92rem; cursor: pointer;
    }}
    button.sec {{ background: #263145; }}
    pre {{ background: #0b0e14; border: 1px solid #252e3e; border-radius: 8px; padding: 12px; overflow: auto; display: none; }}
  </style>
</head>
<body>
  <h1>PyBot-TTS M5 跨语种清晰度与原生音色盲测（M5 vs M4 基线）</h1>
  <div class="sub">所有音频已做 -20 dBFS 响度对齐并随机打乱 A/B 顺序（本页面不含答案）。请重点对比发音清晰度、音色相似度与自然度。</div>
  {"".join(cards_html)}
  <div class="actions">
    <button onclick="collectVotes()">汇总盲测选择</button>
    <button class="sec" onclick="copyVotes()">复制到剪贴板</button>
    <span id="copy-msg" style="color:#8be28b;font-size:0.88rem;"></span>
  </div>
  <pre id="vote-out"></pre>
  <script>
    function buildReport() {{
      const lines = [];
      for (let i = 1; i <= {n_groups}; i++) {{
        const sel = document.querySelector(`input[name="g${{i}}"]:checked`);
        lines.push(`第${{i}}组: ${{sel ? sel.value : "未选"}}`);
      }}
      return lines.join("\\n");
    }}
    function collectVotes() {{
      const out = document.getElementById("vote-out");
      out.textContent = buildReport();
      out.style.display = "block";
    }}
    function copyVotes() {{
      const txt = buildReport();
      collectVotes();
      if (navigator.clipboard) {{
        navigator.clipboard.writeText(txt).then(() => {{
          document.getElementById("copy-msg").textContent = "已复制";
        }});
      }}
    }}
  </script>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(doc, encoding="utf-8")

    key_path = m5_dir / "blind_key.json"
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.write_text(json.dumps(blind_key, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[build_voice_cue_14_m5] Wrote {out_html} ({out_html.stat().st_size:,} B) & {key_path}")
    return out_html


def main() -> None:
    ap = argparse.ArgumentParser(description="Build blind A/B page for M5 cross-lingual clarity evaluation")
    ap.add_argument("--out-html", type=Path, default=OUT_HTML)
    ap.add_argument("--m5-dir", type=Path, default=M5_DIR)
    ap.add_argument("--m5-preset", type=str, default="p3c", choices=("p3c", "m5_gmm_ot_hiatus", "m5_manner_gated"))
    ap.add_argument("--force-synth", action="store_true", help="Re-synthesize M5 WAVs even if already cached")
    ap.add_argument("--seed", type=int, default=20261203)
    args = ap.parse_args()
    build_html(
        out_html=args.out_html,
        m5_dir=args.m5_dir,
        m5_preset=args.m5_preset,
        force_synth=args.force_synth,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
