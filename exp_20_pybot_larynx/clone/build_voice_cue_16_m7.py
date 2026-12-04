#!/usr/bin/env python3
"""Generate standalone no-spoiler blind A/B page `docs/voice-cue-16-m7-imitation.html` (-20 dBFS).

Compares M6 (`base_policy="auto"`, `habit_strength=0.0`) vs M7 (`base_policy="auto"`,
`habit_strength=0.35`) across 6 expressive / cross-lingual / ARCTIC samples:
  1. `sparkle zh->en`
  2. `sparkle zh->ja`
  3. `ascend_17 zh->zh`
  4. `ascend_2 zh->en`
  5. `bdl en->en`
  6. `rms en->zh`

Reads cached M6/M7 WAVs under `samples/m6_multibase/` and `samples/m7_imitation/` when
present, synthesizing any missing pair cleanly on demand, and saves the blind answer key
strictly outside HTML to `exp_20_pybot_larynx/samples/m7_imitation/blind_key.json`.
"""
from __future__ import annotations

import argparse
import base64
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
from exp_20_pybot_larynx.clone.profile import extract_clone_profile  # noqa: E402
from exp_20_pybot_larynx.clone.render_bilingual_id import render_c0  # noqa: E402
from exp_20_pybot_larynx.clone.xling_profile import DEFAULT_XLING_CLONE_CONFIG  # noqa: E402
from exp_20_pybot_larynx.multilingual.renderer import (  # noqa: E402
    DEFAULT_SEAM_PARAMS,
    register_default_frontends,
    synthesize_multilingual_native,
)

XLING_EVAL_JSON = REPO_ROOT / "exp_20_pybot_larynx" / "eval_sets" / "xling_v1.json"
JA_EVAL_JSON = REPO_ROOT / "exp_20_pybot_larynx" / "eval_sets" / "ja_v1.json"

P0_DIR = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "p0_baseline"
M6_DIR = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "m6_multibase"
M7_DIR = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "m7_imitation"
OUT_HTML = REPO_ROOT / "docs" / "voice-cue-16-m7-imitation.html"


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


def _find_cached(candidates: list[Path]) -> Path | None:
    for p in candidates:
        if p.is_file():
            return p
    return None


def _render_or_load(
    out_path: Path,
    *,
    cached_candidates: list[Path] | None = None,
    text: str,
    enroll_wavs: list[Path],
    enroll_lang: str,
    habit_strength: float,
    seed: int = 2026,
    force_synth: bool = False,
) -> Path:
    if not force_synth:
        if out_path.is_file():
            return out_path
        if cached_candidates:
            hit = _find_cached(cached_candidates)
            if hit is not None:
                return hit

    register_default_frontends()
    waves = [_read_24k(p) for p in enroll_wavs]
    tgt_prof = extract_clone_profile(waves, name=out_path.stem, profile_id=out_path.stem, orig_sr_hint=SR)
    wav, _, _ = synthesize_multilingual_native(
        text,
        seam_params=DEFAULT_SEAM_PARAMS,
        target_profile=tgt_prof,
        clone_strength=0.90,
        xling_clone=True,
        target_enroll_lang=enroll_lang,
        xling_cfg=DEFAULT_XLING_CLONE_CONFIG,
        base_policy="auto",
        habit_strength=float(habit_strength),
        seed=seed,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), np.asarray(wav, dtype=np.float32), SR, subtype="PCM_16")
    return out_path


def _c0_uri(cached_candidates: list[Path], fallback_ref: Path, seed: int = 2026) -> str:
    hit = _find_cached(cached_candidates)
    if hit is not None:
        return _wav_to_data_uri(hit)
    return _arr_to_data_uri(render_c0(_read_24k(fallback_ref), seed=seed), sr=SR)


def build_html(
    *,
    out_html: Path = OUT_HTML,
    m7_dir: Path = M7_DIR,
    m6_dir: Path = M6_DIR,
    habit_strength: float = 0.35,
    force_synth: bool = False,
    seed: int = 20261205,
) -> Path:
    """Assemble blind A/B comparison page `docs/voice-cue-16-m7-imitation.html` & `blind_key.json`."""
    xling_eval = json.loads(XLING_EVAL_JSON.read_text(encoding="utf-8"))
    ja_eval = json.loads(JA_EVAL_JSON.read_text(encoding="utf-8"))

    wav_root = m7_dir / "voice_cue_wavs"

    # 1. Expressive female sparkle: zh -> en
    sp = xling_eval["targets"]["sparkle"]
    sp_enr = [_resolve(x["wav"]) for x in sp["refs_zh"]]
    sp_en_item = next(
        (x for x in sp["synth_texts_en"] if x["id"] == "fixed_en_00"),
        sp["synth_texts_en"][0],
    )
    sp_en_id = str(sp_en_item["id"])
    sp_en_txt = str(sp_en_item["text"])
    m6_sp_en = _render_or_load(
        wav_root / "m6_hs0" / f"sparkle_en_{sp_en_id}.wav",
        cached_candidates=[m6_dir / "p3" / "wavs" / "xling" / "sparkle" / f"en_{sp_en_id}.wav"],
        text=sp_en_txt,
        enroll_wavs=sp_enr,
        enroll_lang="zh",
        habit_strength=0.0,
        seed=2026,
        force_synth=force_synth,
    )
    m7_sp_en = _render_or_load(
        wav_root / "m7_hs35" / f"sparkle_en_{sp_en_id}.wav",
        cached_candidates=[m7_dir / "p3" / "wavs" / "xling" / "sparkle" / f"en_{sp_en_id}.wav"],
        text=sp_en_txt,
        enroll_wavs=sp_enr,
        enroll_lang="zh",
        habit_strength=habit_strength,
        seed=2026,
        force_synth=force_synth,
    )

    # 2. Expressive female sparkle: zh -> ja
    sp_ja = ja_eval["xling_zh_to_ja"]
    sp_ja_enr = [_resolve(x["wav"]) for x in sp_ja["enroll_wavs"]]
    sp_ja_txt = str(sp_ja["texts_ja"][0])
    m6_sp_ja = _render_or_load(
        wav_root / "m6_hs0" / "sparkle_ja_00.wav",
        cached_candidates=[
            m6_dir / "p3" / "wavs" / "ja" / "sparkle" / "ja_00.wav",
            m6_dir / "ja" / "sparkle" / "ja_00.wav",
        ],
        text=f"[ja]{sp_ja_txt}[/ja]",
        enroll_wavs=sp_ja_enr,
        enroll_lang="zh",
        habit_strength=0.0,
        seed=2026,
        force_synth=force_synth,
    )
    m7_sp_ja = _render_or_load(
        wav_root / "m7_hs35" / "sparkle_ja_00.wav",
        cached_candidates=[
            m7_dir / "p3" / "wavs" / "ja" / "sparkle" / "ja_00.wav",
            m7_dir / "ja" / "sparkle" / "ja_00.wav",
        ],
        text=f"[ja]{sp_ja_txt}[/ja]",
        enroll_wavs=sp_ja_enr,
        enroll_lang="zh",
        habit_strength=habit_strength,
        seed=2026,
        force_synth=force_synth,
    )

    # 3. Female ascend_17: zh -> zh
    a17 = xling_eval["targets"]["ascend_17"]
    a17_enr = [_resolve(x["wav"]) for x in a17["enroll_zh"]]
    a17_zh_item = a17["synth_texts_zh"][0]
    a17_zh_id = str(a17_zh_item["id"])
    a17_zh_txt = str(a17_zh_item["text"])
    m6_a17 = _render_or_load(
        wav_root / "m6_hs0" / f"ascend_17_zh_{a17_zh_id}.wav",
        cached_candidates=[m6_dir / "p3" / "wavs" / "xling" / "ascend_17" / f"zh_{a17_zh_id}.wav"],
        text=a17_zh_txt,
        enroll_wavs=a17_enr,
        enroll_lang="zh",
        habit_strength=0.0,
        seed=2026,
        force_synth=force_synth,
    )
    m7_a17 = _render_or_load(
        wav_root / "m7_hs35" / f"ascend_17_zh_{a17_zh_id}.wav",
        cached_candidates=[m7_dir / "p3" / "wavs" / "xling" / "ascend_17" / f"zh_{a17_zh_id}.wav"],
        text=a17_zh_txt,
        enroll_wavs=a17_enr,
        enroll_lang="zh",
        habit_strength=habit_strength,
        seed=2026,
        force_synth=force_synth,
    )

    # 4. Male ascend_2: zh -> en
    a2 = xling_eval["targets"]["ascend_2"]
    a2_enr = [_resolve(x["wav"]) for x in a2["enroll_zh"]]
    a2_item = next(
        (x for x in a2["synth_texts_en"] if x["id"] == "train_02204"),
        next((x for x in a2["synth_texts_en"] if len(str(x["text"])) >= 20), a2["synth_texts_en"][0]),
    )
    a2_id = str(a2_item["id"])
    a2_txt = str(a2_item["text"])
    m6_a2 = _render_or_load(
        wav_root / "m6_hs0" / f"ascend_2_en_{a2_id}.wav",
        cached_candidates=[m6_dir / "p3" / "wavs" / "xling" / "ascend_2" / f"en_{a2_id}.wav"],
        text=a2_txt,
        enroll_wavs=a2_enr,
        enroll_lang="zh",
        habit_strength=0.0,
        seed=2026,
        force_synth=force_synth,
    )
    m7_a2 = _render_or_load(
        wav_root / "m7_hs35" / f"ascend_2_en_{a2_id}.wav",
        cached_candidates=[m7_dir / "p3" / "wavs" / "xling" / "ascend_2" / f"en_{a2_id}.wav"],
        text=a2_txt,
        enroll_wavs=a2_enr,
        enroll_lang="zh",
        habit_strength=habit_strength,
        seed=2026,
        force_synth=force_synth,
    )

    # 5. Male ARCTIC bdl: en -> en
    bdl = xling_eval["targets"]["bdl"]
    bdl_enr = [_resolve(x["wav"]) for x in bdl["enroll_en"]]
    bdl_item = bdl["synth_texts_en"][0]
    bdl_id = str(bdl_item["id"])
    bdl_txt = str(bdl_item["text"])
    m6_bdl = _render_or_load(
        wav_root / "m6_hs0" / f"bdl_en_{bdl_id}.wav",
        cached_candidates=[m6_dir / "p3" / "wavs" / "xling" / "bdl" / f"en_{bdl_id}.wav"],
        text=bdl_txt,
        enroll_wavs=bdl_enr,
        enroll_lang="en",
        habit_strength=0.0,
        seed=2026,
        force_synth=force_synth,
    )
    m7_bdl = _render_or_load(
        wav_root / "m7_hs35" / f"bdl_en_{bdl_id}.wav",
        cached_candidates=[m7_dir / "p3" / "wavs" / "xling" / "bdl" / f"en_{bdl_id}.wav"],
        text=bdl_txt,
        enroll_wavs=bdl_enr,
        enroll_lang="en",
        habit_strength=habit_strength,
        seed=2026,
        force_synth=force_synth,
    )

    # 6. Male ARCTIC rms: en -> zh
    rms = xling_eval["targets"]["rms"]
    rms_enr = [_resolve(x["wav"]) for x in rms["enroll_en"]]
    rms_zh_item = next(
        (x for x in rms["synth_texts_zh"] if x["id"] == "fixed_zh_00"),
        rms["synth_texts_zh"][0],
    )
    rms_zh_id = str(rms_zh_item["id"])
    rms_zh_txt = str(rms_zh_item["text"])
    m6_rms = _render_or_load(
        wav_root / "m6_hs0" / f"rms_zh_{rms_zh_id}.wav",
        cached_candidates=[m6_dir / "p3" / "wavs" / "xling" / "rms" / f"zh_{rms_zh_id}.wav"],
        text=rms_zh_txt,
        enroll_wavs=rms_enr,
        enroll_lang="en",
        habit_strength=0.0,
        seed=2026,
        force_synth=force_synth,
    )
    m7_rms = _render_or_load(
        wav_root / "m7_hs35" / f"rms_zh_{rms_zh_id}.wav",
        cached_candidates=[m7_dir / "p3" / "wavs" / "xling" / "rms" / f"zh_{rms_zh_id}.wav"],
        text=rms_zh_txt,
        enroll_wavs=rms_enr,
        enroll_lang="en",
        habit_strength=habit_strength,
        seed=2026,
        force_synth=force_synth,
    )

    raw_groups: list[dict[str, Any]] = [
        {
            "group_id": 1,
            "pair": "sparkle zh->en",
            "title": "第 1 组：表现力女声 跨语种 中 -> 英（sparkle, zh -> en）",
            "prompt": sp_en_txt,
            "ref_label": "真实参考音频（sparkle 中文）",
            "ref_uri": _wav_to_data_uri(sp_enr[0]),
            "c0_label": "声码器上限参考 C0（TrueHarmEnv 再合成）",
            "c0_uri": _c0_uri([], sp_enr[0]),
            "cand_m6": ("M6 基线 (habit_strength=0.0)", m6_sp_en),
            "cand_m7": (f"M7 说话习惯模仿 (habit_strength={habit_strength:.2f})", m7_sp_en),
        },
        {
            "group_id": 2,
            "pair": "sparkle zh->ja",
            "title": "第 2 组：表现力女声 跨语种 中 -> 日（sparkle, zh -> ja）",
            "prompt": sp_ja_txt,
            "ref_label": "真实参考音频（sparkle 中文）",
            "ref_uri": _wav_to_data_uri(sp_ja_enr[0]),
            "c0_label": "声码器上限参考 C0（TrueHarmEnv 再合成）",
            "c0_uri": _c0_uri([], sp_ja_enr[0]),
            "cand_m6": ("M6 基线 (habit_strength=0.0)", m6_sp_ja),
            "cand_m7": (f"M7 说话习惯模仿 (habit_strength={habit_strength:.2f})", m7_sp_ja),
        },
        {
            "group_id": 3,
            "pair": "ascend_17 zh->zh",
            "title": "第 3 组：女声 同语种 中 -> 中（ascend_17, zh -> zh）",
            "prompt": a17_zh_txt,
            "ref_label": "真实参考音频（ascend_17 中文）",
            "ref_uri": _wav_to_data_uri(a17_enr[0]),
            "c0_label": "声码器上限参考 C0（TrueHarmEnv 再合成）",
            "c0_uri": _c0_uri([P0_DIR / "wavs" / "c0" / "ascend_17" / f"zh_{a17_zh_id}.wav"], a17_enr[0]),
            "cand_m6": ("M6 基线 (habit_strength=0.0)", m6_a17),
            "cand_m7": (f"M7 说话习惯模仿 (habit_strength={habit_strength:.2f})", m7_a17),
        },
        {
            "group_id": 4,
            "pair": "ascend_2 zh->en",
            "title": "第 4 组：男声 跨语种 中 -> 英（ascend_2, zh -> en）",
            "prompt": a2_txt,
            "ref_label": "真实参考音频（ascend_2 中文）",
            "ref_uri": _wav_to_data_uri(a2_enr[0]),
            "c0_label": "声码器上限参考 C0（TrueHarmEnv 再合成）",
            "c0_uri": _c0_uri([P0_DIR / "wavs" / "c0" / "ascend_2" / "zh_train_00030.wav"], a2_enr[0]),
            "cand_m6": ("M6 基线 (habit_strength=0.0)", m6_a2),
            "cand_m7": (f"M7 说话习惯模仿 (habit_strength={habit_strength:.2f})", m7_a2),
        },
        {
            "group_id": 5,
            "pair": "bdl en->en",
            "title": "第 5 组：ARCTIC 男声 同语种 英 -> 英（bdl, en -> en）",
            "prompt": bdl_txt,
            "ref_label": "真实参考音频（bdl 英语）",
            "ref_uri": _wav_to_data_uri(bdl_enr[0]),
            "c0_label": "声码器上限参考 C0（TrueHarmEnv 再合成）",
            "c0_uri": _c0_uri([P0_DIR / "wavs" / "c0" / "bdl" / f"en_{bdl_id}.wav"], bdl_enr[0]),
            "cand_m6": ("M6 基线 (habit_strength=0.0)", m6_bdl),
            "cand_m7": (f"M7 说话习惯模仿 (habit_strength={habit_strength:.2f})", m7_bdl),
        },
        {
            "group_id": 6,
            "pair": "rms en->zh",
            "title": "第 6 组：ARCTIC 男声 跨语种 英 -> 中（rms, en -> zh）",
            "prompt": rms_zh_txt,
            "ref_label": "真实参考音频（rms 英语）",
            "ref_uri": _wav_to_data_uri(rms_enr[0]),
            "c0_label": "声码器上限参考 C0（TrueHarmEnv 再合成）",
            "c0_uri": _c0_uri([P0_DIR / "wavs" / "c0" / "rms" / "en_rms_0013.wav"], rms_enr[0]),
            "cand_m6": ("M6 基线 (habit_strength=0.0)", m6_rms),
            "cand_m7": (f"M7 说话习惯模仿 (habit_strength={habit_strength:.2f})", m7_rms),
        },
    ]

    rng = random.Random(seed)
    cards_html: list[str] = []
    blind_key: dict[str, Any] = {"seed": seed, "habit_strength": habit_strength, "groups": []}

    for g in raw_groups:
        swap = rng.choice([False, True])
        if swap:
            tag_a, label_a, path_a = "m7_imitation", *g["cand_m7"]
            tag_b, label_b, path_b = "m6_auto", *g["cand_m6"]
        else:
            tag_a, label_a, path_a = "m6_auto", *g["cand_m6"]
            tag_b, label_b, path_b = "m7_imitation", *g["cand_m7"]

        uri_a = _wav_to_data_uri(path_a)
        uri_b = _wav_to_data_uri(path_b)
        gid = g["group_id"]

        cards_html.append(
            f"""
        <section class="card" data-group="{gid}">
          <h2>{html.escape(g["title"])}</h2>
          <p class="prompt">合成文本：{html.escape(g["prompt"])}</p>
          <div class="ref-grid">
            <div class="ref-box">
              <div class="tag">{html.escape(g["ref_label"])}</div>
              <audio controls preload="none" src="{g["ref_uri"]}"></audio>
            </div>
            <div class="ref-box c0">
              <div class="tag">{html.escape(g["c0_label"])}</div>
              <audio controls preload="none" src="{g["c0_uri"]}"></audio>
            </div>
          </div>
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
  <title>PyBot-TTS M7 说话习惯迁移盲测 (voice-cue-16-m7-imitation)</title>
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
  <h1>PyBot-TTS M7 零样本说话习惯迁移盲测（M7 vs M6 auto 基线）</h1>
  <div class="sub">所有音频已做 -20 dBFS 响度对齐并随机打乱 A/B 顺序（本页面不含答案）。覆盖表现力女声、跨语种与 ARCTIC 说话人共 6 组对照。</div>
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

    key_path = m7_dir / "blind_key.json"
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.write_text(json.dumps(blind_key, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[build_voice_cue_16_m7] Wrote {out_html} ({out_html.stat().st_size:,} B) & {key_path}")
    return out_html


def main() -> None:
    ap = argparse.ArgumentParser(description="Build blind A/B listening page for M7 speaking habit imitation")
    ap.add_argument("--out-html", type=Path, default=OUT_HTML)
    ap.add_argument("--m7-dir", type=Path, default=M7_DIR)
    ap.add_argument("--m6-dir", type=Path, default=M6_DIR)
    ap.add_argument("--habit-strength", type=float, default=0.35)
    ap.add_argument("--force-synth", action="store_true", help="Re-synthesize WAVs even if already cached")
    ap.add_argument("--seed", type=int, default=20261205)
    args = ap.parse_args()
    build_html(
        out_html=args.out_html,
        m7_dir=args.m7_dir,
        m6_dir=args.m6_dir,
        habit_strength=args.habit_strength,
        force_synth=args.force_synth,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
