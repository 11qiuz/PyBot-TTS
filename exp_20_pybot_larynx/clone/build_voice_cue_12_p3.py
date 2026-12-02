#!/usr/bin/env python3
"""Generate standalone blind A/B listening page `docs/voice-cue-12-p3-ceiling.html` (-20 dBFS)."""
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
from exp_20_pybot_larynx.clone.render_bilingual_id import render_c0  # noqa: E402

XLING_EVAL_JSON = REPO_ROOT / "exp_20_pybot_larynx" / "eval_sets" / "xling_v1.json"
JA_EVAL_JSON = REPO_ROOT / "exp_20_pybot_larynx" / "eval_sets" / "ja_v1.json"
P0_DIR = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "p0_baseline"
P1_DIR = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "p1_en_debuzz"
P2_DIR = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "p2_ja"
P3_DIR = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "p3_ceiling"
OUT_HTML = REPO_ROOT / "docs" / "voice-cue-12-p3-ceiling.html"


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


def build_html(
    out_html: Path = OUT_HTML,
    p3_dir: Path = P3_DIR,
    seed: int = 20261202,
) -> Path:
    xling_eval = json.loads(XLING_EVAL_JSON.read_text(encoding="utf-8"))
    ja_eval = json.loads(JA_EVAL_JSON.read_text(encoding="utf-8"))

    m2_info = ja_eval["multi_ja_targets"]["M2"]
    m2_ref_path = _resolve(m2_info["enroll_wavs"][0]["wav"])
    m2_ref_wav, m2_ref_sr = sf.read(str(m2_ref_path), dtype="float64")
    m2_ref_24k, _ = _normalize_wav_dbfs(m2_ref_wav, int(m2_ref_sr), target_dbfs=-20.0)
    m2_c0_wav = render_c0(m2_ref_24k, seed=2026)

    a17_txt = next(x["text"] for x in xling_eval["targets"]["ascend_17"]["synth_texts_en"] if x["id"] == "test_00002")
    a2_txt = next(x["text"] for x in xling_eval["targets"]["ascend_2"]["synth_texts_en"] if x["id"] == "train_02204")
    bdl_txt = next(x["text"] for x in xling_eval["targets"]["bdl"]["synth_texts_zh"] if x["id"] == "fixed_zh_00")
    sp_txt = ja_eval["xling_zh_to_ja"]["texts_ja"][3]
    m2_txt = next(x["text"] for x in m2_info["test_sentences"] if x["id"] == "BASIC5000_4903")

    raw_groups: list[dict[str, Any]] = [
        {
            "group_id": 1,
            "pair": "ascend_17 zh->en",
            "title": "第 1 组：跨语种 中 -> 英（ascend_17 女声, zh -> en）",
            "prompt": a17_txt,
            "ref_label": "真实参考音频（ascend_17 中文）",
            "ref_uri": _wav_to_data_uri(_resolve(xling_eval["targets"]["ascend_17"]["enroll_zh"][0]["wav"])),
            "c0_label": "声码器上限参考 C0（TrueHarmEnv 分析再合成）",
            "c0_uri": _wav_to_data_uri(P0_DIR / "wavs" / "c0" / "ascend_17" / "en_test_00002.wav"),
            "cand_base": ("P1/P2b-v1 基线", P1_DIR / "wavs" / "s13_p1_xling" / "ascend_17" / "en_test_00002.wav"),
            "cand_p3": ("P3 Mel-CORAL OT 上限", p3_dir / "wavs" / "xling" / "ascend_17" / "en_test_00002.wav"),
        },
        {
            "group_id": 2,
            "pair": "ascend_2 zh->en",
            "title": "第 2 组：跨语种 中 -> 英（ascend_2 男声, zh -> en）",
            "prompt": a2_txt,
            "ref_label": "真实参考音频（ascend_2 中文）",
            "ref_uri": _wav_to_data_uri(_resolve(xling_eval["targets"]["ascend_2"]["enroll_zh"][0]["wav"])),
            "c0_label": "声码器上限参考 C0（TrueHarmEnv 分析再合成）",
            "c0_uri": _wav_to_data_uri(P0_DIR / "wavs" / "c0" / "ascend_2" / "en_train_02204.wav"),
            "cand_base": ("P1/P2b-v1 基线", P1_DIR / "wavs" / "s13_p1_xling" / "ascend_2" / "en_train_02204.wav"),
            "cand_p3": ("P3 Mel-CORAL OT 上限", p3_dir / "wavs" / "xling" / "ascend_2" / "en_train_02204.wav"),
        },
        {
            "group_id": 3,
            "pair": "bdl en->zh",
            "title": "第 3 组：跨语种 英 -> 中（bdl 男声, en -> zh）",
            "prompt": bdl_txt,
            "ref_label": "真实参考音频（bdl 英语）",
            "ref_uri": _wav_to_data_uri(_resolve(xling_eval["targets"]["bdl"]["enroll_en"][0]["wav"])),
            "c0_label": "英语声码器上限参考 C0（bdl 英语分析再合成，仅作音质上限参考）",
            "c0_uri": _wav_to_data_uri(P0_DIR / "wavs" / "c0" / "bdl" / "en_bdl_0012.wav"),
            "cand_base": ("P1/P2b-v1 基线", P1_DIR / "wavs" / "s13_p1_xling" / "bdl" / "zh_fixed_zh_00.wav"),
            "cand_p3": ("P3 Mel-CORAL OT 上限", p3_dir / "wavs" / "xling" / "bdl" / "zh_fixed_zh_00.wav"),
        },
        {
            "group_id": 4,
            "pair": "sparkle zh->ja",
            "title": "第 4 组：跨语种 中 -> 日（Sparkle, zh -> ja）",
            "prompt": sp_txt,
            "ref_label": "真实参考音频（Sparkle 中文）",
            "ref_uri": _wav_to_data_uri(_resolve(ja_eval["xling_zh_to_ja"]["enroll_wavs"][0]["wav"])),
            "c0_label": "中文声码器上限参考 C0（Sparkle 中文分析再合成）",
            "c0_uri": _wav_to_data_uri(P0_DIR / "wavs" / "c0" / "sparkle" / "zh_VO_ZH_Archive_Sparkle_1.wav"),
            "cand_base": ("P2b-v1 基线", P2_DIR / "sparkle_p2b_xling" / "xja_03.wav"),
            "cand_p3": ("P3 Mel-CORAL OT 上限", p3_dir / "wavs" / "ja" / "sparkle" / "xja_03.wav"),
        },
        {
            "group_id": 5,
            "pair": "JVNV M2 ja->ja",
            "title": "第 5 组：同语种 日 -> 日（JVNV M2 男声, ja -> ja）",
            "prompt": m2_txt,
            "ref_label": "真实参考音频（JVNV M2 日语）",
            "ref_uri": _wav_to_data_uri(m2_ref_path),
            "c0_label": "声码器上限参考 C0（JVNV M2 TrueHarmEnv 分析再合成）",
            "c0_uri": _arr_to_data_uri(m2_c0_wav, sr=SR),
            "cand_base": ("P2b-v1 基线", P2_DIR / "multi_ja_p2b_xling" / "M2" / "BASIC5000_4903.wav"),
            "cand_p3": ("P3 Mel-CORAL OT 上限", p3_dir / "wavs" / "ja" / "M2" / "BASIC5000_4903.wav"),
        },
    ]

    rng = random.Random(seed)
    cards_html: list[str] = []
    blind_key: dict[str, Any] = {"seed": seed, "groups": []}

    for g in raw_groups:
        swap = rng.choice([False, True])
        if swap:
            tag_a, label_a, path_a = "p3", *g["cand_p3"]
            tag_b, label_b, path_b = "base", *g["cand_base"]
        else:
            tag_a, label_a, path_a = "base", *g["cand_base"]
            tag_b, label_b, path_b = "p3", *g["cand_p3"]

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
            <label><input type="radio" name="g{gid}" value="A"> 选 A（音色更像参考）</label>
            <label><input type="radio" name="g{gid}" value="B"> 选 B（音色更像参考）</label>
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

    doc = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>PyBot-TTS P3 音色追上限盲测 (voice-cue-12-p3-ceiling)</title>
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
  <h1>PyBot-TTS P3 音色追上限（Mel-CORAL OT vs P1/P2b-v1 基线）盲测</h1>
  <div class="sub">所有音频已做 -20 dBFS 响度对齐并随机打乱 A/B 顺序（本页面不含答案）。请重点对比音色相似度与清晰度/自然度。</div>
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
      for (let i = 1; i <= 5; i++) {{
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

    key_path = p3_dir / "blind_key.json"
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.write_text(json.dumps(blind_key, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[build_voice_cue_12_p3] Wrote {out_html} ({out_html.stat().st_size:,} B) & {key_path}")
    return out_html


def main() -> None:
    ap = argparse.ArgumentParser(description="Build blind A/B page for P3 timbre ceiling evaluation")
    ap.add_argument("--out-html", type=Path, default=OUT_HTML)
    ap.add_argument("--p3-dir", type=Path, default=P3_DIR)
    ap.add_argument("--seed", type=int, default=20261202)
    args = ap.parse_args()
    build_html(out_html=args.out_html, p3_dir=args.p3_dir, seed=args.seed)


if __name__ == "__main__":
    main()
