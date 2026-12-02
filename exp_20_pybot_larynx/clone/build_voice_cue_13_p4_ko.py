#!/usr/bin/env python3
"""Generate standalone no-spoiler blind A/B listening page `docs/voice-cue-13-p4-ko.html` (-20 dBFS)."""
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

KO_EVAL_JSON = REPO_ROOT / "exp_20_pybot_larynx" / "eval_sets" / "ko_v1.json"
P4A_DIR = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "p4a_ko"
P4B_DIR = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "p4b_ko"
OUT_HTML = REPO_ROOT / "docs" / "voice-cue-13-p4-ko.html"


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


def _wav_to_data_uri(path: Path, target_dbfs: float = -20.0) -> str:
    x, sr = sf.read(str(path), dtype="float64")
    x_norm, sr_out = _normalize_wav_dbfs(x, int(sr), target_dbfs=target_dbfs)
    buf = io.BytesIO()
    sf.write(buf, np.asarray(x_norm, dtype=np.float32), sr_out, format="WAV", subtype="PCM_16")
    return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def build_html(
    *,
    eval_json: Path = KO_EVAL_JSON,
    p4a_dir: Path = P4A_DIR,
    p4b_dir: Path = P4B_DIR,
    out_html: Path = OUT_HTML,
    seed: int = 20261202,
) -> Path:
    ko_doc = json.loads(eval_json.read_text(encoding="utf-8"))
    kss_it = ko_doc["kss_heldout"][2]
    kss_id = str(kss_it["id"])
    kss_txt = str(kss_it["text"])
    kss_ref = _resolve(kss_it["ref_wav"])

    seam_idx = 8
    seam_txt = str(ko_doc["sf_ko_seam"]["texts_zh_ko"][seam_idx])

    sp_idx = 3
    sp_txt = str(ko_doc["xling_zh_to_ko"]["texts_ko"][sp_idx])
    sp_ref = _resolve(ko_doc["xling_zh_to_ko"]["enroll_wavs"][0]["wav"])

    females = [k for k, v in ko_doc["multi_ko_targets"].items() if v.get("gender") == "female"]
    males = [k for k, v in ko_doc["multi_ko_targets"].items() if v.get("gender") == "male"]
    f_spk = females[0] if females else list(ko_doc["multi_ko_targets"].keys())[0]
    m_spk = males[0] if males else list(ko_doc["multi_ko_targets"].keys())[-1]

    f_info = ko_doc["multi_ko_targets"][f_spk]
    f_sent = f_info["test_sentences"][3]
    f_sid, f_txt = str(f_sent["id"]), str(f_sent["text"])
    f_ref = _resolve(f_info["enroll_wavs"][0]["wav"])

    m_info = ko_doc["multi_ko_targets"][m_spk]
    m_sent = m_info["test_sentences"][4]
    m_sid, m_txt = str(m_sent["id"]), str(m_sent["text"])
    m_ref = _resolve(m_info["enroll_wavs"][0]["wav"])

    raw_groups: list[dict[str, Any]] = [
        {
            "group_id": 1,
            "pair": f"sf_kss {kss_id}",
            "title": "第 1 组：SF 底座说韩语发音对比（韩语文本对照）",
            "prompt": kss_txt,
            "ref_label": "KSS 真人参考（仅作韩语发音对照）",
            "ref_uri": _wav_to_data_uri(kss_ref),
            "c0_label": None,
            "c0_uri": None,
            "cand_left": ("P4a (零韩语音素 IPA 回退)", p4a_dir / "sf_kss_50" / f"{kss_id}.wav"),
            "cand_right": ("P4b (Stage 15 KSS 声库)", p4b_dir / "sf_kss_50" / f"{kss_id}.wav"),
        },
        {
            "group_id": 2,
            "pair": f"sf_ko_seam seam_{seam_idx:02d}",
            "title": "第 2 组：中韩混排切换衔接对比",
            "prompt": seam_txt,
            "ref_label": None,
            "ref_uri": None,
            "c0_label": None,
            "c0_uri": None,
            "cand_left": ("P4a (零韩语音素)", p4a_dir / "sf_ko_seam" / f"seam_{seam_idx:02d}.wav"),
            "cand_right": ("P4b (Stage 15 韩语声库 + Seam 桥接)", p4b_dir / "sf_ko_seam" / f"seam_{seam_idx:02d}.wav"),
        },
        {
            "group_id": 3,
            "pair": f"sparkle zh->ko xko_{sp_idx:02d}",
            "title": "第 3 组：跨语种 中 -> 韩（花火 Sparkle, zh -> ko）",
            "prompt": sp_txt,
            "ref_label": "真实参考音频（Sparkle 中文）",
            "ref_uri": _wav_to_data_uri(sp_ref),
            "c0_label": "中文声码器上限参考 C0（Sparkle TrueHarmEnv 再合成）",
            "c0_uri": _wav_to_data_uri(p4b_dir / "c0" / "sparkle" / "c0_00.wav"),
            "cand_left": ("SF 底座韩语（未克隆对照）", p4b_dir / "sparkle_base" / f"xko_{sp_idx:02d}.wav"),
            "cand_right": ("Sparkle 跨语种克隆说韩语（P4b + P3c）", p4b_dir / "sparkle_clone" / f"xko_{sp_idx:02d}.wav"),
        },
        {
            "group_id": 4,
            "pair": f"zeroth_{f_spk} female ko->ko {f_sid}",
            "title": f"第 4 组：韩 -> 韩女声克隆对比（Zeroth {f_spk}, ko -> ko）",
            "prompt": f_txt,
            "ref_label": f"真实参考音频（Zeroth 女声 {f_spk}）",
            "ref_uri": _wav_to_data_uri(f_ref),
            "c0_label": None,
            "c0_uri": None,
            "cand_left": ("SF 底座韩语基线", p4b_dir / "multi_ko_base" / f"{f_sid}.wav"),
            "cand_right": ("Zeroth 女声克隆说韩语（P4b + P3c）", p4b_dir / "multi_ko_clone" / f_spk / f"{f_sid}.wav"),
        },
        {
            "group_id": 5,
            "pair": f"zeroth_{m_spk} male ko->ko {m_sid}",
            "title": f"第 5 组：韩 -> 韩男声克隆对比（Zeroth {m_spk}, ko -> ko + C0 上限对照）",
            "prompt": m_txt,
            "ref_label": f"真实参考音频（Zeroth 男声 {m_spk}）",
            "ref_uri": _wav_to_data_uri(m_ref),
            "c0_label": f"声码器上限参考 C0（Zeroth 男声 {m_spk} TrueHarmEnv 再合成）",
            "c0_uri": _wav_to_data_uri(p4b_dir / "c0" / m_spk / "c0_00.wav"),
            "cand_left": ("SF 底座韩语基线", p4b_dir / "multi_ko_base" / f"{m_sid}.wav"),
            "cand_right": ("Zeroth 男声克隆说韩语（P4b + P3c）", p4b_dir / "multi_ko_clone" / m_spk / f"{m_sid}.wav"),
        },
    ]

    rng = random.Random(seed)
    cards_html: list[str] = []
    blind_key: dict[str, Any] = {"seed": seed, "groups": []}

    for g in raw_groups:
        swap = rng.choice([False, True])
        if swap:
            tag_a, label_a, path_a = "cand_b", *g["cand_right"]
            tag_b, label_b, path_b = "cand_a", *g["cand_left"]
        else:
            tag_a, label_a, path_a = "cand_a", *g["cand_left"]
            tag_b, label_b, path_b = "cand_b", *g["cand_right"]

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
            <label><input type="radio" name="g{gid}" value="A"> 选 A（发音/音色更佳）</label>
            <label><input type="radio" name="g{gid}" value="B"> 选 B（发音/音色更佳）</label>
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
  <title>PyBot-TTS P4 韩语插件盲测 (voice-cue-13-p4-ko)</title>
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
    .ref-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; margin-bottom: 12px; }}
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
  <h1>PyBot-TTS P4 韩语插件（M4）盲测</h1>
  <div class="sub">所有音频已做 -20 dBFS 响度对齐并随机打乱 A/B 顺序（本页面不含答案）。请重点对比韩语发音自然度与音色相似度。</div>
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

    key_path = p4b_dir / "blind_key.json"
    key_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.write_text(json.dumps(blind_key, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[build_voice_cue_13_p4_ko] Wrote {out_html} ({out_html.stat().st_size:,} B) & {key_path}")
    return out_html


def main() -> None:
    ap = argparse.ArgumentParser(description="Build no-spoiler blind A/B page for P4 Korean evaluation")
    ap.add_argument("--eval-json", type=Path, default=KO_EVAL_JSON)
    ap.add_argument("--p4a-dir", type=Path, default=P4A_DIR)
    ap.add_argument("--p4b-dir", type=Path, default=P4B_DIR)
    ap.add_argument("--out-html", type=Path, default=OUT_HTML)
    ap.add_argument("--seed", type=int, default=20261202)
    args = ap.parse_args()
    build_html(eval_json=args.eval_json, p4a_dir=args.p4a_dir, p4b_dir=args.p4b_dir, out_html=args.out_html, seed=args.seed)


if __name__ == "__main__":
    main()
