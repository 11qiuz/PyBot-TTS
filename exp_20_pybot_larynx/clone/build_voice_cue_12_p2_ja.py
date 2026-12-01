#!/usr/bin/env python3
"""Generate standalone blind A/B listening page `docs/voice-cue-12-p2-ja.html` (-20 dBFS)."""
from __future__ import annotations

import argparse
import base64
import html
import io
import json
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

JA_EVAL_JSON = REPO_ROOT / "exp_20_pybot_larynx" / "eval_sets" / "ja_v1.json"
SAMPLES_DIR = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "p2_ja"
OUT_HTML = REPO_ROOT / "docs" / "voice-cue-12-p2-ja.html"


def _resolve(p: str) -> Path:
    cand = Path(p)
    return cand if cand.is_absolute() else (REPO_ROOT / cand)


def _wav_to_data_uri(path: Path, target_dbfs: float = -20.0) -> str:
    x, sr = sf.read(str(path), dtype="float64")
    if x.ndim > 1:
        x = np.mean(x, axis=1)
    rms = float(np.sqrt(np.mean(np.square(x)))) if x.size else 0.0
    if rms > 1e-6:
        cur_db = 20.0 * np.log10(rms)
        gain = 10.0 ** ((target_dbfs - cur_db) / 20.0)
        x = x * gain
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak > 0.98:
        x = x * (0.98 / peak)
    buf = io.BytesIO()
    sf.write(buf, np.asarray(x, dtype=np.float32), int(sr), format="WAV", subtype="PCM_16")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:audio/wav;base64,{b64}"


def _pick_jsut_ids(ja_eval: dict[str, Any]) -> tuple[str, str]:
    items = ja_eval["jsut_heldout"]
    id1 = str(items[2]["id"])
    id2 = str(items[min(25, len(items) - 1)]["id"])
    for it in items:
        txt = str(it["text"])
        if ("っ" in txt or "？" in txt or "き" in txt or "し" in txt) and str(it["id"]) != id1 and len(txt) >= 14:
            id2 = str(it["id"])
            break
    return id1, id2


def build_html(eval_json: Path = JA_EVAL_JSON, samples_dir: Path = SAMPLES_DIR, out_html: Path = OUT_HTML, seed: int = 2026) -> Path:
    ja_eval = json.loads(eval_json.read_text(encoding="utf-8"))
    jsut_by_id = {it["id"]: it for it in ja_eval["jsut_heldout"]}
    j1, j2 = _pick_jsut_ids(ja_eval)

    f1_info = ja_eval["multi_ja_targets"]["F1"]
    f1_sid = str(f1_info["test_sentences"][3]["id"])
    f1_txt = str(f1_info["test_sentences"][3]["text"])
    f1_ref = _resolve(f1_info["enroll_wavs"][0]["wav"])

    sp_info = ja_eval["xling_zh_to_ja"]
    sp_idx = 3
    sp_txt = str(sp_info["texts_ja"][sp_idx])
    sp_ref = _resolve(sp_info["enroll_wavs"][0]["wav"])

    seam_idx = 8
    seam_txt = str(ja_eval["sf_ja_seam"]["texts_zh_ja"][seam_idx])

    raw_groups = [
        {
            "title": "第 1 组：JSUT 留出测试（基础日语）",
            "prompt": jsut_by_id[j1]["text"],
            "ref_label": "JSUT 真人参考（仅作文本对照）",
            "ref_wav": _resolve(jsut_by_id[j1]["ref_wav"]),
            "cand_left": ("P2a (Stage 13 IPA 回退)", samples_dir / "jsut_p2a" / f"{j1}.wav"),
            "cand_right": ("P2b (Stage 14 日语声库)", samples_dir / "jsut_p2b" / f"{j1}.wav"),
        },
        {
            "title": "第 2 组：JSUT 留出测试（促音 / 元音清化）",
            "prompt": jsut_by_id[j2]["text"],
            "ref_label": "JSUT 真人参考（仅作文本对照）",
            "ref_wav": _resolve(jsut_by_id[j2]["ref_wav"]),
            "cand_left": ("P2a (Stage 13 IPA 回退)", samples_dir / "jsut_p2a" / f"{j2}.wav"),
            "cand_right": ("P2b (Stage 14 日语声库)", samples_dir / "jsut_p2b" / f"{j2}.wav"),
        },
        {
            "title": "第 3 组：JVNV 多说话人日语克隆（F1, ja -> ja）",
            "prompt": f1_txt,
            "ref_label": "目标说话人 F1 日语参考音频",
            "ref_wav": f1_ref,
            "cand_left": ("旧版直接映射 (xling_clone=False)", samples_dir / "multi_ja_c0_legacy" / "F1" / f"{f1_sid}.wav"),
            "cand_right": ("P2b 跨语种桥接 (xling_clone=True)", samples_dir / "multi_ja_p2b_xling" / "F1" / f"{f1_sid}.wav"),
        },
        {
            "title": "第 4 组：跨语种中 -> 日克隆（Sparkle, zh -> ja）",
            "prompt": sp_txt,
            "ref_label": "Sparkle 中文参考音频",
            "ref_wav": sp_ref,
            "cand_left": ("旧版直接映射 (xling_clone=False)", samples_dir / "sparkle_c0_legacy" / f"xja_{sp_idx:02d}.wav"),
            "cand_right": ("P2b 中->日桥接 (xling_clone=True)", samples_dir / "sparkle_p2b_xling" / f"xja_{sp_idx:02d}.wav"),
        },
        {
            "title": "第 5 组：中日混读句子衔接（sf_ja_seam）",
            "prompt": seam_txt,
            "ref_label": None,
            "ref_wav": None,
            "cand_left": ("P2a (Stage 13 回退)", samples_dir / "seam_p2a_s13" / f"seam_{seam_idx:02d}.wav"),
            "cand_right": ("P2b (Stage 14 声库)", samples_dir / "seam_p2b_s14" / f"seam_{seam_idx:02d}.wav"),
        },
    ]

    rng = random.Random(seed)
    cards_html: list[str] = []
    answer_rows: list[str] = []

    for g_idx, g in enumerate(raw_groups, start=1):
        swap = rng.choice([False, True])
        if swap:
            label_a, path_a = g["cand_right"]
            label_b, path_b = g["cand_left"]
        else:
            label_a, path_a = g["cand_left"]
            label_b, path_b = g["cand_right"]

        uri_a = _wav_to_data_uri(path_a)
        uri_b = _wav_to_data_uri(path_b)
        ref_block = ""
        if g["ref_wav"] is not None:
            uri_ref = _wav_to_data_uri(g["ref_wav"])
            ref_block = (
                f'<div class="ref-box"><div class="tag">{html.escape(str(g["ref_label"]))}</div>'
                f'<audio controls preload="none" src="{uri_ref}"></audio></div>'
            )

        cards_html.append(
            f"""
        <section class="card" data-group="{g_idx}">
          <h2>{html.escape(g["title"])}</h2>
          <p class="prompt">文本：{html.escape(g["prompt"])}</p>
          {ref_block}
          <div class="ab-grid">
            <div class="slot">
              <div class="tag">样本 A</div>
              <audio controls preload="none" src="{uri_a}"></audio>
            </div>
            <div class="slot">
              <div class="tag">样本 B</div>
              <audio controls preload="none" src="{uri_b}"></audio>
            </div>
          </div>
          <div class="vote-row">
            <label><input type="radio" name="g{g_idx}" value="A"> 选 A</label>
            <label><input type="radio" name="g{g_idx}" value="B"> 选 B</label>
            <label><input type="radio" name="g{g_idx}" value="TIE"> 平局 / 难分高下</label>
          </div>
        </section>
        """
        )
        answer_rows.append(f"<li>第 {g_idx} 组：A = {html.escape(label_a)} ｜ B = {html.escape(label_b)}</li>")

    doc = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>PyBot-TTS P2 日语插件与声库盲测 (voice-cue-12-p2-ja)</title>
  <style>
    :root {{ color-scheme: dark; }}
    body {{
      font-family: system-ui, -apple-system, "Segoe UI", sans-serif;
      max-width: 880px; margin: 28px auto; padding: 0 18px 48px;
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
    .ref-box {{ margin-bottom: 12px; padding: 8px 10px; background: #121822; border-left: 3px solid #4c7dff; border-radius: 4px; }}
    .ab-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }}
    .slot {{ background: #121720; padding: 10px; border-radius: 8px; border: 1px solid #242d3d; }}
    .tag {{ font-size: 0.85rem; color: #9eb0cc; margin-bottom: 6px; }}
    audio {{ width: 100%; }}
    .vote-row {{ display: flex; gap: 18px; margin-top: 12px; font-size: 0.92rem; }}
    .actions {{ margin-top: 18px; display: flex; gap: 12px; align-items: center; }}
    button {{
      background: #2f6bff; color: #fff; border: 0; border-radius: 8px;
      padding: 9px 16px; font-size: 0.92rem; cursor: pointer;
    }}
    button.sec {{ background: #263145; }}
    pre {{ background: #0b0e14; border: 1px solid #252e3e; border-radius: 8px; padding: 12px; overflow: auto; display: none; }}
    details {{ margin-top: 20px; background: #151a23; border: 1px solid #273042; border-radius: 8px; padding: 12px 16px; }}
    summary {{ cursor: pointer; color: #9eb0cc; }}
  </style>
</head>
<body>
  <h1>PyBot-TTS P2 日语插件与 Stage 14 声库盲测</h1>
  <div class="sub">所有音频已做 -20 dBFS 响度对齐并随机打乱 A/B 顺序。请戴上耳机对比自然度、重音清晰度与音色相似度。</div>
  {"".join(cards_html)}
  <div class="actions">
    <button onclick="collectVotes()">汇总盲测选择</button>
    <button class="sec" onclick="copyVotes()">复制到剪贴板</button>
    <span id="copy-msg" style="color:#8be28b;font-size:0.88rem;"></span>
  </div>
  <pre id="vote-out"></pre>
  <details>
    <summary>揭晓盲测答案对照（听完再展开）</summary>
    <ul>{"".join(answer_rows)}</ul>
  </details>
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
    print(f"[build_voice_cue_12_p2_ja] Wrote {out_html} ({out_html.stat().st_size:,} B)")
    return out_html


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-json", type=Path, default=JA_EVAL_JSON)
    ap.add_argument("--samples-dir", type=Path, default=SAMPLES_DIR)
    ap.add_argument("--out-html", type=Path, default=OUT_HTML)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    build_html(args.eval_json, args.samples_dir, args.out_html, args.seed)


if __name__ == "__main__":
    main()
