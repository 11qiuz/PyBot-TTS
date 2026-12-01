"""Generate self-contained VOICE-CUE-12 blind A/B listening page for P1 EN debuzz verification."""
from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path
import random
import sys
import wave
import zlib
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from exp_20_pybot_larynx import EXP_DIR, SR  # noqa: E402
from exp_20_pybot_larynx.clone.build_voice_cue_12_p1 import _index_by_key, _load_norm_b64, _pick_item  # noqa: E402
from exp_20_pybot_larynx.multilingual.renderer import synthesize_multilingual_native  # noqa: E402

P0_MAN = EXP_DIR / "samples" / "p0_baseline" / "manifest.json"
P1_OLD_MAN = EXP_DIR / "samples" / "p1_xling" / "manifest.json"
P1_NEW_MAN = EXP_DIR / "samples" / "p1_en_debuzz" / "manifest.json"
OUT_HTML = _REPO_ROOT / "docs" / "voice-cue-12-p1-en-debuzz.html"


def _arr_to_norm_b64(wav: np.ndarray, target_dbfs: float = -20.0) -> str:
    y = np.asarray(wav, dtype=np.float64).ravel()
    rms = float(np.sqrt(np.mean(y * y) + 1e-18))
    if rms > 1e-7:
        y = y * ((10.0 ** (target_dbfs / 20.0)) / rms)
        pk = float(np.max(np.abs(y)))
        if pk > 0.96:
            y = y * (0.96 / pk)
    pcm = np.clip(np.round(y * 32767.0), -32768, 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def build_html() -> Path:
    p0_doc = json.loads(P0_MAN.read_text(encoding="utf-8"))
    old_doc = json.loads(P1_OLD_MAN.read_text(encoding="utf-8"))
    new_doc = json.loads(P1_NEW_MAN.read_text(encoding="utf-8"))

    p0_idx = _index_by_key(p0_doc["items"])
    old_idx = _index_by_key(old_doc["items"])
    new_idx = _index_by_key(new_doc["items"])
    refs = p0_doc["references"]

    # Group 1: sf_seam_02 (p1_xling/s13_p1a vs p1_en_debuzz/s13_p1a)
    g1_key, g1_old = _pick_item(old_idx, "s13_p1a", "sf", lang="mixed", prefer_idx=2)
    g1_new = new_idx[("s13_p1a", "sf", g1_key)]

    # Group 2: Pure Stage 13 Native EN ("She left her notebook..." — fixed_en_01)
    g2_key = "fixed_en_01"
    g2_old = p0_idx[("s13_native", "sparkle", g2_key)]
    g2_txt = str(g2_old["text"])
    g2_seed = int(zlib.crc32(f"s13_native:shared:en:{g2_key}:{g2_txt}".encode("utf-8")) % 1_000_000)
    g2_new_wav, _, _ = synthesize_multilingual_native(g2_txt, seed=g2_seed, rms_target_db=-19.5)

    # Groups 3-5: ascend_17 en, ascend_2 en, sparkle en
    g3_key, g3_old = _pick_item(old_idx, "s13_p1_xling", "ascend_17", lang="en", prefer_idx=2)
    g3_new = new_idx[("s13_p1_xling", "ascend_17", g3_key)]
    g3_c0 = p0_idx.get(("c0", "ascend_17", g3_key))

    g4_key, g4_old = _pick_item(old_idx, "s13_p1_xling", "ascend_2", lang="en", prefer_idx=2)
    g4_new = new_idx[("s13_p1_xling", "ascend_2", g4_key)]
    g4_c0 = p0_idx.get(("c0", "ascend_2", g4_key))

    g5_key, g5_old = _pick_item(old_idx, "s13_p1_xling", "sparkle", lang="en", prefer_idx=1)
    g5_new = new_idx[("s13_p1_xling", "sparkle", g5_key)]

    groups: list[dict[str, Any]] = [
        {
            "title": "第 1 组：中英混读平衡度与英文电流感（SF 原声 `sf_seam_02`）",
            "desc": "修复前（`p1_xling/s13_p1a` 过响且带电流感） vs 修复后（`p1_en_debuzz/s13_p1a`）",
            "text": g1_new["text"],
            "key": f"sf ({g1_key})",
            "ref_uri": _load_norm_b64(refs["sf"][0]),
            "ref_label": "SF 原声真实双语参考（Real Ref）",
            "c0_uri": None,
            "old_uri": _load_norm_b64(g1_old["wav"]),
            "new_uri": _load_norm_b64(g1_new["wav"]),
            "old_tag": "修复前 Before (p1_xling s13_p1a)",
            "new_tag": "修复后 After (p1_en_debuzz s13_p1a)",
        },
        {
            "title": "第 2 组：纯 Stage 13 原生英语除电流音（SF 底座 `fixed_en_01`）",
            "desc": "不经任何跨语种克隆的纯英文输出，检验浊辅音空洞、F0 抖跳与 4–12kHz 脉冲电流感是否消除",
            "text": g2_txt,
            "key": f"s13_native ({g2_key})",
            "ref_uri": _load_norm_b64(refs["sf"][0]),
            "ref_label": "SF 原声参考（Real Ref）",
            "c0_uri": None,
            "old_uri": _load_norm_b64(g2_old["wav"]),
            "new_uri": _arr_to_norm_b64(g2_new_wav),
            "old_tag": "修复前 Before (p0 s13_native)",
            "new_tag": "修复后 After (debuzz s13_native)",
        },
        {
            "title": "第 3 组：跨语种克隆 zh → en（ASCEND spk_17 · 女声 `en_test_00052`）",
            "desc": "检验女声跨语种说英文在消除电流毛刺的同时是否保持音色相似度",
            "text": g3_new["text"],
            "key": f"ascend_17 ({g3_key})",
            "ref_uri": _load_norm_b64(refs["ascend_17"][0]),
            "ref_label": "目标说话人中文参考（Enroll Ref）",
            "c0_uri": _load_norm_b64(g3_c0["wav"]) if g3_c0 is not None else None,
            "old_uri": _load_norm_b64(g3_old["wav"]),
            "new_uri": _load_norm_b64(g3_new["wav"]),
            "old_tag": "修复前 Before (p1_xling)",
            "new_tag": "修复后 After (p1_en_debuzz)",
        },
        {
            "title": "第 4 组：跨语种克隆 zh → en（ASCEND spk_2 · 男声 `en_train_02214`）",
            "desc": "检验低频男声跨语种说英文是否更自然、不再有明显颗粒/电流感",
            "text": g4_new["text"],
            "key": f"ascend_2 ({g4_key})",
            "ref_uri": _load_norm_b64(refs["ascend_2"][0]),
            "ref_label": "目标男声中文参考（Enroll Ref）",
            "c0_uri": _load_norm_b64(g4_c0["wav"]) if g4_c0 is not None else None,
            "old_uri": _load_norm_b64(g4_old["wav"]),
            "new_uri": _load_norm_b64(g4_new["wav"]),
            "old_tag": "修复前 Before (p1_xling)",
            "new_tag": "修复后 After (p1_en_debuzz)",
        },
        {
            "title": "第 5 组：跨语种克隆 zh → en（花火 Sparkle · 角色音色 `en_fixed_en_01`）",
            "desc": "检验角色高音色英文长句是否顺滑、无电音跳变",
            "text": g5_new["text"],
            "key": f"sparkle ({g5_key})",
            "ref_uri": _load_norm_b64(refs["sparkle"][0]),
            "ref_label": "目标角色中文参考（Enroll Ref）",
            "c0_uri": None,
            "old_uri": _load_norm_b64(g5_old["wav"]),
            "new_uri": _load_norm_b64(g5_new["wav"]),
            "old_tag": "修复前 Before (p1_xling)",
            "new_tag": "修复后 After (p1_en_debuzz)",
        },
    ]

    rng = random.Random(20261202)
    cards_html: list[str] = []
    answer_rows: list[str] = []

    for g_idx, g in enumerate(groups, start=1):
        new_is_a = rng.random() < 0.5
        a_uri = g["new_uri"] if new_is_a else g["old_uri"]
        b_uri = g["old_uri"] if new_is_a else g["new_uri"]
        a_tag = g["new_tag"] if new_is_a else g["old_tag"]
        b_tag = g["old_tag"] if new_is_a else g["new_tag"]

        c0_block = ""
        if g["c0_uri"]:
            c0_block = (
                f'<div class="audio-row"><span class="badge c0">声码器锚点 C0（同说话人真声分析重合成）</span>'
                f'<audio controls preload="none" src="{g["c0_uri"]}"></audio></div>'
            )

        cards_html.append(
            f"""
            <section class="card" data-group="{g_idx}">
              <h2>{html.escape(g['title'])}</h2>
              <p class="desc">{html.escape(g['desc'])}</p>
              <p class="prompt">合成文本：<code>{html.escape(str(g['text']))}</code></p>
              <div class="audio-row">
                <span class="badge ref">{html.escape(g['ref_label'])}</span>
                <audio controls preload="none" src="{g['ref_uri']}"></audio>
              </div>
              {c0_block}
              <div class="ab-grid">
                <div class="ab-box">
                  <div class="ab-label">样本 A</div>
                  <audio controls preload="none" src="{a_uri}"></audio>
                </div>
                <div class="ab-box">
                  <div class="ab-label">样本 B</div>
                  <audio controls preload="none" src="{b_uri}"></audio>
                </div>
              </div>
              <div class="vote-row">
                <label><input type="radio" name="vote_{g_idx}" value="A" /> A 更干净 / 更自然</label>
                <label><input type="radio" name="vote_{g_idx}" value="B" /> B 更干净 / 更自然</label>
                <label><input type="radio" name="vote_{g_idx}" value="NONE" /> 无明显差异 / 仍有电流感</label>
              </div>
            </section>
            """
        )
        answer_rows.append(
            f"<tr><td>第 {g_idx} 组</td><td>{html.escape(g['key'])}</td>"
            f"<td>{html.escape(a_tag)}</td><td>{html.escape(b_tag)}</td></tr>"
        )

    doc_html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>VOICE-CUE-12 — P1 英语电流感修复盲听对比</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; background:#0f172a; color:#e2e8f0; margin:0; padding:24px; line-height:1.55; }}
  .wrap {{ max-width: 920px; margin: 0 auto; }}
  h1 {{ margin: 0 0 8px; font-size: 24px; color: #f8fafc; }}
  .meta {{ color: #94a3b8; font-size: 14px; margin-bottom: 20px; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 12px; padding: 18px 20px; margin-bottom: 18px; }}
  .card h2 {{ margin: 0 0 6px; font-size: 17px; color: #38bdf8; }}
  .desc {{ margin: 0 0 8px; color: #cbd5e1; font-size: 14px; }}
  .prompt {{ margin: 0 0 12px; font-size: 14px; color: #f1f5f9; }}
  code {{ background: #0f172a; padding: 2px 6px; border-radius: 4px; color: #fde68a; }}
  .audio-row {{ display: flex; flex-wrap: wrap; align-items: center; gap: 10px; margin: 8px 0; }}
  .badge {{ font-size: 12px; padding: 3px 8px; border-radius: 999px; font-weight: 600; }}
  .badge.ref {{ background: #14532d; color: #bbf7d0; }}
  .badge.c0 {{ background: #3b0764; color: #e9d5ff; }}
  .ab-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(280px, 1fr)); gap: 12px; margin-top: 12px; }}
  .ab-box {{ background: #0f172a; border: 1px solid #334155; border-radius: 8px; padding: 10px 12px; }}
  .ab-label {{ font-weight: 700; margin-bottom: 6px; color: #f8fafc; }}
  audio {{ width: 100%; max-width: 420px; height: 34px; }}
  .vote-row {{ display: flex; flex-wrap: wrap; gap: 16px; margin-top: 12px; padding-top: 10px; border-top: 1px solid #334155; font-size: 14px; }}
  .vote-row label {{ cursor: pointer; display: flex; align-items: center; gap: 6px; }}
  .summary-bar {{ background: #1e293b; border: 1px solid #475569; border-radius: 10px; padding: 14px 18px; margin-top: 20px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; }}
  button {{ background: #0284c7; color: #fff; border: none; border-radius: 8px; padding: 8px 14px; font-weight: 600; cursor: pointer; }}
  button:hover {{ background: #0369a1; }}
  details {{ margin-top: 18px; background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 12px 16px; }}
  summary {{ cursor: pointer; font-weight: 700; color: #fbbf24; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 13px; }}
  th, td {{ border-bottom: 1px solid #334155; padding: 6px 8px; text-align: left; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>VOICE-CUE-12 — P1 英语电流感修复盲听对比</h1>
  <div class="meta">
    所有音频已归一化至 <b>-20 dBFS</b>，A/B 顺序按固定随机种子（<code>20261202</code>）盲序打乱。请重点对比英语段落的<b>电音/电流颗粒感、基频连贯性与中英混读响度平衡</b>；如仍觉得有电流感，请直接选“无明显差异 / 仍有电流感”。
  </div>
  {''.join(cards_html)}
  <div class="summary-bar">
    <span id="voteStatus">已选择 0 / 5 组</span>
    <button type="button" onclick="exportVotes()">导出盲听结果</button>
  </div>
  <pre id="voteExport" style="display:none; background:#0f172a; padding:12px; border-radius:8px; margin-top:10px; font-size:13px;"></pre>
  <details>
    <summary>🔍 展开揭晓盲测对照答案（请先完成上面 5 组盲选）</summary>
    <table>
      <thead><tr><th>组别</th><th>测试项</th><th>样本 A</th><th>样本 B</th></tr></thead>
      <tbody>{''.join(answer_rows)}</tbody>
    </table>
  </details>
</div>
<script>
const radios = document.querySelectorAll('input[type="radio"]');
function updateCount() {{
  const done = new Set();
  radios.forEach(r => {{ if (r.checked) done.add(r.name); }});
  document.getElementById('voteStatus').textContent = `已选择 ${{done.size}} / 5 组`;
}}
radios.forEach(r => r.addEventListener('change', updateCount));
function exportVotes() {{
  const lines = [];
  for (let i = 1; i <= 5; i++) {{
    const el = document.querySelector(`input[name="vote_${{i}}"]:checked`);
    lines.push(`第${{i}}组: ${{el ? el.value : '未选'}}`);
  }}
  const pre = document.getElementById('voteExport');
  pre.style.display = 'block';
  pre.textContent = lines.join('\\n');
}}
</script>
</body>
</html>
"""
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(doc_html, encoding="utf-8")
    print(f"[build_voice_cue_12_en_debuzz] Wrote {OUT_HTML} ({OUT_HTML.stat().st_size / 1024:.1f} KB)")
    return OUT_HTML


if __name__ == "__main__":
    build_html()
