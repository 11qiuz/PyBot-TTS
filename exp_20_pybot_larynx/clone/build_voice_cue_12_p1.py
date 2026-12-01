"""Generate self-contained VOICE-CUE-12 blind A/B listening page for P1 M1 evaluation."""
from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path
import random
import sys
import wave
from typing import Any

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from exp_20_pybot_larynx import EXP_DIR, SR

P0_MAN = EXP_DIR / "samples" / "p0_baseline" / "manifest.json"
P1_MAN = EXP_DIR / "samples" / "p1_xling" / "manifest.json"
OUT_HTML = _REPO_ROOT / "docs" / "voice-cue-12-p1-xling.html"


def _load_norm_b64(wav_rel_or_abs: str, target_dbfs: float = -20.0) -> str:
    p = Path(wav_rel_or_abs)
    if not p.is_absolute():
        p = _REPO_ROOT / p
    y, sr = sf.read(str(p), dtype="float64", always_2d=False)
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    if int(sr) != SR:
        g = int(np.gcd(SR, int(sr)))
        y = resample_poly(y, SR // g, int(sr) // g)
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


def _index_by_key(items: list[dict[str, Any]]) -> dict[tuple[str, str, str], dict[str, Any]]:
    idx: dict[tuple[str, str, str], dict[str, Any]] = {}
    for it in items:
        spk = str(it["speaker"])
        pip = str(it["pipeline"])
        uid = str(it["id"])
        pref = f"{spk}_{pip}_"
        key = uid[len(pref) :] if uid.startswith(pref) else uid
        idx[(pip, spk, key)] = it
    return idx


def _pick_item(
    idx: dict[tuple[str, str, str], dict[str, Any]],
    pip: str,
    spk: str,
    *,
    lang: str | None = None,
    prefer_idx: int = 1,
) -> tuple[str, dict[str, Any]]:
    cands = [
        (k, it)
        for (p, s, k), it in idx.items()
        if p == pip and s == spk and (lang is None or it.get("lang") == lang)
    ]
    cands.sort(key=lambda x: x[0])
    if not cands:
        raise KeyError(f"No item found for pipeline={pip}, speaker={spk}, lang={lang}")
    return cands[min(prefer_idx, len(cands) - 1)]


def build_html() -> Path:
    p0_doc = json.loads(P0_MAN.read_text(encoding="utf-8"))
    p1_doc = json.loads(P1_MAN.read_text(encoding="utf-8"))
    p0_idx = _index_by_key(p0_doc["items"])
    p1_idx = _index_by_key(p1_doc["items"])
    refs = p0_doc["references"]

    # 5 randomized blind A/B test groups + C0/Real control anchor
    specs = [
        {
            "title": "第 1 组：中英混读无缝度（SF 原声 `sf_seam`）",
            "desc": "评估 P1a 语段响度均衡 + F0/频谱接缝平滑 vs P0 Stage 13 基线",
            "p0_pip": "s13_native",
            "p1_pip": "s13_p1a",
            "spk": "sf",
            "lang": "mixed",
            "pick": 2,
            "ref_wav": refs["sf"][0],
            "ref_label": "SF 原声真实双语参考（Real Ref）",
            "c0_pip": None,
        },
        {
            "title": "第 2 组：跨语种克隆 zh → en（ASCEND spk_17 · 女声）",
            "desc": "评估 30-60s 中文样本克隆后说英文的音色保真度与清晰度（P1b vs P0）",
            "p0_pip": "s13_clone",
            "p1_pip": "s13_p1_xling",
            "spk": "ascend_17",
            "lang": "en",
            "pick": 2,
            "ref_wav": refs["ascend_17"][0],
            "ref_label": "目标说话人中文参考（Enroll Ref）",
            "c0_pip": "c0",
        },
        {
            "title": "第 3 组：跨语种克隆 zh → en（ASCEND spk_2 · 男声）",
            "desc": "评估男声 30-60s 中文样本克隆后说英文（低频胸声 + 次谐波 + 音色相似度）",
            "p0_pip": "s13_clone",
            "p1_pip": "s13_p1_xling",
            "spk": "ascend_2",
            "lang": "en",
            "pick": 2,
            "ref_wav": refs["ascend_2"][0],
            "ref_label": "目标男声中文参考（Enroll Ref）",
            "c0_pip": "c0",
        },
        {
            "title": "第 4 组：跨语种克隆 en → zh（CMU bdl · 美式男声）",
            "desc": "评估纯英文男声克隆后说普通话的声线还原与中文可懂度（P1b vs P0）",
            "p0_pip": "s13_clone",
            "p1_pip": "s13_p1_xling",
            "spk": "bdl",
            "lang": "zh",
            "pick": 1,
            "ref_wav": refs["bdl"][0],
            "ref_label": "目标英文男声参考（Enroll Ref）",
            "c0_pip": None,
        },
        {
            "title": "第 5 组：跨语种克隆 zh → en（花火 Sparkle · 角色音色）",
            "desc": "评估高辨识度角色中文参考说英文的自然度与音色一致性（P1b vs P0）",
            "p0_pip": "s13_clone",
            "p1_pip": "s13_p1_xling",
            "spk": "sparkle",
            "lang": "en",
            "pick": 1,
            "ref_wav": refs["sparkle"][0],
            "ref_label": "目标角色中文参考（Enroll Ref）",
            "c0_pip": None,
        },
    ]

    rng = random.Random(20261201)
    cards_html: list[str] = []
    answer_rows: list[str] = []

    for g_idx, sp in enumerate(specs, start=1):
        key, p0_it = _pick_item(p0_idx, sp["p0_pip"], sp["spk"], lang=sp["lang"], prefer_idx=sp["pick"])
        p1_it = p1_idx[(sp["p1_pip"], sp["spk"], key)]
        p1_is_a = rng.random() < 0.5
        a_it, b_it = (p1_it, p0_it) if p1_is_a else (p0_it, p1_it)
        a_tag = f"P1 ({sp['p1_pip']})" if p1_is_a else f"P0 ({sp['p0_pip']})"
        b_tag = f"P0 ({sp['p0_pip']})" if p1_is_a else f"P1 ({sp['p1_pip']})"

        c0_block = ""
        if sp["c0_pip"]:
            c0_it = p0_idx.get((sp["c0_pip"], sp["spk"], key))
            if c0_it is not None:
                c0_uri = _load_norm_b64(c0_it["wav"])
                c0_block = (
                    f'<div class="audio-row"><span class="badge c0">声码器锚点 C0（同说话人真声分析重合成）</span>'
                    f'<audio controls preload="none" src="{c0_uri}"></audio></div>'
                )

        ref_uri = _load_norm_b64(sp["ref_wav"])
        a_uri = _load_norm_b64(a_it["wav"])
        b_uri = _load_norm_b64(b_it["wav"])
        txt_esc = html.escape(str(p1_it["text"]))

        cards_html.append(
            f"""
            <section class="card" data-group="{g_idx}">
              <h2>{html.escape(sp['title'])}</h2>
              <p class="desc">{html.escape(sp['desc'])}</p>
              <p class="prompt">合成文本：<code>{txt_esc}</code></p>
              <div class="audio-row">
                <span class="badge ref">{html.escape(sp['ref_label'])}</span>
                <audio controls preload="none" src="{ref_uri}"></audio>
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
                <label><input type="radio" name="vote_{g_idx}" value="A" /> A 更像 / 更自然</label>
                <label><input type="radio" name="vote_{g_idx}" value="B" /> B 更像 / 更自然</label>
                <label><input type="radio" name="vote_{g_idx}" value="NONE" /> 都不像 / 无明显差异</label>
              </div>
            </section>
            """
        )
        answer_rows.append(
            f"<tr><td>第 {g_idx} 组</td><td>{html.escape(sp['spk'])} ({html.escape(key)})</td>"
            f"<td>{html.escape(a_tag)}</td><td>{html.escape(b_tag)}</td></tr>"
        )

    doc_html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>VOICE-CUE-12 — P1 跨语种盲听对比（M1）</title>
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
  <h1>VOICE-CUE-12 — P1 跨语种盲听测试（M1）</h1>
  <div class="meta">
    所有音频已归一化至 <b>-20 dBFS</b>，A/B 顺序按固定随机种子盲序打乱。请先听参考真声（及 C0 声码器上限），再逐组点选更像参考说话人/接缝更自然的样本；<b>都不像请大胆选“都不像”</b>，然后再展开底部对照表。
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
    print(f"[build_voice_cue_12_p1] Wrote {OUT_HTML} ({OUT_HTML.stat().st_size / 1024:.1f} KB)")
    return OUT_HTML


if __name__ == "__main__":
    build_html()
