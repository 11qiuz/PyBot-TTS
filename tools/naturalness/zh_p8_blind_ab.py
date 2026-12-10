"""Generate 20-pair (P8 vs P7) + 4-pair (#12 Rd dynamics) self-contained blind A/B HTML workbench.

Outputs:
  `exp_20_pybot_larynx/samples/zh_nat_p8/p8_vs_p7_blind_ab_20pairs.html`

All clips are equalized to `-20 dBFS`, validated via `check_wav_sanity`, and embedded as base64
WAV data URIs so the HTML works completely offline in any browser without leaving Python running.
"""

from __future__ import annotations

from datetime import datetime, timezone
import html as html_lib
import json
from pathlib import Path
import random
from typing import Any
from unittest.mock import patch

import numpy as np
import soundfile as sf

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone import zh_p8_runtime as _z8r
from exp_v5_eval.metrics import check_wav_sanity
from tools.naturalness.en_nat_p4_welt_demo import _build_welt_ref_preview, _concat_with_pauses
from tools.naturalness.en_nat_step1 import STUDIO_SEED
from tools.naturalness.invisible_gf_zh_demo import _build_sparkle_ref_preview
from tools.naturalness.m14_probe import equalized_wavs
from tools.naturalness.zh_nat_p6_bank import _audio_data_uri, _read_24k_pcm, load_p6_zh_eval_texts
from tools.naturalness.zh_p7_phase3_eval import TARGET_SPECS
from tools.naturalness.zh_p8_diag import P8_OUT_ROOT
from tools.naturalness.zh_p8_eval import load_phase8_context
from tools.naturalness.zh_p8_glottal_dedup_eval import _median_preserving_zh_p8_glottal

SPEAKER_DISPLAY: dict[str, str] = {
    "welt": "瓦尔特·杨 (Welt · 低沉男声 ~106 Hz)",
    "ssb0073": "SSB0073 (年轻标准男声 ~135 Hz)",
    "sparkle": "花火 (Sparkle · 元气女声 ~284 Hz)",
    "ssb0005": "SSB0005 (年轻标准女声 ~247 Hz)",
}

BILINGUAL_PROMPTS: tuple[tuple[str, str, str], ...] = (
    ("welt", "biling_01", "我今天用 PyBot 测试 welcome to Shanghai，整体效果很自然。"),
    ("sparkle", "biling_02", "这个 API 的 latency 明显降低了，请大家 review 一下。"),
)


def _synth_utterance(eng: Any, ts: dict[str, Any], pid: str, txt: str, preset: str, seed: int) -> np.ndarray:
    rec = eng.synthesize_segment(
        txt,
        {
            "engine_mode": "multilingual_s13",
            "quality_tier": "realtime",
            "base_voice_policy": ts["policy"],
            "clone_profile_id": pid,
            "imitation_strength": 0.90,
            "habit_imitation_strength": 0.0,
            "deep_habit": False,
            "clone_f0": True,
            "clone_rate": False,
            "clone_preset": preset,
            "seed": seed,
        },
    )
    arr = np.asarray(rec.samples, dtype=np.float64)
    if not check_wav_sanity(arr, SR, expected_sr=SR)["ok"]:
        raise RuntimeError(f"WAV sanity failed for {pid}/{preset}: {txt}")
    return arr


def _synth_singlepass_p8(eng: Any, ts: dict[str, Any], pid: str, txt: str, seed: int) -> np.ndarray:
    orig_3c = _z8r.apply_glottal_dynamics_to_ctrl

    def _singlepass_3c(ctrl: Any, events: Any, tgt_glottal: dict[str, Any], **kw: Any):
        kw2 = {**kw, "smooth_boundaries": False, "stabilize_loudness": False}
        return orig_3c(ctrl, events, tgt_glottal, **kw2)

    with (
        patch.object(_z8r, "apply_glottal_dynamics_to_ctrl", _singlepass_3c),
        patch.object(_z8r, "apply_zh_p8_glottal_to_control", _median_preserving_zh_p8_glottal),
    ):
        return _synth_utterance(eng, ts, pid, txt, "p8_full", seed)


def build_blind_ab_html(*, out_root: Path = P8_OUT_ROOT, log=print) -> Path:
    out_root.mkdir(parents=True, exist_ok=True)
    wav_dir = out_root / "p8_blind_ab_wavs"
    wav_dir.mkdir(parents=True, exist_ok=True)

    dev10, _ = load_p6_zh_eval_texts()
    ctx = load_phase8_context(out_root=out_root)
    eng = ctx["eng"]
    profs = ctx["profs"]
    ref_map = ctx["ref_map"]

    raw_waves: dict[str, np.ndarray] = {}

    # Prepare Human REF snippets per speaker + F5-335M previews when present
    welt_ref_p = wav_dir / "ref_welt.wav"
    sparkle_ref_p = wav_dir / "ref_sparkle.wav"
    _build_welt_ref_preview(welt_ref_p)
    _build_sparkle_ref_preview(sparkle_ref_p)
    raw_waves["ref_welt"] = sf.read(welt_ref_p, dtype="float64")[0]
    raw_waves["ref_sparkle"] = sf.read(sparkle_ref_p, dtype="float64")[0]
    for sp in ("ssb0073", "ssb0005"):
        raw_waves[f"ref_{sp}"] = _concat_with_pauses([_read_24k_pcm(p)[0] for p in ref_map[sp][:3]], pause_s=0.35)

    p3_wav_dir = out_root / "p8_phase3_wavs"
    f5_available: set[str] = set()
    for sp in ("welt", "sparkle"):
        f5_p = p3_wav_dir / f"{sp}_f5_ceiling.wav"
        if f5_p.is_file():
            raw_waves[f"f5_{sp}"] = sf.read(f5_p, dtype="float64")[0]
            f5_available.add(sp)

    # Section 1: 20 pairs (clean_traj vs p8_full)
    rng1 = random.Random(2026)
    plan_20: list[tuple[str, str, str, int]] = []
    for sp, count in (("welt", 5), ("ssb0073", 5), ("sparkle", 5), ("ssb0005", 3)):
        for i in range(count):
            uid, txt = dev10[i]
            plan_20.append((sp, f"{sp}_{uid}", txt, STUDIO_SEED + i))
    for sp, b_id, txt in BILINGUAL_PROMPTS:
        plan_20.append((sp, f"{sp}_{b_id}", txt, STUDIO_SEED + 20))
    assert len(plan_20) == 20

    sec1_pairs: list[dict[str, Any]] = []
    for idx, (sp, pair_id, txt, sd) in enumerate(plan_20, start=1):
        ts = TARGET_SPECS[sp]
        pid = profs[sp].profile_id
        w_p7 = _synth_utterance(eng, ts, pid, txt, "clean_traj", sd)
        w_p8 = _synth_utterance(eng, ts, pid, txt, "p8_full", sd)
        p8_is_a = rng1.random() < 0.5
        k_a = f"s1_{idx:02d}_A"
        k_b = f"s1_{idx:02d}_B"
        raw_waves[k_a] = w_p8 if p8_is_a else w_p7
        raw_waves[k_b] = w_p7 if p8_is_a else w_p8
        sec1_pairs.append({
            "index": idx,
            "id": pair_id,
            "speaker": sp,
            "category": "ZH+EN 双语" if pair_id.endswith(("biling_01", "biling_02")) else "中文短句",
            "text": txt,
            "k_a": k_a,
            "k_b": k_b,
            "a_arm": "p8_full" if p8_is_a else "clean_traj",
            "b_arm": "clean_traj" if p8_is_a else "p8_full",
        })

    # Section 2: 4 bonus pairs (p8_v3_current rd_std=0.0663 vs p8_v4_singlepass rd_std=0.1245)
    rng2 = random.Random(2027)
    sec2_pairs: list[dict[str, Any]] = []
    for idx, sp in enumerate(("welt", "ssb0073", "sparkle", "ssb0005"), start=1):
        ts = TARGET_SPECS[sp]
        pid = profs[sp].profile_id
        uid, txt = dev10[1]
        sd = STUDIO_SEED + 100 + idx
        w_cur = _synth_utterance(eng, ts, pid, txt, "p8_full", sd)
        w_sp = _synth_singlepass_p8(eng, ts, pid, txt, sd)
        sp_is_a = rng2.random() < 0.5
        k_a = f"s2_{idx:02d}_A"
        k_b = f"s2_{idx:02d}_B"
        raw_waves[k_a] = w_sp if sp_is_a else w_cur
        raw_waves[k_b] = w_cur if sp_is_a else w_sp
        sec2_pairs.append({
            "index": idx,
            "id": f"{sp}_rd_{uid}",
            "speaker": sp,
            "category": "声门 Rd 动态 A/B",
            "text": txt,
            "k_a": k_a,
            "k_b": k_b,
            "a_arm": "p8_singlepass" if sp_is_a else "p8_current",
            "b_arm": "p8_current" if sp_is_a else "p8_singlepass",
        })

    equalized_wavs(wav_dir, raw_waves, target_db=-20.0)
    uris: dict[str, str] = {}
    for k in raw_waves:
        wav_p = wav_dir / f"{k}.wav"
        arr, _ = sf.read(wav_p, dtype="float64")
        if not check_wav_sanity(arr, SR, expected_sr=SR)["ok"]:
            raise RuntimeError(f"Equalized WAV sanity failed: {wav_p}")
        uris[k] = _audio_data_uri(wav_p)

    # Build HTML blocks cleanly without exposing secret A/B arm labels inside button text or visible labels
    ref_cards = []
    for sp in ("welt", "ssb0073", "sparkle", "ssb0005"):
        f5_html = (
            f"<div class='ref-sub'><span>F5-335M 对照</span><audio controls preload='metadata' src='{uris[f'f5_{sp}']}'></audio></div>"
            if sp in f5_available
            else ""
        )
        ref_cards.append(
            f"<div class='ref-box'><b>{html_lib.escape(SPEAKER_DISPLAY[sp])}</b>"
            f"<div class='ref-sub'><span>真人干声参考 (REF)</span><audio controls preload='metadata' src='{uris[f'ref_{sp}']}'></audio></div>"
            f"{f5_html}</div>"
        )

    def _pair_html(sec: str, p: dict[str, Any]) -> str:
        pid = f"{sec}_{p['index']}"
        return f"""
        <div class="pair-card" id="card-{pid}">
          <div class="pair-hdr">
            <span class="tag">{sec.upper()} #{p['index']:02d}</span>
            <span class="tag sec">{html_lib.escape(p['category'])}</span>
            <b>{html_lib.escape(SPEAKER_DISPLAY[p['speaker']])}</b>
          </div>
          <div class="pair-txt">{html_lib.escape(p['text'])}</div>
          <div class="ab-row">
            <div class="slot"><div class="slot-lbl">样本 A</div><audio controls preload="metadata" src="{uris[p['k_a']]}"></audio></div>
            <div class="slot"><div class="slot-lbl">样本 B</div><audio controls preload="metadata" src="{uris[p['k_b']]}"></audio></div>
          </div>
          <div class="vote-row">
            <button type="button" class="vbtn" data-sec="{sec}" data-pid="{pid}" data-choice="A" onclick="castVote(this)">A 更好</button>
            <button type="button" class="vbtn" data-sec="{sec}" data-pid="{pid}" data-choice="tie" onclick="castVote(this)">差不多 / 持平</button>
            <button type="button" class="vbtn" data-sec="{sec}" data-pid="{pid}" data-choice="B" onclick="castVote(this)">B 更好</button>
            <span class="reveal-tag" id="rev-{pid}"></span>
          </div>
        </div>"""

    sec1_html = "\n".join(_pair_html("s1", p) for p in sec1_pairs)
    sec2_html = "\n".join(_pair_html("s2", p) for p in sec2_pairs)

    answer_key = {
        "s1": {f"s1_{p['index']}": {"id": p["id"], "speaker": p["speaker"], "category": p["category"], "a_arm": p["a_arm"], "b_arm": p["b_arm"]} for p in sec1_pairs},
        "s2": {f"s2_{p['index']}": {"id": p["id"], "speaker": p["speaker"], "category": p["category"], "a_arm": p["a_arm"], "b_arm": p["b_arm"]} for p in sec2_pairs},
    }

    html_text = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>PyBotTTS 20 对盲听评测：P8 (p8_full) vs P7 (clean_traj) + #12 声门 Rd 对比</title>
<style>
  body {{ font-family: system-ui, -apple-system, "Segoe UI", sans-serif; background: #0d1117; color: #e6edf3; max-width: 1120px; margin: 24px auto; padding: 0 18px 60px; line-height: 1.55; }}
  h1, h2 {{ color: #79c0ff; }}
  .panel {{ background: #161b22; border: 1px solid #30363d; border-radius: 10px; padding: 16px; margin-bottom: 18px; }}
  .ref-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 12px; }}
  .ref-box {{ background: #0d1117; border: 1px solid #2b313a; border-radius: 8px; padding: 10px; }}
  .ref-sub {{ margin-top: 6px; font-size: 12px; color: #8b949e; }}
  .pair-card {{ background: #0d1117; border: 1px solid #2b313a; border-radius: 8px; padding: 12px; margin: 12px 0; }}
  .pair-hdr {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; margin-bottom: 6px; }}
  .pair-txt {{ font-size: 15px; margin-bottom: 10px; color: #f0f6fc; }}
  .tag {{ background: #1f6feb; color: #fff; font-size: 11px; padding: 2px 8px; border-radius: 999px; }}
  .tag.sec {{ background: #30363d; color: #c9d1d9; }}
  .ab-row {{ display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 10px; }}
  .slot {{ background: #161b22; padding: 8px; border-radius: 6px; border: 1px solid #21262d; }}
  .slot-lbl {{ font-size: 12px; color: #8b949e; margin-bottom: 4px; font-weight: 600; }}
  audio {{ width: 100%; height: 36px; }}
  .vote-row {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; }}
  .vbtn {{ background: #21262d; color: #e6edf3; border: 1px solid #30363d; border-radius: 6px; padding: 6px 14px; cursor: pointer; font-size: 13px; }}
  .vbtn:hover {{ border-color: #58a6ff; }}
  .vbtn.active {{ background: #238636; border-color: #3fb950; color: #fff; font-weight: 600; }}
  .act-bar {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin: 12px 0; }}
  .btn {{ background: #1f6feb; color: #fff; border: none; border-radius: 6px; padding: 8px 16px; cursor: pointer; font-weight: 600; }}
  .btn.sec {{ background: #30363d; }}
  .reveal-tag {{ font-size: 12px; color: #ffa657; margin-left: auto; }}
  pre {{ background: #0d1117; border: 1px solid #30363d; padding: 12px; border-radius: 8px; overflow-x: auto; font-size: 12px; }}
</style>
</head>
<body>
<h1>PyBotTTS 零权重克隆 20 对盲听评测页（-20 dBFS）</h1>
<p style="color:#8b949e;font-size:13px;">生成时间：{datetime.now(timezone.utc).isoformat()} | 所有音轨统一响度均衡至 -20 dBFS | A/B 顺序按固定随机种子打乱，点击揭晓前不展示方案名。</p>

<div class="panel">
  <h2>零、目标原声参考 (REF &amp; F5-335M)</h2>
  <div class="ref-grid">{''.join(ref_cards)}</div>
</div>

<div class="panel">
  <h2>一、主盲听 20 对：`p8_full` vs `clean_traj`（默认预设决策依据）</h2>
  <p style="color:#8b949e;font-size:13px;">共 20 对：Welt 5 句 + SSB0073 5 句 + 花火 5 句 + SSB0005 3 句 + 中英双语混读 2 句。</p>
  <div class="act-bar">
    <span id="cnt-s1">已打分：0 / 20</span>
    <button type="button" class="btn" onclick="revealSection('s1')">揭晓 20 对盲听结果</button>
    <button type="button" class="btn sec" onclick="exportVotes()">导出全部打分 JSON</button>
  </div>
  <div id="summary-s1"></div>
  {sec1_html}
</div>

<div class="panel">
  <h2>二、加测 4 对（#12 声门 Rd 动态对比）：`p8_current` vs `p8_singlepass`</h2>
  <p style="color:#8b949e;font-size:13px;">分别对应 4 位说话人（Welt / SSB0073 / 花火 / SSB0005）：对比保留真实 Rd 波动（`rd_std=0.1245`）与当前两轮平滑（`rd_std=0.0663`）。</p>
  <div class="act-bar">
    <span id="cnt-s2">已打分：0 / 4</span>
    <button type="button" class="btn" onclick="revealSection('s2')">揭晓 4 对 Rd 结果</button>
  </div>
  <div id="summary-s2"></div>
  {sec2_html}
</div>

<pre id="exportBox" style="display:none;"></pre>

<script>
const ANSWERS = {json.dumps(answer_key, ensure_ascii=False)};
const VOTES = {{ s1: {{}}, s2: {{}} }};

function castVote(btn) {{
  const sec = btn.dataset.sec;
  const pid = btn.dataset.pid;
  const choice = btn.dataset.choice;
  VOTES[sec][pid] = choice;
  const card = document.getElementById("card-" + pid);
  card.querySelectorAll(".vbtn").forEach((b) => b.classList.toggle("active", b === btn));
  const total = Object.keys(ANSWERS[sec]).length;
  const done = Object.keys(VOTES[sec]).length;
  document.getElementById("cnt-" + sec).textContent = `已打分：${{done}} / ${{total}}`;
}}

function revealSection(sec) {{
  const counts = {{}};
  const bySp = {{}};
  const keys = Object.keys(ANSWERS[sec]);
  keys.forEach((pid) => {{
    const meta = ANSWERS[sec][pid];
    const v = VOTES[sec][pid];
    const tag = document.getElementById("rev-" + pid);
    let winArm = "未投票";
    if (v === "A") winArm = meta.a_arm;
    else if (v === "B") winArm = meta.b_arm;
    else if (v === "tie") winArm = "tie";
    tag.textContent = `A=${{meta.a_arm}} | B=${{meta.b_arm}} → 选择：${{winArm}}`;
    if (v) {{
      counts[winArm] = (counts[winArm] || 0) + 1;
      bySp[meta.speaker] = bySp[meta.speaker] || {{}};
      bySp[meta.speaker][winArm] = (bySp[meta.speaker][winArm] || 0) + 1;
    }}
  }});
  const box = document.getElementById("summary-" + sec);
  box.innerHTML = `<div class="pair-card"><b>汇总结果：</b><code>${{JSON.stringify(counts)}}</code><br><span style="color:#8b949e;font-size:12px;">分说话人：${{JSON.stringify(bySp)}}</span></div>`;
}}

function exportVotes() {{
  const out = {{
    exported_at: new Date().toISOString(),
    votes: VOTES,
    answers: ANSWERS,
  }};
  const box = document.getElementById("exportBox");
  box.style.display = "block";
  box.textContent = JSON.stringify(out, null, 2);
}}
</script>
</body>
</html>
"""
    out_html = out_root / "p8_vs_p7_blind_ab_20pairs.html"
    out_html.write_text(html_text, encoding="utf-8")
    size_mb = out_html.stat().st_size / (1024.0 * 1024.0)
    log(f"[P8-Blind-AB] Wrote {out_html} ({size_mb:.2f} MB, 20 + 4 pairs)", flush=True)
    return out_html


if __name__ == "__main__":
    build_blind_ab_html()
