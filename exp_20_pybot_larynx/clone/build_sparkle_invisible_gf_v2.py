"""Remake Sparkle (崩铁·花火) 《看不见的女朋友》 using Option A upgraded pure-DSP production."""
from __future__ import annotations

import base64
import html as html_lib
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

import numpy as np
from scipy.io import wavfile

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp_20_pybot_larynx import SR  # noqa: E402
from exp_20_pybot_larynx.clone.verify_clone_forensics import measure_physical_forensics  # noqa: E402
from exp_20_pybot_larynx.clone.verify_clone_melcd import _rms_norm  # noqa: E402
from exp_20_pybot_larynx.samples.english_buzz_20261127.measure import measures as buzz_measures  # noqa: E402
from exp_v5_eval.metrics import check_wav_sanity, compute_f0_hnr_metrics  # noqa: E402
from exp_v9_eval.v9_metrics import compute_v9_extended_metrics  # noqa: E402
from pybot_webui.engine import LarynxStudioEngine, normalize_audio  # noqa: E402
from pybot_webui.presets import VoiceParams  # noqa: E402

STORY_HTML = REPO_ROOT.parent / "PyBotTTS-Sparkle-InvisibleGF-Phase1.html"
DEMO_DIR = REPO_ROOT / "exp_20_pybot_larynx" / "samples_stage13_multilingual" / "hsr_clone_demo"
REF_PREVIEW_WAV = REPO_ROOT / "exp_20_pybot_larynx" / "samples_stage13_multilingual" / "sparkle_demo" / "ref_wav" / "sparkle_ref_preview.wav"
OLD_V10_EXCERPT_WAV = DEMO_DIR / "sparkle_v10_excerpt.wav"
OLD_V10_FULL_WAV = DEMO_DIR / "sparkle_v10_invisible_gf.wav"
OLD_BT_FULL_WAV = REPO_ROOT.parent / "sparkle_breakthrough_invisible_gf.wav"
OUT_HTML = REPO_ROOT / "docs" / "sparkle-invisible-gf-upgrade.html"
OUT_SUMMARY = DEMO_DIR / "sparkle_optA_summary.json"


def _load_wav_mono(path: Path) -> np.ndarray:
    sr_in, x = wavfile.read(str(path))
    arr = x.astype(np.float64)
    if arr.ndim > 1:
        arr = arr[:, 0]
    if np.issubdtype(x.dtype, np.integer):
        arr /= float(np.iinfo(x.dtype).max)
    if sr_in != SR:
        from scipy.signal import resample_poly
        arr = resample_poly(arr, SR, sr_in)
    return arr


def _write_pcm16_wav(path: Path, wav: np.ndarray, *, sr: int = SR) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(np.round(np.asarray(wav, dtype=np.float64) * 32767.0), -32768, 32767).astype("<i2")
    wavfile.write(str(path), sr, pcm)


def _wav_data_uri(path: Path) -> str:
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:audio/wav;base64,{b64}"


def _extract_story_paragraphs() -> list[str]:
    raw = STORY_HTML.read_text(encoding="utf-8")
    m = re.search(r'<div class="story">(.*?)</div>', raw, re.S)
    if not m:
        raise RuntimeError(f"Could not find <div class='story'> in {STORY_HTML}")
    paras = [html_lib.unescape(p.strip()) for p in re.findall(r"<p>(.*?)</p>", m.group(1), re.S) if p.strip()]
    assert len(paras) == 24, f"Expected 24 paragraphs, got {len(paras)}"
    return paras


def _measure_wav(wav: np.ndarray, *, rtf: float | None = None) -> dict[str, Any]:
    w = _rms_norm(wav, target_dbfs=-20.0)
    san = check_wav_sanity(w, SR, expected_sr=SR)
    if not san["ok"]:
        raise AssertionError(f"Sanity check failed: {san}")
    bm = buzz_measures(w)
    fm = measure_physical_forensics(w, sr=SR)
    fh = compute_f0_hnr_metrics(w, sr=SR) or {}
    clicks = compute_v9_extended_metrics(w, sr=SR, fmin=75.0, fmax=450.0).get("click_outlier_rate_gt8", 0.0)
    bz = max(0.0, float(bm["rho_mid"]) - 0.50) + max(0.0, float(bm["rho_high"]) - 0.35)
    return {
        "duration_s": round(len(w) / float(SR), 2),
        "peak": round(float(np.max(np.abs(w))), 4),
        "f0_p10": round(float(fm.get("f0_p10_hz", 0.0)), 1),
        "f0_p50": round(float(fh.get("f0_median_hz") or fm.get("f0_p50_hz", 0.0)), 1),
        "f0_p90": round(float(fm.get("f0_p90_hz", 0.0)), 1),
        "hir_0_1k_db": round(float(fm.get("hir_0_1k_db", 0.0)), 2),
        "buzz_score": round(bz, 3),
        "v_air_db": round(float(bm["v_air"]), 2),
        "rho_mid": round(float(bm["rho_mid"]), 3),
        "rho_high": round(float(bm["rho_high"]), 3),
        "clicks_gt8": round(float(clicks), 6),
        "sanity_ok": bool(san["ok"]),
        "rtf": round(float(rtf), 4) if rtf is not None else None,
    }


def _synth_paragraphs(
    eng: LarynxStudioEngine,
    paras: list[str],
    *,
    clone_rate: bool,
    tag: str,
) -> tuple[np.ndarray, float]:
    gap = np.zeros(int(SR * 0.38), dtype=np.float64)
    chunks: list[np.ndarray] = []
    t0 = time.perf_counter()
    for i, txt in enumerate(paras):
        vp = VoiceParams(
            preset_id="female_std",
            clone_profile_id="hsr_sparkle_zh",
            imitation_strength=0.85,
            clone_f0=True,
            clone_rate=clone_rate,
            emotion_mode="auto",
            emotion_intensity=0.75,
            auto_breath=True,
            seed=123,
            target_dbfs=-20.0,
        )
        rec = eng.synthesize_segment(txt, vp, clip_id=f"sparkle_{tag}_{i:02d}")
        chunks.append(rec.samples)
        if i + 1 < len(paras):
            chunks.append(gap)
    elapsed = time.perf_counter() - t0
    raw = np.concatenate(chunks)
    wav = normalize_audio(raw, target_dbfs=-20.0, max_peak=0.95)
    rtf = elapsed / max(1e-6, len(wav) / float(SR))
    return wav, rtf


def _build_html(
    *,
    paras: list[str],
    metrics: dict[str, dict[str, Any]],
    uris: dict[str, str],
) -> str:
    rows_order = [
        ("sparkle_ref_preview", "参考原声（Sparkle 6 句预览）"),
        ("old_v10_excerpt", "旧版生产 V10 · 3 段节选"),
        ("optA_excerpt_rateF", "新版方案 A · 3 段节选（标准语速）"),
        ("optA_excerpt_rateT", "新版方案 A · 3 段节选（花火语速）"),
        ("old_v10_full", "旧版生产 V10 · 24 段全文"),
        ("old_breakthrough_full", "旧版 Breakthrough · 24 段全文"),
        ("optA_full", "新版方案 A · 24 段全文（推荐）"),
    ]
    tr_html = []
    for key, label in rows_order:
        if key not in metrics:
            continue
        m = metrics[key]
        rtf_s = f"{m['rtf']:.3f}" if m.get("rtf") is not None else "—"
        tr_html.append(
            f"<tr><td><b>{html_lib.escape(label)}</b></td>"
            f"<td>{m['duration_s']:.2f}s</td>"
            f"<td>{m['f0_p10']:.0f} / {m['f0_p50']:.0f} / {m['f0_p90']:.0f}</td>"
            f"<td>{m['hir_0_1k_db']:.2f}</td>"
            f"<td>{m['buzz_score']:.3f}</td>"
            f"<td>{m['rho_mid']:.3f} / {m['rho_high']:.3f}</td>"
            f"<td>{m['v_air_db']:.2f}</td>"
            f"<td>{m['clicks_gt8']:.6f}</td>"
            f"<td>{rtf_s}</td></tr>"
        )
    story_html = "\n".join(f"<p><span class='pno'>{i+1:02d}</span>{html_lib.escape(p)}</p>" for i, p in enumerate(paras))

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PyBotTTS · 花火（Sparkle）《看不见的女朋友》方案 A 升级试听</title>
<style>
:root {{ color-scheme:light; --paper:#f8f6f3; --ink:#1c1917; --muted:#57534e; --line:#e7e0d8; --accent:#be123c; --card:#ffffff; --refbg:#fff1f2; --good:#065f46; }}
* {{ box-sizing:border-box }}
body {{ margin:0; color:var(--ink); background:var(--paper); font:15px/1.65 "Source Sans 3","Microsoft YaHei",system-ui,sans-serif }}
main {{ max-width:980px; margin:auto; padding:clamp(18px,4vw,38px) 16px }}
header {{ margin-bottom:1.25rem }}
h1 {{ font-size:clamp(1.4rem,3.6vw,2rem); letter-spacing:-.02em; margin:0 0 .4rem; color:#881337 }}
h2 {{ font-size:1.15rem; margin:1.6rem 0 .65rem; color:#881337 }}
.sub {{ color:var(--muted); font-size:.92rem; margin:0 }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px 18px; margin:1rem 0; box-shadow:0 2px 10px rgba(0,0,0,.03) }}
.player {{ display:grid; grid-template-columns:13em minmax(0,1fr); align-items:center; gap:10px; padding:6px 10px; border-radius:8px }}
.player.ref {{ background:var(--refbg) }}
.player.new {{ background:#ecfdf5; border:1px solid #a7f3d0 }}
.player span {{ font-weight:700; font-size:.92rem }}
audio {{ width:100%; height:36px }}
.controls {{ display:flex; gap:10px; flex-wrap:wrap; margin:.6rem 0 }}
button {{ font:inherit; color:var(--accent); padding:.36rem .85rem; border:1px solid #fda4af; border-radius:8px; background:white; cursor:pointer; font-weight:600 }}
button.primary {{ background:var(--accent); color:white; border-color:var(--accent) }}
.tag-good {{ color:var(--good); font-weight:700 }}
table {{ width:100%; border-collapse:collapse; font-size:.86rem; background:var(--card); border-radius:10px; overflow:hidden; border:1px solid var(--line) }}
th,td {{ padding:.48rem .58rem; border-bottom:1px solid var(--line); text-align:left; white-space:nowrap }}
th {{ background:#fff1f2; color:#881337 }}
.story p {{ margin:.48rem 0; color:#292524 }}
.pno {{ display:inline-block; width:2.1em; color:#9f1239; font-weight:700; font-size:.82rem }}
@media (max-width:680px) {{ .player {{ grid-template-columns:1fr }} }}
</style>
</head>
<body>
<main>
<header>
  <h1>PyBotTTS · 花火（Sparkle）《看不见的女朋友》方案 A 升级重做</h1>
  <p class="sub">纯物理建模 + 零神经网络（<b>0.0 MB</b> ML 权重，仅使用 6 句无标注参考语音档案 <code>hsr_sparkle_zh</code>）。本次生产合并了盲听胜出的 <b>脉冲窗边缘 64-sample 余弦衰减</b>（消除 OLA 步进杂散高频底噪）与 <b>保留 Band 0 (0–1 kHz) 不变的高频 BAP 自然化</b>。</p>
</header>

<section class="card">
  <h2 style="margin-top:0">一、核心试听：3 段节选对比（旧版 V10 vs 新版方案 A）与 24 段全文</h2>
  <div class="controls">
    <button type="button" id="blind-toggle">切换盲听顺序（当前：已标明版本）</button>
  </div>
  <div style="display:grid;gap:8px">
    <label class="player ref"><span>参考原声（Sparkle 6 句）</span><audio controls preload="metadata" src="{uris['ref']}"></audio></label>
    <div id="ab-pair" style="display:grid;gap:8px">
      <label class="player" data-role="old"><span>旧版生产 V10（3 段节选）</span><audio controls preload="metadata" src="{uris['old_ex']}"></audio></label>
      <label class="player new" data-role="new"><span>新版方案 A（3 段节选·标准）</span><audio controls preload="metadata" src="{uris['new_ex']}"></audio></label>
    </div>
    <label class="player"><span>新版方案 A（3 段节选·花火语速）</span><audio controls preload="metadata" src="{uris['new_ex_rateT']}"></audio></label>
    <label class="player new"><span>新版方案 A · 24 段全文</span><audio controls preload="metadata" src="{uris['new_full']}"></audio></label>
  </div>
</section>

<section class="card" style="overflow-x:auto">
  <h2 style="margin-top:0">二、客观声学与抗电音指标对比</h2>
  <p class="sub" style="margin-bottom:.6rem">关注指标：<code>HIR 0–1k</code> 越接近原声（41.30 dB）说明低频越纯净无浑浊；<code>buzz_score</code> 与 <code>rho_mid / rho_high</code> 越接近原声（0.021 / 0.521 / 0.155）说明高频金属锁相电音越少。</p>
  <table>
    <thead>
      <tr>
        <th>版本</th><th>时长</th><th>F0 p10/p50/p90 (Hz)</th><th>HIR 0–1k (dB)</th>
        <th>buzz_score</th><th>rho_mid / rho_high</th><th>v_air (dB)</th><th>clicks&gt;8</th><th>RTF</th>
      </tr>
    </thead>
    <tbody>
      {"".join(tr_html)}
    </tbody>
  </table>
</section>

<section class="card story">
  <h2 style="margin-top:0">三、原文（《看不见的女朋友》，作者：里八神，共 24 段）</h2>
  {story_html}
</section>
</main>
<script>
(function(){{
  const btn = document.getElementById('blind-toggle');
  const box = document.getElementById('ab-pair');
  let blind = false;
  btn.addEventListener('click', () => {{
    blind = !blind;
    const rows = Array.from(box.children);
    if (blind) {{
      if (Math.random() < 0.5) box.appendChild(rows[0]);
      Array.from(box.children).forEach((el, i) => {{
        el.querySelector('span').textContent = '盲听样本 ' + (i === 0 ? 'A' : 'B') + '（3 段节选）';
        el.classList.remove('new');
      }});
      btn.textContent = '揭晓答案（点击还原版本名称）';
      btn.classList.add('primary');
    }} else {{
      rows.sort((a, b) => a.dataset.role === 'old' ? -1 : 1);
      rows.forEach(el => {{
        box.appendChild(el);
        const isNew = el.dataset.role === 'new';
        el.querySelector('span').textContent = isNew ? '新版方案 A（3 段节选·标准）' : '旧版生产 V10（3 段节选）';
        if (isNew) el.classList.add('new');
      }});
      btn.textContent = '切换盲听顺序（当前：已标明版本）';
      btn.classList.remove('primary');
    }}
  }});
}})();
</script>
</body>
</html>
"""


def main() -> None:
    paras = _extract_story_paragraphs()
    eng = LarynxStudioEngine()
    eng.ensure_ready()

    ex_rateF, rtf_ex_f = _synth_paragraphs(eng, paras[:3], clone_rate=False, tag="ex_f")
    ex_rateT, rtf_ex_t = _synth_paragraphs(eng, paras[:3], clone_rate=True, tag="ex_t")
    full_wav, rtf_full = _synth_paragraphs(eng, paras, clone_rate=False, tag="full")

    p_ex_f = DEMO_DIR / "sparkle_optA_excerpt.wav"
    p_ex_t = DEMO_DIR / "sparkle_optA_rateT_excerpt.wav"
    p_full = DEMO_DIR / "sparkle_optA_invisible_gf.wav"
    _write_pcm16_wav(p_ex_f, ex_rateF)
    _write_pcm16_wav(p_ex_t, ex_rateT)
    _write_pcm16_wav(p_full, full_wav)

    metrics: dict[str, dict[str, Any]] = {
        "sparkle_ref_preview": _measure_wav(_load_wav_mono(REF_PREVIEW_WAV)),
        "old_v10_excerpt": _measure_wav(_load_wav_mono(OLD_V10_EXCERPT_WAV)),
        "optA_excerpt_rateF": _measure_wav(ex_rateF, rtf=rtf_ex_f),
        "optA_excerpt_rateT": _measure_wav(ex_rateT, rtf=rtf_ex_t),
        "old_v10_full": _measure_wav(_load_wav_mono(OLD_V10_FULL_WAV)),
        "optA_full": _measure_wav(full_wav, rtf=rtf_full),
    }
    if OLD_BT_FULL_WAV.exists():
        metrics["old_breakthrough_full"] = _measure_wav(_load_wav_mono(OLD_BT_FULL_WAV))

    summary = {
        "ml_weights_mb": 0.0,
        "profile_id": "hsr_sparkle_zh",
        "n_paragraphs": len(paras),
        "outputs": {
            "excerpt_rateF": str(p_ex_f),
            "excerpt_rateT": str(p_ex_t),
            "full_wav": str(p_full),
            "html": str(OUT_HTML),
        },
        "metrics": metrics,
    }
    OUT_SUMMARY.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    uris = {
        "ref": _wav_data_uri(REF_PREVIEW_WAV),
        "old_ex": _wav_data_uri(OLD_V10_EXCERPT_WAV),
        "new_ex": _wav_data_uri(p_ex_f),
        "new_ex_rateT": _wav_data_uri(p_ex_t),
        "new_full": _wav_data_uri(p_full),
    }
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(_build_html(paras=paras, metrics=metrics, uris=uris), encoding="utf-8")

    print("Saved:", p_full, f"({p_full.stat().st_size / 1e6:.2f} MB)")
    print("Saved:", OUT_HTML, f"({OUT_HTML.stat().st_size / 1e6:.2f} MB)")
    for k, m in metrics.items():
        print(f"  {k:<22s}: dur={m['duration_s']:6.2f}s hir={m['hir_0_1k_db']:5.2f} bz={m['buzz_score']:5.3f} rmid={m['rho_mid']:5.3f} rhi={m['rho_high']:5.3f} vair={m['v_air_db']:6.2f} ok={m['sanity_ok']}")


if __name__ == "__main__":
    main()
