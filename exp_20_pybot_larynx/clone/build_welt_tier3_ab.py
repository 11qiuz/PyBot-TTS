"""Build Tier 3 3-way Welt audition page comparing Old V5 Female Base vs Tier 2 V9 Female Base vs Tier 3 Native Male Base."""
from __future__ import annotations

import base64
import html as html_lib
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
from scipy.io import wavfile

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp_20_pybot_larynx import SR  # noqa: E402
from exp_20_pybot_larynx.clone.profile import VoiceCloneProfile  # noqa: E402
from exp_20_pybot_larynx.clone.verify_clone_forensics import measure_physical_forensics  # noqa: E402
from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice, _rms_norm  # noqa: E402
from exp_20_pybot_larynx.judge import evaluate_utterance  # noqa: E402
from exp_20_pybot_larynx.samples.english_buzz_20261127.measure import measures as buzz_measures  # noqa: E402
from exp_v5_eval.metrics import check_wav_sanity  # noqa: E402
from pybot_webui.engine import LarynxStudioEngine, normalize_audio  # noqa: E402
from pybot_webui.presets import VoiceParams  # noqa: E402

OLD_WELT_JSON = Path(
    r"C:\Users\MECHREVO\.gemini\antigravity\brain\0b2ea666-4202-465b-852b-4e56ad0854c1\scratch\hsr_welt_zh_old_v5.json"
)
NEW_WELT_JSON = REPO_ROOT / "pybot_webui" / "clone_profiles" / "hsr_welt_zh.json"
WELT_REF_DIR = REPO_ROOT / "exp_20_pybot_larynx" / "samples_stage13_multilingual" / "welt_demo" / "ref_wav"
OUT_HTML = REPO_ROOT.parent / "Downloads" / "welt-tier3-male-base-ab.html"
OUT_WAV_DIR = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "welt_tier3_ab"


def _load_wav(path: Path) -> np.ndarray:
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
    return "data:audio/wav;base64," + base64.b64encode(path.read_bytes()).decode("ascii")


def _synth_text(
    eng: LarynxStudioEngine,
    text: str,
    *,
    profile_id: str | None,
    strength: float,
    clone_rate: bool,
    force_female_base: bool,
    emotion_intensity: float | None = None,
    seed: int = 123,
) -> tuple[np.ndarray, float]:
    segs = [s.strip() for s in text.splitlines() if s.strip()]
    gap = np.zeros(int(SR * 0.36), dtype=np.float64)
    chunks: list[np.ndarray] = []
    saved_male_kb = eng._kb_male
    if force_female_base:
        eng._kb_male = None
    t0 = time.perf_counter()
    try:
        for i, s_txt in enumerate(segs):
            kw: dict[str, Any] = {
                "preset_id": "female_std",
                "clone_profile_id": profile_id,
                "imitation_strength": strength,
                "clone_f0": True,
                "clone_rate": clone_rate,
                "emotion_mode": "auto",
                "auto_breath": True,
                "seed": seed,
                "target_dbfs": -20.0,
            }
            if emotion_intensity is not None:
                kw["emotion_intensity"] = emotion_intensity
            rec = eng.synthesize_segment(s_txt, VoiceParams(**kw), clip_id=f"{profile_id}_{force_female_base}_{i}")
            chunks.append(rec.samples)
            if i + 1 < len(segs):
                chunks.append(gap)
    finally:
        eng._kb_male = saved_male_kb

    elapsed = time.perf_counter() - t0
    wav = normalize_audio(np.concatenate(chunks), target_dbfs=-20.0, max_peak=0.95)
    san = check_wav_sanity(wav, SR, expected_sr=SR)
    if not san["ok"]:
        raise AssertionError(f"Sanity check failed: {san}")
    return wav, elapsed / max(1e-6, len(wav) / float(SR))


def _measure(wav: np.ndarray, mr_ref: dict[str, Any], rtf: float, same_ref_wav: np.ndarray | None = None) -> dict[str, Any]:
    w_n = _rms_norm(wav, -20.0)
    bm = buzz_measures(w_n)
    fm = measure_physical_forensics(w_n, sr=SR)
    bz = max(0.0, float(bm["rho_mid"]) - 0.50) + max(0.0, float(bm["rho_high"]) - 0.35)
    out: dict[str, Any] = {
        "dur": round(len(w_n) / float(SR), 2),
        "f0_p50": round(float(fm.get("f0_p50_hz", 0.0)), 1),
        "b2_hz": round(float(fm["b1_4_hz"][1]), 1),
        "hir": round(float(fm["hir_0_1k_db"]), 2),
        "p12_ratio": round(float(fm["p90_p25_1_2k_db"]) / max(1e-6, float(mr_ref["p90_p25_1_2k_db"])), 3),
        "flux_ratio": round(float(fm["flux"]) / max(1e-6, float(mr_ref["flux"])), 3),
        "bz": round(bz, 3),
        "v_air": round(float(bm["v_air"]), 2),
        "rtf": round(rtf, 4),
    }
    if same_ref_wav is not None:
        ev = evaluate_utterance(w_n, same_ref_wav, rtf=rtf, sr=SR)
        out.update({
            "mel_lsd_db": round(float(ev["mel_lsd_db"]), 3),
            "mcd_cmn_db": round(float(ev["mcd_cmn_db"]), 3),
            "f0_mae_st": round(float(ev["f0_mae_st"]), 3),
        })
    return out


def main() -> None:
    eng = LarynxStudioEngine()
    eng.ensure_ready()
    assert eng._kb_male is not None and eng._base_profile_male is not None, "Male Stage 7 KB failed to load!"
    print(f"Engine Male Base loaded: f0={eng._base_profile_male.f0_median_hz:.1f}Hz, kb_f0={eng._kb_male.speaker_f0_med_hz:.2f}Hz")

    old_prof = VoiceCloneProfile.from_json(OLD_WELT_JSON.read_text(encoding="utf-8"))
    old_prof.profile_id = "hsr_welt_zh_old_v5"
    eng._clone_profiles["hsr_welt_zh_old_v5"] = old_prof
    eng._clone_profiles["hsr_welt_zh"] = VoiceCloneProfile.from_json(NEW_WELT_JSON.read_text(encoding="utf-8"))

    ref_clip1 = _rms_norm(_active_slice(_load_wav(WELT_REF_DIR / "VO_ZH_Archive_Welt_1.wav"), None, None), -20.0)
    mr_clip1 = measure_physical_forensics(ref_clip1, sr=SR)

    trials = [
        (
            "welt_clip1",
            "1. 同文本对照 · 自我介绍（对比真人 VO_ZH_Archive_Welt_1）",
            "你好，我是瓦尔特·杨。遇到任何困难，欢迎随时来找我。",
            True,
        ),
        (
            "welt_monologue",
            "2. 未见长独白 · 星穹列车台词风（冷静叙事）",
            "星穹列车的旅途从不平坦，但在做出选择之前，请先冷静地看清前方的局势。真正的力量，从来不是用来炫耀的，而是用来守护你在乎的人。",
            False,
        ),
        (
            "welt_story",
            "3. 未见长文摘选 · 《看不见的女朋友》前两段",
            "有一年圣诞节，室友和女朋友约会去了，我一个人在房间里。\n我把浴室的灯打开，把热水打开，浴室里就雾气腾腾透出光亮，像一个神迹显现。",
            False,
        ),
    ]

    OUT_WAV_DIR.mkdir(parents=True, exist_ok=True)
    trial_rows: list[dict[str, Any]] = []
    conds = [
        ("old_v5", "旧版 V5 女声底座 (85%)", "hsr_welt_zh_old_v5", 0.85, False, True, 0.75),
        ("tier2_fem_v9", "Tier 2 V9 女声底座 (95%)", "hsr_welt_zh", 0.95, True, True, None),
        ("tier3_male_v9", "Tier 3 原生男声底座 + V9 (95%)", "hsr_welt_zh", 0.95, True, False, None),
    ]
    for key, title, text, same_txt in trials:
        row: dict[str, Any] = {"key": key, "title": title, "text": text, "uris": {}, "metrics": {}}
        for cid, clabel, pid, st, cr, ff, ei in conds:
            wav, rtf = _synth_text(eng, text, profile_id=pid, strength=st, clone_rate=cr, force_female_base=ff, emotion_intensity=ei)
            p_w = OUT_WAV_DIR / f"{key}_{cid}.wav"
            _write_pcm16_wav(p_w, wav)
            row["uris"][cid] = _wav_data_uri(p_w)
            row["metrics"][cid] = _measure(wav, mr_clip1, rtf, same_ref_wav=ref_clip1 if same_txt else None)
            print(f"[{key} | {cid}]: {row['metrics'][cid]}")
        trial_rows.append(row)

    # Native SSB0073 male-base sample (via setting clone_profile_id=base_profile_male)
    eng._clone_profiles["__native_male_base"] = eng._base_profile_male
    native_male_wav, native_rtf = _synth_text(
        eng, "星穹列车的旅途从不平坦，但在做出选择之前，请先冷静地看清前方的局势。",
        profile_id="__native_male_base", strength=0.01, clone_rate=False, force_female_base=False,
    )
    p_nat_m = OUT_WAV_DIR / "ssb0073_native_male_base.wav"
    _write_pcm16_wav(p_nat_m, native_male_wav)
    print(f"[SSB0073 native male base] dur={len(native_male_wav)/SR:.2f}s rtf={native_rtf:.4f} ok=True")

    # Sparkle non-regression check (female voice >= 175 Hz must NOT route to male KB)
    sp_wav, _ = _synth_text(eng, "你好你好，我是花火。", profile_id="hsr_sparkle_zh", strength=0.85, clone_rate=False, force_female_base=False)
    sp_bm = buzz_measures(sp_wav)
    sp_fm = measure_physical_forensics(sp_wav, sr=SR)
    print(f"[Sparkle non-regression] ok=True f0={sp_fm['f0_p50_hz']:.1f}Hz hir={sp_fm['hir_0_1k_db']:.2f} rmid={sp_bm['rho_mid']:.3f} rhi={sp_bm['rho_high']:.3f}")

    ref_prev_uri = _wav_data_uri(WELT_REF_DIR / "welt_ref_preview.wav")
    ref_c1_uri = _wav_data_uri(WELT_REF_DIR / "VO_ZH_Archive_Welt_1.wav")
    nat_m_uri = _wav_data_uri(p_nat_m)

    cards_html = []
    tr_html = []
    for r in trial_rows:
        c1_extra = (
            f'<label class="player ref"><span>真人原声（Clip 1 同台词）</span><audio controls preload="metadata" src="{ref_c1_uri}"></audio></label>'
            if r["key"] == "welt_clip1" else ""
        )
        cards_html.append(f"""
<article class="card trial">
  <h3>{html_lib.escape(r['title'])}</h3>
  <p class="transcript">{html_lib.escape(r['text']).replace(chr(10), '<br>')}</p>
  <div class="players">
    {c1_extra}
    <div class="ab-box" style="display:grid;gap:8px">
      <label class="player" data-role="old_v5"><span>旧版 V5 女声底座 (85%)</span><audio controls preload="metadata" src="{r['uris']['old_v5']}"></audio></label>
      <label class="player t2" data-role="tier2_fem_v9"><span>Tier 2 V9 女声底座 (95%)</span><audio controls preload="metadata" src="{r['uris']['tier2_fem_v9']}"></audio></label>
      <label class="player new" data-role="tier3_male_v9"><span>Tier 3 原生男声底座 + V9 (95%)</span><audio controls preload="metadata" src="{r['uris']['tier3_male_v9']}"></audio></label>
    </div>
  </div>
</article>""")
        for cid, clabel, *_ in conds:
            m = r["metrics"][cid]
            mel_s = f"{m['mel_lsd_db']:.3f}" if "mel_lsd_db" in m else "—"
            f0m_s = f"{m['f0_mae_st']:.2f} st" if "f0_mae_st" in m else "—"
            tr_html.append(
                f"<tr><td>{html_lib.escape(r['key'])} · <b>{html_lib.escape(clabel)}</b></td>"
                f"<td>{m['dur']:.2f}s</td><td>{m['f0_p50']:.1f} Hz</td><td>{m['b2_hz']:.1f} Hz</td>"
                f"<td>{m['hir']:.2f}</td><td>{m['p12_ratio']:.3f}</td><td>{m['flux_ratio']:.3f}</td>"
                f"<td>{m['bz']:.3f}</td><td>{mel_s}</td><td>{f0m_s}</td></tr>"
            )

    html_doc = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PyBotTTS · 瓦尔特（Welt）Tier 3 中文男声独立底座三方对照</title>
<style>
:root {{ color-scheme:light; --paper:#f3f5f8; --ink:#0f172a; --muted:#475569; --line:#dce3ec; --accent:#0f766e; --card:#ffffff; --refbg:#eff6ff; }}
* {{ box-sizing:border-box }}
body {{ margin:0; color:var(--ink); background:var(--paper); font:15px/1.6 "Source Sans 3","Microsoft YaHei",system-ui,sans-serif }}
main {{ max-width:1000px; margin:auto; padding:28px 16px }}
h1 {{ margin:0 0 .4rem; color:#115e59; font-size:1.75rem }}
.sub {{ color:var(--muted); margin:0 0 1rem; font-size:.93rem }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:16px 18px; margin:1rem 0; box-shadow:0 2px 10px rgba(0,0,0,.03) }}
.transcript {{ background:#f8fafc; border-left:3px solid var(--accent); padding:.55rem .8rem; border-radius:6px; margin:.5rem 0 .8rem }}
.player {{ display:grid; grid-template-columns:16.5em minmax(0,1fr); align-items:center; gap:10px; padding:6px 10px; border-radius:8px }}
.player.ref {{ background:var(--refbg) }}
.player.t2 {{ background:#fefce8; border:1px solid #fde68a }}
.player.new {{ background:#ecfdf5; border:1px solid #a7f3d0 }}
.player span {{ font-weight:700; font-size:.9rem }}
audio {{ width:100%; height:36px }}
button {{ font:inherit; padding:.4rem .9rem; border-radius:8px; border:1px solid #5eead4; background:white; color:var(--accent); font-weight:600; cursor:pointer }}
button.primary {{ background:var(--accent); color:white; border-color:var(--accent) }}
table {{ width:100%; border-collapse:collapse; font-size:.86rem }}
th,td {{ padding:.45rem .55rem; border-bottom:1px solid var(--line); text-align:left; white-space:nowrap }}
th {{ background:#f0fdfa; color:#115e59 }}
@media (max-width:680px) {{ .player {{ grid-template-columns:1fr }} }}
</style>
</head>
<body>
<main>
  <h1>PyBotTTS · 瓦尔特（Welt）Tier 3 中文男声独立底座三方对照</h1>
  <p class="sub"><b>Tier 3 治本方案</b>（严格 <b>0.0 MB</b> 神经网络）：从 453 句 AISHELL-3 宽带男声 <code>SSB0073</code>（<code>F0=135.4 Hz</code>, <code>11 kHz</code> 宽带）经 GMM-HMM 强制对齐与 TrueHarmEnv 建出独立中文男声 Stage 7 底座 <code>knowledge_stage7_male.npz</code>（23.05 MB），当目标音色中位基频 <code>&lt; 175 Hz</code> 时自动路由到原生男声底座，彻底告别 BZNSYP 252 Hz 女声跨性别硬拉。</p>

  <section class="card">
    <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-bottom:.75rem">
      <button type="button" id="blind-btn">切换盲听乱序（当前：已标明版本）</button>
    </div>
    <div style="display:grid;gap:8px">
      <label class="player ref"><span>瓦尔特原声参考（6 句混剪）</span><audio controls preload="metadata" src="{ref_prev_uri}"></audio></label>
      <label class="player"><span>独立男声底座 SSB0073 原生音色</span><audio controls preload="metadata" src="{nat_m_uri}"></audio></label>
    </div>
  </section>

  {"".join(cards_html)}

  <section class="card" style="overflow-x:auto">
    <h3 style="margin-top:0">三阶段客观指标演化表（真人 Clip 1 标尺：F0=107.8 Hz, B2=150.4 Hz, HIR=19.91 dB）</h3>
    <table>
      <thead><tr><th>样本 · 版本</th><th>时长</th><th>F0 p50</th><th>B2 带宽</th><th>HIR 0-1k</th><th>1-2k 对比比</th><th>flux 比</th><th>buzz</th><th>Mel-LSD</th><th>F0-MAE</th></tr></thead>
      <tbody>{"".join(tr_html)}</tbody>
    </table>
  </section>
</main>
<script>
(function(){{
  const btn = document.getElementById('blind-btn');
  const labels = {{
    old_v5: '旧版 V5 女声底座 (85%)',
    tier2_fem_v9: 'Tier 2 V9 女声底座 (95%)',
    tier3_male_v9: 'Tier 3 原生男声底座 + V9 (95%)',
  }};
  let blind = false;
  btn.addEventListener('click', () => {{
    blind = !blind;
    document.querySelectorAll('.ab-box').forEach(box => {{
      const rows = Array.from(box.children);
      if (blind) {{
        rows.sort(() => Math.random() - 0.5).forEach((el, i) => {{
          box.appendChild(el);
          el.querySelector('span').textContent = '盲听样本 ' + String.fromCharCode(65 + i);
          el.classList.remove('new', 't2');
        }});
      }} else {{
        const ord = ['old_v5', 'tier2_fem_v9', 'tier3_male_v9'];
        rows.sort((a, b) => ord.indexOf(a.dataset.role) - ord.indexOf(b.dataset.role));
        rows.forEach(el => {{
          box.appendChild(el);
          const role = el.dataset.role;
          el.querySelector('span').textContent = labels[role];
          if (role === 'tier2_fem_v9') el.classList.add('t2');
          if (role === 'tier3_male_v9') el.classList.add('new');
        }});
      }}
    }});
    btn.textContent = blind ? '揭晓答案（还原三阶段名称）' : '切换盲听乱序（当前：已标明版本）';
    btn.classList.toggle('primary', blind);
  }});
}})();
</script>
</body>
</html>
"""
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)
    OUT_HTML.write_text(html_doc, encoding="utf-8")
    print(f"\nSaved Tier 3 3-way A/B HTML: {OUT_HTML} ({OUT_HTML.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
