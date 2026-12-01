"""Generate self-contained offline A/B comparison HTML for Tier 3 v4 (Output-Calibrated vs C0).

Includes:
- Trial 0: Base FEMALE vs Base MALE v3 (uncalibrated) vs Base MALE v4 (calibrated)
- Trial 1 (CLIP1 - VO_ZH_Archive_Welt_1): Real Welt vs Welt C0 vs Tier 2 vs Tier 3 v3 vs Tier 3 v4
- Trials 2-3: Unseen frozen `welt_test` sentences with Real Welt vs Welt C0 vs Tier 3 v3 vs Tier 3 v4
- Trials 4-5: Unseen long monologue & story with Tier 2 vs Tier 3 v3 vs Tier 3 v4
- Full verified C0 benchmark tables from `zh_calibration_c0_report.json`.
"""

from __future__ import annotations

import html as html_lib
import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import soundfile as sf

EXP_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = EXP_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp_20_pybot_larynx.clone.build_welt_tier3_v2_ab import (
    SR,
    WELT_REF_DIR,
    _active_slice,
    _load_wav,
    _measure,
    _rms_norm,
    _wav_data_uri,
    _write_pcm16_wav,
    measure_physical_forensics,
)
from exp_20_pybot_larynx.clone.probe_english_resynthesis_gap import assemble
from exp_20_pybot_larynx.clone.profile import load_base_male_speaker_profile
from exp_20_pybot_larynx.frontend.prosody_stage7 import clear_stage7_prosody_cache
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from exp_v5_eval.metrics import check_wav_sanity, compute_spectral_distances
from pybot_webui import engine
from pybot_webui.presets import VoiceParams

V2_WAV_DIR = EXP_DIR / "samples" / "welt_tier3_v2_ab"
OUT_WAV_DIR = EXP_DIR / "samples" / "welt_tier3_v4_ab"
WELT_MANIFEST = EXP_DIR / "crossling_data" / "zh_welt_studio" / "manifest_welt_studio.json"
C0_REPORT_PATH = EXP_DIR / "samples" / "zh_calibration_c0_report.json"
OUT_HTML = REPO_ROOT.parent / "Downloads" / "welt-tier3-v4-calibrated-ab.html"


def _synth_seg(
    studio: engine.LarynxStudioEngine,
    text: str,
    *,
    profile_id: str | None,
    strength: float,
    clone_rate: bool,
    apply_zh_calibration: bool,
    force_female_base: bool = False,
    force_male_base: bool = False,
    seed: int = 123,
) -> tuple[np.ndarray, float]:
    segs = [s.strip() for s in text.splitlines() if s.strip()]
    gap = np.zeros(int(SR * 0.36), dtype=np.float64)
    chunks: list[np.ndarray] = []
    saved_mkb, saved_kb, saved_coh = studio._kb_male, studio._kb, studio._coh_phasor
    if force_female_base:
        studio._kb_male = None
    elif force_male_base and studio._kb_male is not None:
        studio._kb = studio._kb_male
        studio._coh_phasor = studio._coh_phasor_male
    import time
    t0 = time.perf_counter()
    try:
        for i, s_txt in enumerate(segs):
            vp = VoiceParams(
                preset_id="female_std",
                clone_profile_id=profile_id,
                imitation_strength=strength,
                clone_f0=True,
                clone_rate=clone_rate,
                emotion_mode="auto",
                auto_breath=True,
                seed=seed,
                target_dbfs=-20.0,
            )
            rec = studio.synthesize_segment(
                s_txt,
                vp,
                clip_id=f"v4ab_{profile_id}_{apply_zh_calibration}_{force_female_base}_{force_male_base}_{i}",
                apply_zh_calibration=apply_zh_calibration,
            )
            chunks.append(rec.samples)
            if i + 1 < len(segs):
                chunks.append(gap)
    finally:
        studio._kb_male = saved_mkb
        studio._kb = saved_kb
        studio._coh_phasor = saved_coh
    elapsed = time.perf_counter() - t0
    wav = engine.normalize_audio(np.concatenate(chunks), target_dbfs=-20.0, max_peak=0.95)
    assert check_wav_sanity(wav, SR, expected_sr=SR)["ok"]
    return wav, elapsed / max(1e-6, len(wav) / float(SR))


def _make_c0_wav(studio: engine.LarynxStudioEngine, text: str, ref_wav: np.ndarray, profile_id: str | None) -> np.ndarray:
    vp = VoiceParams(
        preset_id="female_std",
        clone_profile_id=profile_id,
        imitation_strength=0.95 if profile_id else 0.0,
        clone_f0=True,
        clone_rate=bool(profile_id),
        emotion_mode="auto",
        auto_breath=True,
        seed=123,
        target_dbfs=-20.0,
    )
    cap = []
    with patch.object(engine, "synthesize_larynx_v2", lambda ctrl, **kw: (cap.append((ctrl.copy(), kw)), synthesize_larynx_v2(ctrl, **kw))[1]):
        clip = studio.synthesize_segment(text, vp, clip_id="c0_ab", apply_zh_calibration=False)
    controls, _ = assemble(clip.samples, cap[0][0], _rms_norm(_active_slice(ref_wav, None, None), -20.0))
    c0_kw = {**cap[0][1], "subharm_strength": 0.0, "uv_level_boost_db": 0.0}
    return _rms_norm(synthesize_larynx_v2(controls["c0"], **c0_kw), -20.0)


def main() -> None:
    clear_stage7_prosody_cache()
    load_base_male_speaker_profile.cache_clear()
    studio = engine.LarynxStudioEngine()
    studio.ensure_ready()
    studio.clear_zh_calibrator_cache()

    OUT_WAV_DIR.mkdir(parents=True, exist_ok=True)
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)

    wman = json.loads(WELT_MANIFEST.read_text(encoding="utf-8"))
    test_utts = wman["test"]
    rep = json.loads(C0_REPORT_PATH.read_text(encoding="utf-8"))

    ref_clip1 = _rms_norm(_active_slice(_load_wav(WELT_REF_DIR / "VO_ZH_Archive_Welt_1.wav"), None, None), -20.0)
    mr_clip1 = measure_physical_forensics(ref_clip1, sr=SR)

    # Trial 0: Pure uncloned base comparison
    base_txt = "星穹列车的旅途从不是为了逃避过去，而是为了在浩瀚星海之中，找到守护未来的答案。"
    p_bf = V2_WAV_DIR / "trial0_base_female.wav"
    w_bf = _load_wav(p_bf)
    w_bm3, r_bm3 = _synth_seg(studio, base_txt, profile_id=None, strength=0.0, clone_rate=False, apply_zh_calibration=False, force_male_base=True)
    w_bm4, r_bm4 = _synth_seg(studio, base_txt, profile_id=None, strength=0.0, clone_rate=False, apply_zh_calibration=True, force_male_base=True)
    p_bm3 = OUT_WAV_DIR / "trial0_base_male_v3_uncal.wav"
    p_bm4 = OUT_WAV_DIR / "trial0_base_male_v4_cal.wav"
    _write_pcm16_wav(p_bm3, w_bm3)
    _write_pcm16_wav(p_bm4, w_bm4)
    m_bf = _measure(w_bf, mr_clip1, 0.0)
    m_bm3 = _measure(w_bm3, mr_clip1, r_bm3)
    m_bm4 = _measure(w_bm4, mr_clip1, r_bm4)

    # Same-text test trials (CLIP1 + 2 unseen test_utts)
    anchor_u = test_utts[0]  # VO_ZH_Archive_Welt_1
    extra_u1 = test_utts[4]
    extra_u2 = test_utts[12]

    same_cards = []
    for tag, title, u_item, include_t2 in [
        ("clip1", "1. 同文本对照 · VO_ZH_Archive_Welt_1（含 Tier 2 / C0 / v3 / v4 完整阶梯）", anchor_u, True),
        ("test_u1", f"2. 冻结测试句 · {extra_u1['id']}", extra_u1, False),
        ("test_u2", f"3. 冻结测试句 · {extra_u2['id']}", extra_u2, False),
    ]:
        txt = u_item["punct_text"]
        ref_raw, _ = sf.read(u_item["path"], dtype="float64")
        ref_act = _rms_norm(_active_slice(ref_raw, None, None), -20.0)
        p_ref = OUT_WAV_DIR / f"{tag}_real_ref.wav"
        _write_pcm16_wav(p_ref, ref_act)

        w_c0 = _make_c0_wav(studio, txt, ref_act, "hsr_welt_zh")
        p_c0 = OUT_WAV_DIR / f"{tag}_welt_c0.wav"
        _write_pcm16_wav(p_c0, w_c0)

        w_v3, r_v3 = _synth_seg(studio, txt, profile_id="hsr_welt_zh", strength=0.95, clone_rate=True, apply_zh_calibration=False)
        w_v4, r_v4 = _synth_seg(studio, txt, profile_id="hsr_welt_zh", strength=0.95, clone_rate=True, apply_zh_calibration=True)
        p_v3 = OUT_WAV_DIR / f"{tag}_tier3_v3_uncal.wav"
        p_v4 = OUT_WAV_DIR / f"{tag}_tier3_v4_cal.wav"
        _write_pcm16_wav(p_v3, w_v3)
        _write_pcm16_wav(p_v4, w_v4)

        items = [("真人原声参考", p_ref, ref_act, 0.0, False)]
        if include_t2:
            w_t2, r_t2 = _synth_seg(studio, txt, profile_id="hsr_welt_zh", strength=0.95, clone_rate=True, apply_zh_calibration=False, force_female_base=True)
            p_t2 = OUT_WAV_DIR / f"{tag}_tier2_fem.wav"
            _write_pcm16_wav(p_t2, w_t2)
            items.append(("Tier 2 · 女声底座 V9", p_t2, w_t2, r_t2, False))
        items.append(("Tier 3 v3 · Studio 男声（未校准）", p_v3, w_v3, r_v3, False))
        items.append(("Tier 3 v4 · 音素+状态输出校准（新版）", p_v4, w_v4, r_v4, True))
        items.append(("Welt C0 · 同句真人参数上限", p_c0, w_c0, 0.0, False))

        slots_html = []
        for lbl, pw, warr, rtfv, is_best in items:
            act_w = _rms_norm(_active_slice(warr, None, None), -20.0)
            m = _measure(act_w, mr_clip1, rtfv, same_ref_wav=ref_act if lbl != "真人原声参考" else None)
            vs_c0 = compute_spectral_distances(w_c0, act_w, sr=SR)["mel_lsd_db"] if lbl not in ("真人原声参考", "Welt C0 · 同句真人参数上限") else None
            sub = f"F0 {m['f0_p50']} Hz | contr {m['contr']} dB | bz {m['bz']}"
            if "mel_lsd_db" in m:
                sub += f" | <b>vs真人 {m['mel_lsd_db']} dB</b> (MCD {m['mcd_cmn_db']})"
            if vs_c0 is not None:
                sub += f" | vs C0 {vs_c0:.2f} dB"
            cls = "best" if is_best else ("ref" if "真人" in lbl or "C0" in lbl else "")
            badge = " <span class='tag new'>NEW</span>" if is_best else ""
            slots_html.append(
                f"<div class='slot {cls}'><div class='lbl'>{html_lib.escape(lbl)}{badge}</div>"
                f"<audio controls preload='metadata' src='{_wav_data_uri(pw)}'></audio>"
                f"<div class='meta'>{sub}</div></div>"
            )
        same_cards.append(f"<section class='card'><h2>{html_lib.escape(title)}</h2><p class='txt'>{html_lib.escape(txt)}</p><div class='grid'>{''.join(slots_html)}</div></section>")

    # Unseen long texts (monologue & story)
    long_cards = []
    for key, title, text in [
        ("welt_monologue", "4. 未见长独白 · 星穹列车台词风", "星穹列车的旅途从不平坦，但在做出选择之前，请先冷静地看清前方的局势。真正的力量，从来不是用来炫耀的，而是用来守护你在乎的人。"),
        ("welt_story", "5. 未见长文摘选 · 《看不见的女朋友》前两段", "有一年圣诞节，室友和女朋友约会去了，我一个人在房间里。\n我把浴室的灯打开，把热水打开，浴室里就雾气腾腾透出光亮，像一个神迹显现。"),
    ]:
        p_t2 = V2_WAV_DIR / f"{key}_tier2_fem_v9.wav"
        w_t2 = _load_wav(p_t2)
        w_v3, r_v3 = _synth_seg(studio, text, profile_id="hsr_welt_zh", strength=0.95, clone_rate=True, apply_zh_calibration=False)
        w_v4, r_v4 = _synth_seg(studio, text, profile_id="hsr_welt_zh", strength=0.95, clone_rate=True, apply_zh_calibration=True)
        p_v3 = OUT_WAV_DIR / f"{key}_tier3_v3_uncal.wav"
        p_v4 = OUT_WAV_DIR / f"{key}_tier3_v4_cal.wav"
        _write_pcm16_wav(p_v3, w_v3)
        _write_pcm16_wav(p_v4, w_v4)
        slots_html = []
        for lbl, pw, warr, rtfv, is_best in [
            ("Tier 2 · 女声底座 V9", p_t2, w_t2, 0.0, False),
            ("Tier 3 v3 · Studio 男声（未校准）", p_v3, w_v3, r_v3, False),
            ("Tier 3 v4 · 音素+状态输出校准（新版）", p_v4, w_v4, r_v4, True),
        ]:
            m = _measure(warr, mr_clip1, rtfv)
            cls = "best" if is_best else ""
            badge = " <span class='tag new'>NEW</span>" if is_best else ""
            slots_html.append(
                f"<div class='slot {cls}'><div class='lbl'>{lbl}{badge}</div>"
                f"<audio controls preload='metadata' src='{_wav_data_uri(pw)}'></audio>"
                f"<div class='meta'>时长 {m['dur']}s | F0 {m['f0_p50']} Hz | contr {m['contr']} dB | flux {m['flux']} | p12 {m['p12_ratio']} | bz {m['bz']}</div></div>"
            )
        long_cards.append(f"<section class='card'><h2>{html_lib.escape(title)}</h2><p class='txt'>{html_lib.escape(text)}</p><div class='grid'>{''.join(slots_html)}</div></section>")

    mb = rep["male_base"]["held19_strict"]
    wt = rep["welt"]["test_summary"]
    welt_rows_html = "".join(
        f"<tr class='hi'><td>{html_lib.escape(r['id'])}</td><td>{r['c0_lsd']:.2f} dB</td><td>{r['t2_lsd']:.2f} dB</td>"
        f"<td>{r['v3_lsd']:.2f} dB</td><td><b>{r['v4_lsd']:.2f} dB</b></td>"
        f"<td>{r['v3_vs_c0']:.2f} -> <b>{r['v4_vs_c0']:.2f} dB</b></td><td>{r['v3_mcd']:.2f} -> <b>{r['v4_mcd']:.2f}</b></td><td>{r['v4_bz']:.3f}</td></tr>"
        for r in rep["welt"]["rows"]
    )

    doc = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PyBot-TTS · C0 谱差校准闭环（Tier 3 v4）对比试听与评测</title>
<style>
:root {{ --bg:#0f131a; --card:#171d27; --bd:#273142; --fg:#e8edf5; --mut:#98a4b8; --acc:#4ea8ff; --good:#3ddc97; }}
body {{ margin:0; padding:24px; background:var(--bg); color:var(--fg); font:14px/1.6 system-ui,-apple-system,sans-serif; }}
.wrap {{ max-width:1200px; margin:0 auto; }}
h1 {{ margin:0 0 6px; font-size:22px; }}
.lead {{ color:var(--mut); margin:0 0 18px; }}
.kpi {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:10px; margin-bottom:18px; }}
.kbox {{ background:var(--card); border:1px solid var(--bd); border-radius:10px; padding:12px 14px; }}
.kbox b {{ display:block; font-size:18px; color:var(--good); }}
.card {{ background:var(--card); border:1px solid var(--bd); border-radius:12px; padding:16px; margin-bottom:16px; }}
.card h2 {{ margin:0 0 6px; font-size:16px; color:var(--acc); }}
.txt {{ background:#11161f; border-left:3px solid var(--acc); padding:8px 12px; margin:8px 0 12px; white-space:pre-wrap; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(240px,1fr)); gap:12px; }}
.slot {{ background:#121720; border:1px solid var(--bd); border-radius:9px; padding:10px; }}
.slot.best {{ border-color:var(--good); background:#101d19; }}
.slot.ref {{ border-color:#f6c453; }}
.lbl {{ font-weight:600; margin-bottom:6px; font-size:13px; }}
.tag.new {{ background:var(--good); color:#071912; border-radius:4px; padding:1px 6px; font-size:11px; margin-left:4px; }}
audio {{ width:100%; height:36px; }}
.meta {{ margin-top:6px; color:var(--mut); font-size:12px; }}
table {{ width:100%; border-collapse:collapse; font-size:12px; }}
th,td {{ border-bottom:1px solid var(--bd); padding:7px 8px; text-align:left; }}
th {{ color:var(--acc); background:#121720; }}
tr.hi:hover {{ background:#15202b; }}
</style></head><body><div class="wrap">
<h1>Tier 3 v4 · 按音素与声学状态拟合输出谱差（闭环 C0 差距）</h1>
<p class="lead">0.0 MB 神经网络 · 严格零文本重叠评测：新男声底座在 19 句留出集（{mb['improved']}/19 改善）从 {mb['raw_mel_lsd']} → <b>{mb['cal_mel_lsd']} dB</b>（C0 {mb['c0_mel_lsd']} dB）；瓦尔特在 15 句冻结测试集（{wt['improved_over_v3']}/15 改善）从 {wt['tier3_v3_mel_lsd']} → <b>{wt['tier3_v4_mel_lsd']} dB</b>（C0 {wt['c0_mel_lsd']} dB）。</p>
<div class="kpi">
  <div class="kbox"><span>男声底座 Mel-LSD（19句零重叠）</span><b>{mb['raw_mel_lsd']} → {mb['cal_mel_lsd']} dB ({mb['improved']}/19 改善)</b></div>
  <div class="kbox"><span>瓦尔特 Mel-LSD vs 真人（15句）</span><b>{wt['tier3_v3_mel_lsd']} → {wt['tier3_v4_mel_lsd']} dB ({wt['improved_over_v3']}/15 改善)</b></div>
  <div class="kbox"><span>瓦尔特直对 C0 误差与 MCD</span><b>{wt['v3_vs_c0_lsd']} → {wt['v4_vs_c0_lsd']} dB | MCD {wt['tier3_v3_mcd_cmn']} → {wt['tier3_v4_mcd_cmn']}</b></div>
  <div class="kbox"><span>最大谐振嗡鸣 (bz) / 花火回归差</span><b>bz {wt['max_bz']} / Sparkle {rep['welt']['sparkle_max_abs_diff']}</b></div>
</div>

<section class="card">
<h2>Trial 0 · 无克隆纯净底座对照（Base Female vs Male v3 vs Male v4 Calibrated）</h2>
<p class="txt">{html_lib.escape(base_txt)}</p>
<div class="grid">
  <div class="slot"><div class="lbl">Base FEMALE · BZNSYP Stage 7</div><audio controls src="{_wav_data_uri(p_bf)}"></audio><div class="meta">F0 {m_bf['f0_p50']} Hz | contr {m_bf['contr']} dB | bz {m_bf['bz']}</div></div>
  <div class="slot"><div class="lbl">Base MALE v3 · 纯单人未校准</div><audio controls src="{_wav_data_uri(p_bm3)}"></audio><div class="meta">F0 {m_bm3['f0_p50']} Hz | contr {m_bm3['contr']} dB | bz {m_bm3['bz']}</div></div>
  <div class="slot best"><div class="lbl">Base MALE v4 · 输出谱差校准 <span class="tag new">NEW</span></div><audio controls src="{_wav_data_uri(p_bm4)}"></audio><div class="meta">F0 {m_bm4['f0_p50']} Hz | contr {m_bm4['contr']} dB | bz {m_bm4['bz']}</div></div>
</div>
</section>

{''.join(same_cards)}
{''.join(long_cards)}

<section class="card">
<h2>15 句冻结测试集逐条 vs C0 与 Tier 2 / Tier 3 v3 数据核对（严格零重叠）</h2>
<div style="overflow-x:auto">
<table><thead><tr><th>句编号</th><th>Welt C0</th><th>Tier 2 (Fem)</th><th>Tier 3 v3 (未校准)</th><th>Tier 3 v4 (已校准)</th><th>对 C0 误差变化</th><th>MCD-CMN 变化</th><th>v4 bz</th></tr></thead>
<tbody>{welt_rows_html}</tbody></table>
</div>
</section>
</div></body></html>
"""
    OUT_HTML.write_text(doc, encoding="utf-8")
    print(f"Wrote {OUT_HTML} ({OUT_HTML.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
