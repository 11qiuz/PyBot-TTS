"""Generate self-contained offline A/B comparison HTML for Tier 3 v5 (Pure-DSP Sharp Male Base + CORAL-Viterbi).

Includes:
- Trial 0: Uncloned Male Base v3 vs Male Base v5 (Direction A) vs Real Neuvillette
- Trials 1-3: Welt (VO_ZH_Archive_Welt_1 + 2 unseen welt_test): Real vs C0 vs v3 vs v4 (blur) vs v5 (52-clip) vs v5 (6-clip)
- Trial 4: Welt long monologue (clone_rate=True): v3 vs v4 vs v5
- Trial 5: Unseen Chinese male SSB0073 (6-clip pure-audio zero-text): Real vs v3 vs v5
- Full 3-benchmark pure-DSP generalization tables from `tier3_v5_puredsp_report.json`.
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

from exp_20_pybot_larynx.acoustics import knowledge_stage7 as ks7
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
from exp_20_pybot_larynx.clone.profile import (
    extract_clone_profile_from_wavs,
    load_base_male_speaker_profile,
)
from exp_20_pybot_larynx.frontend.prosody_stage7 import clear_stage7_prosody_cache
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from exp_v5_eval.metrics import check_wav_sanity
from pybot_webui import engine
from pybot_webui.presets import VoiceParams

V4_WAV_DIR = EXP_DIR / "samples" / "welt_tier3_v4_ab"
OUT_WAV_DIR = EXP_DIR / "samples" / "welt_tier3_v5_ab"
WELT_MANIFEST = EXP_DIR / "crossling_data" / "zh_welt_studio" / "manifest_welt_studio.json"
NEU_MANIFEST = EXP_DIR / "crossling_data" / "zh_male_neuvillette" / "manifest_neuvillette.json"
NEU_ALIGN = EXP_DIR / "crossling_data" / "zh_male_neuvillette" / "alignments_neuvillette_refined.json"
SSB0073_MANIFEST = EXP_DIR / "crossling_data" / "zh_male_ssb0073" / "manifest_ssb0073.json"
REPORT_PATH = EXP_DIR / "samples" / "tier3_v5_puredsp_report.json"
OUT_HTML = REPO_ROOT.parent / "Downloads" / "welt-tier3-v5-puredsp-ab.html"


def _synth_seg(
    studio: engine.LarynxStudioEngine,
    text: str,
    *,
    profile_id: str | None,
    strength: float,
    clone_rate: bool,
    force_male_base: bool = False,
    v3_compat: bool = False,
    seed: int = 123,
) -> tuple[np.ndarray, float]:
    segs = [s.strip() for s in text.splitlines() if s.strip()]
    gap = np.zeros(int(SR * 0.36), dtype=np.float64)
    chunks: list[np.ndarray] = []
    saved_kb, saved_coh = studio._kb, studio._coh_phasor
    prof = studio.get_clone_profile(profile_id) if profile_id else None
    saved_pool = prof.voiced_pool if prof is not None else None
    orig_builder = ks7.build_stage7_control

    if force_male_base and studio._kb_male is not None:
        studio._kb = studio._kb_male
        studio._coh_phasor = studio._coh_phasor_male
    if v3_compat and prof is not None:
        prof.voiced_pool = None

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
            if v3_compat:
                def _v3_builder(ctx, f0_hz, voiced, knowledge, **kw):
                    kw.setdefault("taper_vec", ks7.SMALL_KB_TAPER_28)
                    kw.setdefault("contrast_bell_peak", 0.22)
                    kw.setdefault("gv_strength", 0.24)
                    return orig_builder(ctx, f0_hz, voiced, knowledge, **kw)

                with patch("pybot_webui.crossling.build_stage7_control", side_effect=_v3_builder):
                    rec = studio.synthesize_segment(
                        s_txt, vp, clip_id=f"v5ab_{profile_id}_{v3_compat}_{i}", apply_zh_calibration=False,
                    )
            else:
                rec = studio.synthesize_segment(
                    s_txt, vp, clip_id=f"v5ab_{profile_id}_{v3_compat}_{i}", apply_zh_calibration=False,
                )
            chunks.append(rec.samples)
            if i + 1 < len(segs):
                chunks.append(gap)
    finally:
        if prof is not None:
            prof.voiced_pool = saved_pool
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
        clip = studio.synthesize_segment(text, vp, clip_id="c0_v5ab", apply_zh_calibration=False)
    controls, _ = assemble(clip.samples, cap[0][0], _rms_norm(_active_slice(ref_wav, None, None), -20.0))
    c0_kw = {**cap[0][1], "subharm_strength": 0.0, "uv_level_boost_db": 0.0}
    w = _rms_norm(synthesize_larynx_v2(controls["c0"], **c0_kw), -20.0)
    assert check_wav_sanity(w, SR, expected_sr=SR)["ok"]
    return w


def _slot_html(label: str, wav_path: Path, wav_arr: np.ndarray, mr_ref: dict, rtf: float, *, same_ref: np.ndarray | None = None, cls: str = "", badge: str = "") -> str:
    m = _measure(_rms_norm(_active_slice(wav_arr, None, None), -20.0), mr_ref, rtf, same_ref_wav=same_ref)
    meta = f"F0 {m['f0_p50']} Hz | B2 {m['b2_hz']} Hz | vsep {m['vsep']:.4f} | contr {m['contr']} dB | flux {m['flux']} | bz {m['bz']}"
    if "mel_lsd_db" in m:
        meta += f" | vs真人 {m['mel_lsd_db']} dB"
    return (
        f"<div class='slot {cls}'><div class='lbl'>{html_lib.escape(label)}{badge}</div>"
        f"<audio controls preload='metadata' src='{_wav_data_uri(wav_path)}'></audio>"
        f"<div class='meta'>{meta}</div></div>"
    )


def _fmt_bench_row(name: str, r: dict[str, Any], highlight: bool = False) -> str:
    cls = " class='hi'" if highlight else ""
    gal = f"{r['gal_d']:.3f}" if "gal_d" in r else "—"
    lsd = f"{r['mel_lsd_db']:.3f}" if "mel_lsd_db" in r else "—"
    return (
        f"<tr{cls}><td>{html_lib.escape(name)}</td>"
        f"<td><b>{r['b2_hz']:.1f} Hz</b></td><td>{r['vsep']:.4f}</td><td>{r['dsep']:.4f}</td>"
        f"<td>{r['contr']:.2f}</td><td>{r['flux']:.2f}</td><td>{r['bz']:.3f}</td>"
        f"<td>{r.get('v_step', 0.0):.4f}</td><td>{gal}</td><td>{lsd}</td><td>{r.get('rtf', 0.0):.3f}</td></tr>"
    )


def main() -> None:
    clear_stage7_prosody_cache()
    load_base_male_speaker_profile.cache_clear()
    studio = engine.LarynxStudioEngine()
    studio.ensure_ready()

    OUT_WAV_DIR.mkdir(parents=True, exist_ok=True)
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)

    wman = json.loads(WELT_MANIFEST.read_text(encoding="utf-8"))
    w6_prof = extract_clone_profile_from_wavs([Path(r["path"]) for r in wman["enroll"][:6]], name="Welt-6shot", profile_id="ab_welt_6shot")
    studio._clone_profiles["ab_welt_6shot"] = w6_prof
    test_utts = wman["test"]

    ref_clip1 = _rms_norm(_active_slice(_load_wav(WELT_REF_DIR / "VO_ZH_Archive_Welt_1.wav"), None, None), -20.0)
    mr_clip1 = measure_physical_forensics(ref_clip1, sr=SR)

    # Trial 0: Uncloned Male Base v3 vs v5 vs Real Neuvillette heldout
    nman = {u["id"]: u for u in json.loads(NEU_MANIFEST.read_text(encoding="utf-8"))["utterances"]}
    nalign = json.loads(NEU_ALIGN.read_text(encoding="utf-8"))
    held_uid = sorted(nalign["zh_heldout"].keys())[0]
    neu_item = nman[held_uid]
    neu_ref = _rms_norm(_active_slice(_load_wav(Path(neu_item["path"])), None, None), -20.0)
    p_t0_ref = OUT_WAV_DIR / "t0_neu_real.wav"
    _write_pcm16_wav(p_t0_ref, neu_ref)
    w_bm3, r_bm3 = _synth_seg(studio, neu_item["punct_text"], profile_id=None, strength=0.0, clone_rate=False, force_male_base=True, v3_compat=True)
    w_bm5, r_bm5 = _synth_seg(studio, neu_item["punct_text"], profile_id=None, strength=0.0, clone_rate=False, force_male_base=True, v3_compat=False)
    p_bm3 = OUT_WAV_DIR / "t0_base_male_v3.wav"
    p_bm5 = OUT_WAV_DIR / "t0_base_male_v5.wav"
    _write_pcm16_wav(p_bm3, w_bm3)
    _write_pcm16_wav(p_bm5, w_bm5)
    t0_slots = "".join([
        _slot_html("真人原声 · 那维莱特 (heldout)", p_t0_ref, neu_ref, mr_clip1, 0.0, cls="ref"),
        _slot_html("Base Male v3 (旧 Taper 平滑)", p_bm3, w_bm3, mr_clip1, r_bm3, same_ref=neu_ref),
        _slot_html("Base Male v5 · 保峰动态版", p_bm5, w_bm5, mr_clip1, r_bm5, same_ref=neu_ref, cls="best", badge=" <span class='tag new'>DSP NEW</span>"),
    ])

    # Trials 1-3: Welt (VO_ZH_Archive_Welt_1 + 2 unseen welt_test)
    same_cards = []
    for tag, title, u_item in [
        ("clip1", "Trial 1 · 瓦尔特自我介绍 (VO_ZH_Archive_Welt_1)", test_utts[0]),
        ("test_u1", f"Trial 2 · 冻结未见测试句 ({test_utts[4]['id']})", test_utts[4]),
        ("test_u2", f"Trial 3 · 冻结未见测试句 ({test_utts[12]['id']})", test_utts[12]),
    ]:
        txt = u_item["punct_text"]
        ref_act = _rms_norm(_active_slice(_load_wav(Path(u_item["path"])), None, None), -20.0)
        p_ref = OUT_WAV_DIR / f"{tag}_real_ref.wav"
        _write_pcm16_wav(p_ref, ref_act)
        w_c0 = _make_c0_wav(studio, txt, ref_act, "hsr_welt_zh")
        p_c0 = OUT_WAV_DIR / f"{tag}_welt_c0.wav"
        _write_pcm16_wav(p_c0, w_c0)

        w_v3, r_v3 = _synth_seg(studio, txt, profile_id="hsr_welt_zh", strength=0.95, clone_rate=True, v3_compat=True)
        w_v52, r_v52 = _synth_seg(studio, txt, profile_id="hsr_welt_zh", strength=0.95, clone_rate=True, v3_compat=False)
        w_v6, r_v6 = _synth_seg(studio, txt, profile_id="ab_welt_6shot", strength=0.95, clone_rate=True, v3_compat=False)
        p_v3 = OUT_WAV_DIR / f"{tag}_v3.wav"
        p_v52 = OUT_WAV_DIR / f"{tag}_v5_52shot.wav"
        p_v6 = OUT_WAV_DIR / f"{tag}_v5_6shot.wav"
        _write_pcm16_wav(p_v3, w_v3)
        _write_pcm16_wav(p_v52, w_v52)
        _write_pcm16_wav(p_v6, w_v6)

        slots = [_slot_html("真人原声参考", p_ref, ref_act, mr_clip1, 0.0, cls="ref")]
        slots.append(_slot_html("Tier 3 v3 · 旧码本平均基线", p_v3, w_v3, mr_clip1, r_v3, same_ref=ref_act))
        p_v4_src = V4_WAV_DIR / f"{tag}_tier3_v4_cal.wav"
        if p_v4_src.exists():
            w_v4 = _load_wav(p_v4_src)
            p_v4 = OUT_WAV_DIR / f"{tag}_v4_blur.wav"
            _write_pcm16_wav(p_v4, w_v4)
            slots.append(_slot_html("Tier 3 v4 · Ridge 糊化对照（已撤回）", p_v4, w_v4, mr_clip1, 0.0, same_ref=ref_act, cls="warn"))
        slots.append(_slot_html("Tier 3 v5 · CORAL-Viterbi 52句纯音频池", p_v52, w_v52, mr_clip1, r_v52, same_ref=ref_act, cls="best", badge=" <span class='tag new'>52-SHOT</span>"))
        slots.append(_slot_html("Tier 3 v5 · CORAL-Viterbi 仅6句纯音频", p_v6, w_v6, mr_clip1, r_v6, same_ref=ref_act, cls="best", badge=" <span class='tag few'>6-SHOT</span>"))
        slots.append(_slot_html("Welt C0 · 同句真人参数上限", p_c0, w_c0, mr_clip1, 0.0, same_ref=ref_act, cls="ref"))
        same_cards.append(f"<section class='card'><h2>{html_lib.escape(title)}</h2><p class='txt'>{html_lib.escape(txt)}</p><div class='grid'>{''.join(slots)}</div></section>")

    # Trial 4: Welt long monologue
    mono_txt = "星穹列车的旅途从不平坦，但在做出选择之前，请先冷静地看清前方的局势。真正的力量，从来不是用来炫耀的，而是用来守护你在乎的人。"
    w_mv3, r_mv3 = _synth_seg(studio, mono_txt, profile_id="hsr_welt_zh", strength=0.95, clone_rate=True, v3_compat=True)
    w_mv5, r_mv5 = _synth_seg(studio, mono_txt, profile_id="hsr_welt_zh", strength=0.95, clone_rate=True, v3_compat=False)
    p_mv3 = OUT_WAV_DIR / "t4_mono_v3.wav"
    p_mv5 = OUT_WAV_DIR / "t4_mono_v5.wav"
    _write_pcm16_wav(p_mv3, w_mv3)
    _write_pcm16_wav(p_mv5, w_mv5)
    t4_slots = [_slot_html("Tier 3 v3 · 旧码本平均基线", p_mv3, w_mv3, mr_clip1, r_mv3)]
    p_mv4_src = V4_WAV_DIR / "welt_monologue_tier3_v4_cal.wav"
    if p_mv4_src.exists():
        w_mv4 = _load_wav(p_mv4_src)
        p_mv4 = OUT_WAV_DIR / "t4_mono_v4_blur.wav"
        _write_pcm16_wav(p_mv4, w_mv4)
        t4_slots.append(_slot_html("Tier 3 v4 · Ridge 糊化对照（已撤回）", p_mv4, w_mv4, mr_clip1, 0.0, cls="warn"))
    t4_slots.append(_slot_html("Tier 3 v5 · CORAL-Viterbi 52句", p_mv5, w_mv5, mr_clip1, r_mv5, cls="best", badge=" <span class='tag new'>DSP NEW</span>"))

    # Trial 5: Unseen Chinese male SSB0073 (6-clip pure audio -> unseen test)
    m73 = json.loads(SSB0073_MANIFEST.read_text(encoding="utf-8"))["utterances"]
    s73_enr = m73[:6]
    s73_prof = extract_clone_profile_from_wavs([Path(r["path"]) for r in s73_enr], name="SSB0073-6shot", profile_id="ab_ssb0073_6")
    studio._clone_profiles["ab_ssb0073_6"] = s73_prof
    s73_item = [r for r in m73[200:] if r["text"] not in {x["text"] for x in s73_enr}][2]
    s73_ref = _rms_norm(_active_slice(_load_wav(Path(s73_item["path"])), None, None), -20.0)
    w_s3, r_s3 = _synth_seg(studio, s73_item["text"], profile_id="ab_ssb0073_6", strength=0.95, clone_rate=True, v3_compat=True)
    w_s5, r_s5 = _synth_seg(studio, s73_item["text"], profile_id="ab_ssb0073_6", strength=0.95, clone_rate=True, v3_compat=False)
    p_sref = OUT_WAV_DIR / "t5_ssb0073_real.wav"
    p_s3 = OUT_WAV_DIR / "t5_ssb0073_v3.wav"
    p_s5 = OUT_WAV_DIR / "t5_ssb0073_v5.wav"
    _write_pcm16_wav(p_sref, s73_ref)
    _write_pcm16_wav(p_s3, w_s3)
    _write_pcm16_wav(p_s5, w_s5)
    t5_slots = "".join([
        _slot_html("真人原声 · SSB0073 (未见测试句)", p_sref, s73_ref, mr_clip1, 0.0, cls="ref"),
        _slot_html("Tier 3 v3 · 6句旧码本基线", p_s3, w_s3, mr_clip1, r_s3, same_ref=s73_ref),
        _slot_html("Tier 3 v5 · 6句零文本 CORAL-Viterbi", p_s5, w_s5, mr_clip1, r_s5, same_ref=s73_ref, cls="best", badge=" <span class='tag new'>ZERO-TEXT</span>"),
    ])

    rep = json.loads(REPORT_PATH.read_text(encoding="utf-8")) if REPORT_PATH.exists() else {}
    b1 = rep.get("benchmark1_base_male_held20", {})
    b2 = rep.get("benchmark2_welt_test15", {})
    b3 = rep.get("benchmark3_unseen_zh_males", {})

    table_rows = []
    for k, lbl, hi in [("real", "B1 · Real Neuvillette (held20)", False), ("c0", "B1 · C0 上限", False), ("v3", "B1 · Base Male v3", False), ("v5", "B1 · Base Male v5 (保峰版)", True)]:
        if k in b1:
            table_rows.append(_fmt_bench_row(lbl, b1[k], highlight=hi))
    for k, lbl, hi in [("real", "B2 · Real Welt (test15)", False), ("c0", "B2 · Welt C0 上限", False), ("v3", "B2 · Welt v3 (旧码本)", False), ("v5_52shot", "B2 · Welt v5 (52句纯音频池)", True), ("v5_6shot", "B2 · Welt v5 (6句纯音频零文本)", True)]:
        if k in b2:
            table_rows.append(_fmt_bench_row(lbl, b2[k], highlight=hi))
    if "benchmark2_welt_v4_saved_3utts" in rep:
        table_rows.append(_fmt_bench_row("B2 · Welt v4 (已撤回 Ridge 糊化 · 3句)", rep["benchmark2_welt_v4_saved_3utts"], highlight=False))
    for spk in ("SSB0073", "SSB0139"):
        if spk in b3:
            for k, lbl, hi in [("real", f"B3 {spk} · Real (10句)", False), ("v3", f"B3 {spk} · 6-shot v3", False), ("v5", f"B3 {spk} · 6-shot v5 CORAL-Viterbi", True)]:
                if k in b3[spk]:
                    table_rows.append(_fmt_bench_row(lbl, b3[spk][k], highlight=hi))

    doc = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PyBot-TTS · Tier 3 v5 纯 DSP 可扩展架构（保峰男声底座 + 全帧池 CORAL-Viterbi）</title>
<style>
:root {{ --bg:#0f131a; --card:#171d27; --bd:#273142; --fg:#e8edf5; --mut:#98a4b8; --acc:#4ea8ff; --good:#3ddc97; --warn:#ff7b72; --few:#b392f0; }}
body {{ margin:0; padding:24px; background:var(--bg); color:var(--fg); font:14px/1.6 system-ui,-apple-system,sans-serif; }}
.wrap {{ max-width:1280px; margin:0 auto; }}
h1 {{ margin:0 0 6px; font-size:22px; }}
.lead {{ color:var(--mut); margin:0 0 18px; }}
.card {{ background:var(--card); border:1px solid var(--bd); border-radius:12px; padding:16px; margin-bottom:16px; }}
.card h2 {{ margin:0 0 6px; font-size:16px; color:var(--acc); }}
.txt {{ background:#11161f; border-left:3px solid var(--acc); padding:8px 12px; margin:8px 0 12px; white-space:pre-wrap; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(240px,1fr)); gap:12px; }}
.slot {{ background:#121720; border:1px solid var(--bd); border-radius:9px; padding:10px; }}
.slot.best {{ border-color:var(--good); background:#101d19; }}
.slot.ref {{ border-color:#f6c453; }}
.slot.warn {{ border-color:var(--warn); background:#231317; }}
.lbl {{ font-weight:600; margin-bottom:6px; font-size:13px; }}
.tag.new {{ background:var(--good); color:#071912; border-radius:4px; padding:1px 6px; font-size:11px; margin-left:4px; }}
.tag.few {{ background:var(--few); color:#130b24; border-radius:4px; padding:1px 6px; font-size:11px; margin-left:4px; }}
audio {{ width:100%; height:36px; }}
.meta {{ margin-top:6px; color:var(--mut); font-size:12px; }}
table {{ width:100%; border-collapse:collapse; font-size:12px; }}
th,td {{ border-bottom:1px solid var(--bd); padding:7px 8px; text-align:left; }}
th {{ color:var(--acc); background:#121720; }}
tr.hi {{ background:#11231c; }}
</style></head><body><div class="wrap">
<h1>Tier 3 v5 · 严格 0.0 MB ML 纯 DSP 可扩展架构（零目标文本 + 零糊化标定）</h1>
<p class="lead">彻底撤回 v4 L2 Ridge 糊化标定（曾把 B2 拖糊到 315–345 Hz），改为：① 男声底座高频倒谱保峰（仅 cep[0:8] 柔和融合 Ridge，cep[8:64] 保留真实单实例峰形与动态）；② 中文克隆端全量有声帧池 + CORAL 协方差对齐 + 连续斜率 Viterbi DP（纯音频、零目标文本，3–52 句即插即用）。</p>

<section class="card">
<h2>Trial 0 · 无克隆纯净男声底座对照（那维莱特 heldout 首句）</h2>
<p class="txt">{html_lib.escape(neu_item['punct_text'])}</p>
<div class="grid">{t0_slots}</div>
</section>

{''.join(same_cards)}

<section class="card">
<h2>Trial 4 · 瓦尔特未见长独白（clone_rate=True）</h2>
<p class="txt">{html_lib.escape(mono_txt)}</p>
<div class="grid">{''.join(t4_slots)}</div>
</section>

<section class="card">
<h2>Trial 5 · 泛化盲测：未见中文男声 SSB0073（仅 6 句纯音频零文本建档）</h2>
<p class="txt">{html_lib.escape(s73_item['text'])}</p>
<div class="grid">{t5_slots}</div>
</section>

<section class="card">
<h2>三路泛化评测总表（Neuvillette held20 · Welt test15 · 未见男声 SSB0073 / SSB0139）</h2>
<div style="overflow-x:auto">
<table><thead><tr><th>条件</th><th>B2 带宽 (越窄越清晰)</th><th>vsep</th><th>dsep</th><th>contr</th><th>flux</th><th>bz 嗡鸣</th><th>v_step</th><th>gal_d (认人距离)</th><th>Mel-LSD</th><th>RTF</th></tr></thead>
<tbody>{''.join(table_rows)}</tbody></table>
</div>
</section>
</div></body></html>
"""
    OUT_HTML.write_text(doc, encoding="utf-8")
    print(f"Wrote {OUT_HTML} ({OUT_HTML.stat().st_size / 1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
