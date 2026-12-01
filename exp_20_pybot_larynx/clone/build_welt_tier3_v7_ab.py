"""Generate self-contained offline A/B comparison HTML + 3-benchmark JSON for Tier 3 v7.

Tier 3 v7 resolves the structural clarity gap vs C0:
1. TrueHarmEnv (`analyze_true_harmonic_env`, `is_trueenv=True`) eliminates `±0.5*F0` boxcar smoothing.
2. High-resolution temporal binning (`8` onset bins / `14` final bins) preserves fast formant transitions.
3. Broadcast studio condenser presence EQ corrects AISHELL-3's dark room-mic roll-off (`-6.9 dB/oct`).
4. Eliminates `bap[0]` double-boost (`husky_bap0_boost`) inside `v9_coral_viterbi` (`0.461 -> 0.185`).
"""

from __future__ import annotations

import html as html_lib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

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
    _write_pcm16_wav,
    measure_physical_forensics,
)
from exp_20_pybot_larynx.clone.build_welt_tier3_v5_ab import (
    _fmt_bench_row,
    _make_c0_wav,
    _slot_html,
    _synth_seg,
)
from exp_20_pybot_larynx.clone.build_welt_tier3_v6_ab import _agg_metrics
from exp_20_pybot_larynx.clone.profile import (
    extract_clone_profile_from_wavs,
    load_base_male_speaker_profile,
)
from exp_20_pybot_larynx.frontend.prosody_stage7 import clear_stage7_prosody_cache
from pybot_webui import engine

V6_WAV_DIR = EXP_DIR / "samples" / "welt_tier3_v6_ab"
V6_REPORT_PATH = EXP_DIR / "samples" / "tier3_v6_broadcast_report.json"
OUT_WAV_DIR = EXP_DIR / "samples" / "welt_tier3_v7_ab"
WELT_MANIFEST = EXP_DIR / "crossling_data" / "zh_welt_studio" / "manifest_welt_studio.json"
BCAST_MANIFEST = EXP_DIR / "crossling_data" / "zh_male_broadcast" / "manifest_broadcast.json"
SSB0073_MANIFEST = EXP_DIR / "crossling_data" / "zh_male_ssb0073" / "manifest_ssb0073.json"
REPORT_PATH = EXP_DIR / "samples" / "tier3_v7_trueenv_report.json"
OUT_HTML = REPO_ROOT.parent / "Downloads" / "welt-tier3-v7-trueenv-ab.html"


def _synth_tier2_female(studio: engine.LarynxStudioEngine, txt: str, pid: str, strength: float = 0.95) -> tuple[np.ndarray, float]:
    saved_m = studio._kb_male
    studio._kb_male = None
    try:
        return _synth_seg(studio, txt, profile_id=pid, strength=strength, clone_rate=True, force_male_base=False)
    finally:
        studio._kb_male = saved_m


def main() -> None:
    clear_stage7_prosody_cache()
    load_base_male_speaker_profile.cache_clear()

    studio = engine.LarynxStudioEngine()
    studio.ensure_ready()

    OUT_WAV_DIR.mkdir(parents=True, exist_ok=True)
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)

    wman = json.loads(WELT_MANIFEST.read_text(encoding="utf-8"))
    w6_prof = extract_clone_profile_from_wavs(
        [Path(r["path"]) for r in wman["enroll"][:6]], name="Welt-6shot", profile_id="ab7_welt_6shot"
    )
    studio._clone_profiles["ab7_welt_6shot"] = w6_prof
    test_utts = wman["test"]

    ref_clip1 = _rms_norm(_active_slice(_load_wav(WELT_REF_DIR / "VO_ZH_Archive_Welt_1.wav"), None, None), -20.0)
    mr_clip1 = measure_physical_forensics(ref_clip1, sr=SR)

    # Trial 0: Broadcast Male Base v7 (TrueHarmEnv + 8/14 bins + Studio EQ) vs old v6 vs Real Anchor held30
    bman = json.loads(BCAST_MANIFEST.read_text(encoding="utf-8"))
    b_held_set = set(bman["held30_ids"])
    b_held_items = [u for u in bman["utterances"] if u["id"] in b_held_set]
    anchor_held = [u for u in b_held_items if u["speaker"] == bman.get("anchor_speaker", "SSB1863")][0]
    anchor_ref = _rms_norm(_active_slice(_load_wav(Path(anchor_held["path"])), None, None), -20.0)
    p_t0_ref = OUT_WAV_DIR / "t0_ssb1863_real.wav"
    _write_pcm16_wav(p_t0_ref, anchor_ref)

    w_bv7, r_bv7 = _synth_seg(
        studio, anchor_held["punct_text"], profile_id=None, strength=0.0, clone_rate=False, force_male_base=True
    )
    p_bv7 = OUT_WAV_DIR / "t0_base_male_v7.wav"
    _write_pcm16_wav(p_bv7, w_bv7)
    t0_slots = [
        _slot_html(f"真人原声 · 主播 {anchor_held['speaker']} (held30)", p_t0_ref, anchor_ref, mr_clip1, 0.0, cls="ref"),
    ]
    p_old_bv6 = V6_WAV_DIR / "t0_base_male_v6.wav"
    if p_old_bv6.exists():
        w_old6 = _load_wav(p_old_bv6)
        p_t0_old6 = OUT_WAV_DIR / "t0_old_v6_base.wav"
        _write_pcm16_wav(p_t0_old6, w_old6)
        t0_slots.append(_slot_html("旧 v6 底座 (analyze_v9 4/6-bin · 偏暗)", p_t0_old6, w_old6, mr_clip1, 0.0, same_ref=anchor_ref, cls="warn"))
    t0_slots.append(
        _slot_html(
            "新 v7 播音底座 · TrueHarmEnv 8/14-bin + 棚录高频补偿",
            p_bv7, w_bv7, mr_clip1, r_bv7, same_ref=anchor_ref, cls="best",
            badge=" <span class='tag new'>TRUEENV v7</span>",
        )
    )

    # Trials 1-3: Welt (VO_ZH_Archive_Welt_1 + 2 unseen welt_test utterances)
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

        w_base, r_base = _synth_seg(studio, txt, profile_id=None, strength=0.0, clone_rate=False, force_male_base=True)
        w_t2, r_t2 = _synth_tier2_female(studio, txt, "hsr_welt_zh")
        w_52, r_52 = _synth_seg(studio, txt, profile_id="hsr_welt_zh", strength=0.95, clone_rate=True)
        w_6, r_6 = _synth_seg(studio, txt, profile_id="ab7_welt_6shot", strength=0.95, clone_rate=True)
        p_base = OUT_WAV_DIR / f"{tag}_v7_base.wav"
        p_t2 = OUT_WAV_DIR / f"{tag}_tier2_fem.wav"
        p_52 = OUT_WAV_DIR / f"{tag}_v7_52shot.wav"
        p_6 = OUT_WAV_DIR / f"{tag}_v7_6shot.wav"
        _write_pcm16_wav(p_base, w_base)
        _write_pcm16_wav(p_t2, w_t2)
        _write_pcm16_wav(p_52, w_52)
        _write_pcm16_wav(p_6, w_6)

        slots = [_slot_html("真人原声参考", p_ref, ref_act, mr_clip1, 0.0, cls="ref")]
        slots.append(_slot_html("无克隆 v7 播音男声底座", p_base, w_base, mr_clip1, r_base, same_ref=ref_act))
        slots.append(_slot_html("Tier 2 · 女声底座克隆对照", p_t2, w_t2, mr_clip1, r_t2, same_ref=ref_act))
        p_v6_src = V6_WAV_DIR / f"{tag}_v6_52shot.wav"
        if p_v6_src.exists():
            w_v6 = _load_wav(p_v6_src)
            p_v6 = OUT_WAV_DIR / f"{tag}_old_v6_52shot.wav"
            _write_pcm16_wav(p_v6, w_v6)
            slots.append(_slot_html("旧 v6 · analyze_v9 + bap0=0.461 偏闷对照", p_v6, w_v6, mr_clip1, 0.0, same_ref=ref_act, cls="warn"))
        slots.append(_slot_html("Tier 3 v7 · TrueHarmEnv 8/14-bin 52句", p_52, w_52, mr_clip1, r_52, same_ref=ref_act, cls="best", badge=" <span class='tag new'>52-SHOT</span>"))
        slots.append(_slot_html("Tier 3 v7 · TrueHarmEnv 仅6句纯音频", p_6, w_6, mr_clip1, r_6, same_ref=ref_act, cls="best", badge=" <span class='tag few'>6-SHOT</span>"))
        slots.append(_slot_html("Welt C0 · 同句真人参数上限", p_c0, w_c0, mr_clip1, 0.0, same_ref=ref_act, cls="ref"))
        same_cards.append(f"<section class='card'><h2>{html_lib.escape(title)}</h2><p class='txt'>{html_lib.escape(txt)}</p><div class='grid'>{''.join(slots)}</div></section>")

    # Trial 4: Welt long monologue
    mono_txt = "星穹列车的旅途从不平坦，但在做出选择之前，请先冷静地看清前方的局势。真正的力量，从来不是用来炫耀的，而是用来守护你在乎的人。"
    w_mbase, r_mbase = _synth_seg(studio, mono_txt, profile_id=None, strength=0.0, clone_rate=False, force_male_base=True)
    w_m52, r_m52 = _synth_seg(studio, mono_txt, profile_id="hsr_welt_zh", strength=0.95, clone_rate=True)
    w_m6, r_m6 = _synth_seg(studio, mono_txt, profile_id="ab7_welt_6shot", strength=0.95, clone_rate=True)
    p_mbase = OUT_WAV_DIR / "t4_mono_v7_base.wav"
    p_m52 = OUT_WAV_DIR / "t4_mono_v7_52shot.wav"
    p_m6 = OUT_WAV_DIR / "t4_mono_v7_6shot.wav"
    _write_pcm16_wav(p_mbase, w_mbase)
    _write_pcm16_wav(p_m52, w_m52)
    _write_pcm16_wav(p_m6, w_m6)
    t4_slots = [_slot_html("无克隆 v7 播音底座", p_mbase, w_mbase, mr_clip1, r_mbase)]
    p_mv6_src = V6_WAV_DIR / "t4_mono_v6_52shot.wav"
    if p_mv6_src.exists():
        w_mv6 = _load_wav(p_mv6_src)
        p_mv6 = OUT_WAV_DIR / "t4_mono_old_v6.wav"
        _write_pcm16_wav(p_mv6, w_mv6)
        t4_slots.append(_slot_html("旧 v6 · 52句偏闷对照", p_mv6, w_mv6, mr_clip1, 0.0, cls="warn"))
    t4_slots.append(_slot_html("Tier 3 v7 · 52句纯音频长独白", p_m52, w_m52, mr_clip1, r_m52, cls="best", badge=" <span class='tag new'>52-SHOT</span>"))
    t4_slots.append(_slot_html("Tier 3 v7 · 仅6句纯音频长独白", p_m6, w_m6, mr_clip1, r_m6, cls="best", badge=" <span class='tag few'>6-SHOT</span>"))

    # Trial 5: Unseen Chinese male SSB0073 (6-shot pure audio -> fluent unseen sentence >=12 chars)
    m73 = json.loads(SSB0073_MANIFEST.read_text(encoding="utf-8"))["utterances"]
    s73_enr = m73[:6]
    s73_prof = extract_clone_profile_from_wavs(
        [Path(r["path"]) for r in s73_enr], name="SSB0073-6shot", profile_id="ab7_ssb0073_6"
    )
    studio._clone_profiles["ab7_ssb0073_6"] = s73_prof
    s73_cands = [r for r in m73[150:] if len(r["text"]) >= 12 and r["text"] not in {x["text"] for x in s73_enr}]
    s73_item = s73_cands[0]
    s73_ref = _rms_norm(_active_slice(_load_wav(Path(s73_item["path"])), None, None), -20.0)
    w_s7, r_s7 = _synth_seg(studio, s73_item["text"], profile_id="ab7_ssb0073_6", strength=0.95, clone_rate=True)
    p_sref = OUT_WAV_DIR / "t5_ssb0073_real.wav"
    p_s7 = OUT_WAV_DIR / "t5_ssb0073_v7.wav"
    _write_pcm16_wav(p_sref, s73_ref)
    _write_pcm16_wav(p_s7, w_s7)
    t5_slots = [_slot_html("真人原声 · SSB0073 (未见长句)", p_sref, s73_ref, mr_clip1, 0.0, cls="ref")]
    p_s6_src = V6_WAV_DIR / "t5_ssb0073_v6.wav"
    if p_s6_src.exists():
        w_s6 = _load_wav(p_s6_src)
        p_s6 = OUT_WAV_DIR / "t5_ssb0073_old_v6.wav"
        _write_pcm16_wav(p_s6, w_s6)
        t5_slots.append(_slot_html("旧 v6 · 6句零文本对照", p_s6, w_s6, mr_clip1, 0.0, same_ref=s73_ref, cls="warn"))
    t5_slots.append(
        _slot_html("Tier 3 v7 · TrueHarmEnv 6句零文本盲测", p_s7, w_s7, mr_clip1, r_s7, same_ref=s73_ref, cls="best", badge=" <span class='tag new'>ZERO-TEXT</span>")
    )

    # Trial 6: Sparkle female clone zero-regression sanity check
    sparkle_txt = "你好，欢迎来到星穹列车。"
    sp_prof = studio.get_clone_profile("hsr_sparkle_zh")
    assert sp_prof is not None, "Expected hsr_sparkle_zh clone profile"
    w_sp, r_sp = _synth_seg(studio, sparkle_txt, profile_id="hsr_sparkle_zh", strength=0.90, clone_rate=True, seed=42)
    p_sp = OUT_WAV_DIR / "sparkle_v7_check.wav"
    _write_pcm16_wav(p_sp, w_sp)
    sp_m = _measure(_rms_norm(_active_slice(w_sp, None, None), -20.0), mr_clip1, r_sp)

    # Benchmarks 1-3
    b1_real, b1_v7 = [], []
    for u in b_held_items[:15]:
        ra = _rms_norm(_active_slice(_load_wav(Path(u["path"])), None, None), -20.0)
        ws, rs = _synth_seg(studio, u["punct_text"], profile_id=None, strength=0.0, clone_rate=False, force_male_base=True)
        b1_real.append(_measure(ra, mr_clip1, 0.0))
        b1_v7.append(_measure(_rms_norm(_active_slice(ws, None, None), -20.0), mr_clip1, rs, same_ref_wav=ra))

    b2_real, b2_c0, b2_v7_52, b2_v7_6 = [], [], [], []
    for u in test_utts[:15]:
        txt = u["punct_text"]
        ra = _rms_norm(_active_slice(_load_wav(Path(u["path"])), None, None), -20.0)
        wc0 = _make_c0_wav(studio, txt, ra, "hsr_welt_zh")
        w52, r52 = _synth_seg(studio, txt, profile_id="hsr_welt_zh", strength=0.95, clone_rate=True)
        w6, r6 = _synth_seg(studio, txt, profile_id="ab7_welt_6shot", strength=0.95, clone_rate=True)
        b2_real.append(_measure(ra, mr_clip1, 0.0))
        b2_c0.append(_measure(_rms_norm(_active_slice(wc0, None, None), -20.0), mr_clip1, 0.0, same_ref_wav=ra))
        b2_v7_52.append(_measure(_rms_norm(_active_slice(w52, None, None), -20.0), mr_clip1, r52, same_ref_wav=ra))
        b2_v7_6.append(_measure(_rms_norm(_active_slice(w6, None, None), -20.0), mr_clip1, r6, same_ref_wav=ra))

    s73_eval = [r for r in m73[150:] if len(r["text"]) >= 8 and r["text"] not in {x["text"] for x in s73_enr}][:10]
    b3_real, b3_v7 = [], []
    for r in s73_eval:
        ra = _rms_norm(_active_slice(_load_wav(Path(r["path"])), None, None), -20.0)
        ws, rs = _synth_seg(studio, r["text"], profile_id="ab7_ssb0073_6", strength=0.95, clone_rate=True)
        b3_real.append(_measure(ra, mr_clip1, 0.0))
        b3_v7.append(_measure(_rms_norm(_active_slice(ws, None, None), -20.0), mr_clip1, rs, same_ref_wav=ra))

    report = {
        "tier": "tier3_v7_trueenv_broadcast",
        "ml_weights_mb": 0.0,
        "benchmark1_broadcast_held15": {
            "real": _agg_metrics(b1_real),
            "v7_base": _agg_metrics(b1_v7),
        },
        "benchmark2_welt_test15": {
            "real": _agg_metrics(b2_real),
            "c0": _agg_metrics(b2_c0),
            "v7_52shot": _agg_metrics(b2_v7_52),
            "v7_6shot": _agg_metrics(b2_v7_6),
        },
        "benchmark3_unseen_ssb0073_10utts": {
            "real": _agg_metrics(b3_real),
            "v7_6shot": _agg_metrics(b3_v7),
        },
        "sparkle_zero_regression": sp_m,
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    v6_rep = json.loads(V6_REPORT_PATH.read_text(encoding="utf-8")) if V6_REPORT_PATH.exists() else {}
    v6_b1 = v6_rep.get("benchmark1_broadcast_held15", {})
    v6_b2 = v6_rep.get("benchmark2_welt_test15", {})
    v6_b3 = v6_rep.get("benchmark3_unseen_ssb0073_10utts", {})
    table_rows = [
        _fmt_bench_row("B1 · Real Broadcast Male (held15)", report["benchmark1_broadcast_held15"]["real"], highlight=False),
    ]
    if "v6_base" in v6_b1:
        table_rows.append(_fmt_bench_row("B1 · 旧 v6 播音底座 (analyze_v9 4/6-bin)", v6_b1["v6_base"], highlight=False))
    table_rows.extend([
        _fmt_bench_row("B1 · 新 v7 播音底座 (TrueHarmEnv 8/14-bin + Mic EQ)", report["benchmark1_broadcast_held15"]["v7_base"], highlight=True),
        _fmt_bench_row("B2 · Real Welt (test15)", report["benchmark2_welt_test15"]["real"], highlight=False),
        _fmt_bench_row("B2 · Welt C0 (参数上限)", report["benchmark2_welt_test15"]["c0"], highlight=False),
    ])
    if "v6_52shot" in v6_b2:
        table_rows.append(_fmt_bench_row("B2 · 旧 Welt v6 (analyze_v9 · bap0=0.461)", v6_b2["v6_52shot"], highlight=False))
    table_rows.extend([
        _fmt_bench_row("B2 · 新 Welt v7 (TrueHarmEnv 8/14-bin · 52句)", report["benchmark2_welt_test15"]["v7_52shot"], highlight=True),
        _fmt_bench_row("B2 · 新 Welt v7 (TrueHarmEnv 8/14-bin · 6句零文本)", report["benchmark2_welt_test15"]["v7_6shot"], highlight=True),
        _fmt_bench_row("B3 · Real SSB0073 (10句)", report["benchmark3_unseen_ssb0073_10utts"]["real"], highlight=False),
    ])
    if "v6_6shot" in v6_b3:
        table_rows.append(_fmt_bench_row("B3 · 旧 SSB0073 v6 (6句)", v6_b3["v6_6shot"], highlight=False))
    table_rows.append(
        _fmt_bench_row("B3 · 新 SSB0073 v7 (TrueHarmEnv 6句零文本)", report["benchmark3_unseen_ssb0073_10utts"]["v7_6shot"], highlight=True)
    )

    sp_slot = _slot_html("Sparkle 女声克隆零回退核查 (hsr_sparkle_zh)", p_sp, w_sp, mr_clip1, r_sp)

    doc = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PyBot-TTS · Tier 3 v7 清晰度根治对比（TrueHarmEnv + 8/14高清分箱 + 去双倍BAP0）</title>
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
<h1>Tier 3 v7 · 清晰度根治版（TrueHarmEnv + 8/14 高清分箱 + 棚录高频补偿 + 去 bap0 叠加，0.0 MB ML）</h1>
<p class="lead">① 男声播音底座全面升级为 C0 同款 <code>analyze_true_harmonic_env</code> 谐波真包络；② 声母/韵母时间分辨率由 <code>4/6 bin</code> 翻倍为 <code>8/14 bin</code> 保留快速口型过渡；③ 加入近讲棚录高频补偿消除 AISHELL-3 房间麦闷感；④ 消除 <code>v9_coral_viterbi</code> 与 <code>husky_bap0_boost</code> 对低频 <code>bap[0]</code> 的双重放大（<code>0.461 -&gt; 0.185</code>）。</p>

<section class="card">
<h2>Trial 0 · 无克隆播音男声底座对照（Anchor SSB1863 held30）</h2>
<p class="txt">{html_lib.escape(anchor_held['punct_text'])}</p>
<div class="grid">{''.join(t0_slots)}</div>
</section>

{''.join(same_cards)}

<section class="card">
<h2>Trial 4 · 瓦尔特未见长独白（clone_rate=True）</h2>
<p class="txt">{html_lib.escape(mono_txt)}</p>
<div class="grid">{''.join(t4_slots)}</div>
</section>

<section class="card">
<h2>Trial 5 · 未见中文男声泛化盲测 SSB0073（仅 6 句纯音频零文本建档）</h2>
<p class="txt">{html_lib.escape(s73_item['text'])}</p>
<div class="grid">{''.join(t5_slots)}</div>
</section>

<section class="card">
<h2>Trial 6 · 女声克隆零回退核查（Sparkle · hsr_sparkle_zh）</h2>
<p class="txt">{html_lib.escape(sparkle_txt)}</p>
<div class="grid">{sp_slot}</div>
</section>

<section class="card">
<h2>v6 vs v7 三路泛化评测总表（Broadcast held15 · Welt test15 · 未见男声 SSB0073）</h2>
<div style="overflow-x:auto">
<table><thead><tr><th>条件</th><th>B2 带宽 (越窄越清晰)</th><th>vsep</th><th>dsep</th><th>contr</th><th>flux</th><th>bz</th><th>v_step</th><th>gal_d</th><th>Mel-LSD</th><th>RTF</th></tr></thead>
<tbody>{''.join(table_rows)}</tbody></table>
</div>
</section>
</div></body></html>
"""
    OUT_HTML.write_text(doc, encoding="utf-8")
    print(f"Wrote {OUT_HTML} ({OUT_HTML.stat().st_size / 1024:.1f} KB)", flush=True)
    print(f"Wrote {REPORT_PATH}", flush=True)


if __name__ == "__main__":
    main()
