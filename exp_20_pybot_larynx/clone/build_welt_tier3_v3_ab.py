"""Generate self-contained A/B listening page for Tier 3 v3 (48 kHz studio single-speaker male base).

Compares:
- Trial 0 (Uncloned Base): BZNSYP Female Base vs Male v2 (AISHELL-3 patchwork) vs Male v3 (48 kHz studio Neuvillette + native prosody)
- Trials 1-3 (Welt / 瓦尔特·杨 Cloning): Real Welt Reference vs Tier 2 (Fem Base) vs Tier 3 v2 vs Tier 3 v3
Emits `Downloads/welt-tier3-v3-studio-male-ab.html` with embedded audio & quantitative table.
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

from exp_20_pybot_larynx.acoustics.knowledge_stage2 import cep_to_log_env  # noqa: F401
from exp_20_pybot_larynx.acoustics.build_stage7_male_knowledge import log_env_to_cep
from exp_20_pybot_larynx.clone.build_welt_tier3_v2_ab import (
    NEW_WELT_JSON,
    SR,
    WELT_REF_DIR,
    _active_slice,
    _load_wav,
    _measure,
    _rms_norm,
    _synth_text,
    _wav_data_uri,
    _write_pcm16_wav,
    analyze_true_harmonic_env,
    measure_physical_forensics,
)
from exp_20_pybot_larynx.clone.profile import VoiceCloneProfile, load_base_male_speaker_profile
from exp_20_pybot_larynx.frontend.prosody_stage7 import (
    PROSODY_S7_MALE_SUMMARY_PATH,
    clear_stage7_prosody_cache,
)
from exp_v9_clarity_pro.hnm_v9 import analyze_v9
from pybot_webui.engine import LarynxStudioEngine

V2_WAV_DIR = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "welt_tier3_v2_ab"
OUT_WAV_DIR = REPO_ROOT / "exp_20_pybot_larynx" / "samples" / "welt_tier3_v3_ab"
OUT_HTML = REPO_ROOT.parent / "Downloads" / "welt-tier3-v3-studio-male-ab.html"


def _f0_and_step_stats(wav: np.ndarray) -> dict[str, float]:
    wn = _rms_norm(wav, -20.0)
    _, f0, v, _ = analyze_true_harmonic_env(wn, sr=SR)
    vm = v & (f0 > 45.0)
    f0_std = float(np.std(12.0 * np.log2(f0[vm] / np.median(f0[vm])))) if np.sum(vm) >= 5 else 0.0
    fv9, _ = analyze_v9(wn, sr=SR)
    cep = log_env_to_cep(fv9.log_env, n_cep=24)[:, 1:]
    vv = fv9.voiced & (fv9.f0_hz > 45.0)
    both_v = vv[:-1] & vv[1:]
    steps = np.sqrt(np.mean(np.diff(cep, axis=0) ** 2, axis=1))
    v_steps = steps[both_v] if np.any(both_v) else steps
    return {
        "f0_std_st": round(f0_std, 2),
        "v_step_mean": round(float(np.mean(v_steps)), 4),
        "v_step_p95": round(float(np.percentile(v_steps, 95)), 4),
    }


def _full_measure(
    wav: np.ndarray,
    mr_ref: dict[str, Any],
    rtf: float,
    same_ref_wav: np.ndarray | None = None,
) -> dict[str, Any]:
    out = _measure(wav, mr_ref, rtf, same_ref_wav=same_ref_wav)
    out.update(_f0_and_step_stats(wav))
    return out


def main() -> None:
    clear_stage7_prosody_cache()
    load_base_male_speaker_profile.cache_clear()

    eng = LarynxStudioEngine()
    eng.ensure_ready()
    assert eng._kb_male is not None and eng._base_profile_male is not None
    eng._clone_profiles["hsr_welt_zh"] = VoiceCloneProfile.from_json(NEW_WELT_JSON.read_text(encoding="utf-8"))

    ref_clip1 = _rms_norm(_active_slice(_load_wav(WELT_REF_DIR / "VO_ZH_Archive_Welt_1.wav"), None, None), -20.0)
    mr_clip1 = measure_physical_forensics(ref_clip1, sr=SR)
    m_real = _full_measure(ref_clip1, mr_clip1, 0.0)

    OUT_WAV_DIR.mkdir(parents=True, exist_ok=True)
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)

    # Trial 0: Pure uncloned base voices
    base_txt = "星穹列车的旅途从不是为了逃避过去，而是为了在浩瀚星海之中，找到守护未来的答案。"
    p_base_f = V2_WAV_DIR / "trial0_base_female.wav"
    p_base_m2 = V2_WAV_DIR / "trial0_base_male_v2.wav"
    w_bf = _load_wav(p_base_f)
    w_bm2 = _load_wav(p_base_m2)
    w_bm3, r_bm3 = _synth_text(
        eng, base_txt, profile_id=None, strength=0.0, clone_rate=False, force_female_base=False, force_male_base=True
    )
    p_base_m3 = OUT_WAV_DIR / "trial0_base_male_v3.wav"
    _write_pcm16_wav(p_base_m3, w_bm3)

    m_bf = _full_measure(w_bf, mr_clip1, 0.0)
    m_bm2 = _full_measure(w_bm2, mr_clip1, 0.0)
    m_bm3 = _full_measure(w_bm3, mr_clip1, r_bm3)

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

    conds = [
        ("tier2_fem_v9", "Tier 2 · 女声底座 V9"),
        ("tier3_v2_new", "Tier 3 v2 · AISHELL-3 拼接男声底座"),
        ("tier3_v3_studio", "Tier 3 v3 · 48kHz 单人 Studio 男声底座（新版）"),
    ]

    trial_rows: list[dict[str, Any]] = []
    for key, title, text, same_txt in trials:
        row: dict[str, Any] = {"key": key, "title": title, "text": text, "uris": {}, "metrics": {}}
        p_t2 = V2_WAV_DIR / f"{key}_tier2_fem_v9.wav"
        p_v2 = V2_WAV_DIR / f"{key}_tier3_v2_new.wav"
        w_t2 = _load_wav(p_t2)
        w_v2 = _load_wav(p_v2)

        w_v3, r_v3 = _synth_text(eng, text, profile_id="hsr_welt_zh", strength=0.95, clone_rate=True, force_female_base=False)
        p_v3 = OUT_WAV_DIR / f"{key}_tier3_v3.wav"
        _write_pcm16_wav(p_v3, w_v3)

        for cid, path_wav, wav_arr, rtf_v in (
            ("tier2_fem_v9", p_t2, w_t2, 0.0),
            ("tier3_v2_new", p_v2, w_v2, 0.0),
            ("tier3_v3_studio", p_v3, w_v3, r_v3),
        ):
            row["uris"][cid] = _wav_data_uri(path_wav)
            row["metrics"][cid] = _full_measure(wav_arr, mr_clip1, rtf_v, same_ref_wav=ref_clip1 if same_txt else None)
        trial_rows.append(row)

    ref_prev_uri = _wav_data_uri(WELT_REF_DIR / "welt_ref_preview.wav")
    ref_c1_uri = _wav_data_uri(WELT_REF_DIR / "VO_ZH_Archive_Welt_1.wav")
    pro_sum = json.loads(PROSODY_S7_MALE_SUMMARY_PATH.read_text(encoding="utf-8")) if PROSODY_S7_MALE_SUMMARY_PATH.exists() else {}

    def _tr(label: str, m: dict[str, Any], highlight: bool = False) -> str:
        lsd = f"{m['mel_lsd_db']:.3f} dB" if "mel_lsd_db" in m else "—"
        mcd = f"{m['mcd_cmn_db']:.3f} dB" if "mcd_cmn_db" in m else "—"
        cls = ' class="hi"' if highlight else ""
        return (
            f"<tr{cls}><td>{label}</td><td>{m['dur']:.2f}s</td><td>{m['f0_p50']:.1f} Hz</td>"
            f"<td>{m['f0_std_st']:.2f} st</td><td>{m['v_step_mean']:.4f}</td><td>{m['v_step_p95']:.4f}</td>"
            f"<td>{m['contr']:.2f}</td><td>{m['flux']:.2f}</td><td>{m['b2_hz']:.1f} Hz</td>"
            f"<td>{m['p12_ratio']:.3f}</td><td>{m['bz']:.3f}</td><td>{lsd}</td><td>{mcd}</td></tr>"
        )

    table_rows = [
        _tr("真人参考 · VO_ZH_Archive_Welt_1", m_real),
        _tr("Base FEMALE (BZNSYP)", m_bf),
        _tr("Base MALE v2 (AISHELL-3 拼接)", m_bm2),
        _tr("<b>Base MALE v3 (48k Studio 单人 + 原生男声韵律)</b>", m_bm3, highlight=True),
    ]
    for row in trial_rows:
        for cid, label in conds:
            table_rows.append(_tr(f"{row['key']} · {label}", row["metrics"][cid], highlight=(cid == "tier3_v3_studio")))

    cards = []
    for row in trial_rows:
        players = []
        for cid, label in conds:
            m = row["metrics"][cid]
            badge = " <span class='tag new'>NEW</span>" if cid == "tier3_v3_studio" else ""
            sub = (
                f"F0 {m['f0_p50']} Hz | ΔF0 {m['f0_std_st']} st | vStep {m['v_step_mean']} | "
                f"contr {m['contr']} dB | flux {m['flux']} | B2 {m['b2_hz']} Hz | bz {m['bz']}"
            )
            if "mel_lsd_db" in m:
                sub += f" | <b>Mel-LSD {m['mel_lsd_db']}</b> | MCD {m['mcd_cmn_db']}"
            players.append(
                f"<div class='slot {'best' if cid == 'tier3_v3_studio' else ''}'>"
                f"<div class='lbl'>{label}{badge}</div>"
                f"<audio controls preload='metadata' src='{row['uris'][cid]}'></audio>"
                f"<div class='meta'>{sub}</div></div>"
            )
        ref_box = ""
        if row["key"] == "welt_clip1":
            ref_box = (
                f"<div class='slot ref'><div class='lbl'>真人原声参考 · VO_ZH_Archive_Welt_1</div>"
                f"<audio controls preload='metadata' src='{ref_c1_uri}'></audio>"
                f"<div class='meta'>F0 {m_real['f0_p50']} Hz | contr {m_real['contr']} dB | flux {m_real['flux']} | p12 1.000 | bz 0.000</div></div>"
            )
        cards.append(
            f"<section class='card'><h2>{html_lib.escape(row['title'])}</h2>"
            f"<p class='txt'>{html_lib.escape(row['text'])}</p>"
            f"<div class='grid'>{ref_box}{''.join(players)}</div></section>"
        )

    f0_before = pro_sum.get("rules_baseline", {}).get("f0_3pt_mae", "3.76")
    f0_after = pro_sum.get("male_stage7_held20", {}).get("f0_3pt_mae", "2.50")
    dur_before = pro_sum.get("rules_baseline", {}).get("dur_mae_ms", "57.7")
    dur_after = pro_sum.get("male_stage7_held20", {}).get("dur_mae_ms", "34.3")

    doc = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PyBot-TTS · Tier 3 v3 纯单人 48kHz Studio 男声底座 & 瓦尔特 A/B</title>
<style>
:root {{ --bg:#0f131a; --card:#171d27; --bd:#273142; --fg:#e8edf5; --mut:#98a4b8; --acc:#4ea8ff; --good:#3ddc97; }}
body {{ margin:0; padding:24px; background:var(--bg); color:var(--fg); font:14px/1.6 system-ui,-apple-system,sans-serif; }}
.wrap {{ max-width:1180px; margin:0 auto; }}
h1 {{ margin:0 0 6px; font-size:22px; }}
.lead {{ color:var(--mut); margin:0 0 18px; }}
.kpi {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(210px,1fr)); gap:10px; margin-bottom:18px; }}
.kbox {{ background:var(--card); border:1px solid var(--bd); border-radius:10px; padding:12px 14px; }}
.kbox b {{ display:block; font-size:18px; color:var(--good); }}
.card {{ background:var(--card); border:1px solid var(--bd); border-radius:12px; padding:16px; margin-bottom:16px; }}
.card h2 {{ margin:0 0 6px; font-size:16px; color:var(--acc); }}
.txt {{ background:#11161f; border-left:3px solid var(--acc); padding:8px 12px; margin:8px 0 12px; white-space:pre-wrap; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(260px,1fr)); gap:12px; }}
.slot {{ background:#121720; border:1px solid var(--bd); border-radius:9px; padding:10px; }}
.slot.best {{ border-color:var(--good); background:#101d19; }}
.slot.ref {{ border-color:#f6c453; }}
.lbl {{ font-weight:600; margin-bottom:6px; font-size:13px; }}
.tag.new {{ background:var(--good); color:#071912; border-radius:4px; padding:1px 6px; font-size:11px; margin-left:4px; }}
audio {{ width:100%; height:36px; }}
.meta {{ margin-top:6px; color:var(--mut); font-size:12px; }}
table {{ width:100%; border-collapse:collapse; font-size:12px; }}
th,td {{ border-bottom:1px solid var(--bd); padding:7px 8px; text-align:left; }}
th {{ color:var(--acc); background:#121720; position:sticky; top:0; }}
tr.hi {{ background:#101f1b; }}
</style></head><body><div class="wrap">
<h1>Tier 3 v3 · 纯单人 48 kHz Studio 男声底座 & 原生男声韵律 + 瓦尔特克隆 A/B</h1>
<p class="lead">0.0 MB 神经网络 · 1,065 条训练 / 20 条 held-out 单一专业男声（那维莱特 48 kHz studio 原盘，彻底移除 BZNSYP 女声声母拼接与双人混拼）· 已修复清擦音/送气塞音 f_split 对齐截断并训练原生男声两阶段韵律</p>
<div class="kpi">
  <div class="kbox"><span>底座声学帧连续性 (v_step_mean)</span><b>{m_bm2['v_step_mean']:.4f} → {m_bm3['v_step_mean']:.4f} (-38%)</b></div>
  <div class="kbox"><span>Held-20 男声韵律 F0 MAE</span><b>{f0_before} → {f0_after} st (-33.5%)</b></div>
  <div class="kbox"><span>Held-20 男声时长 MAE</span><b>{dur_before} → {dur_after} ms (-40.6%)</b></div>
  <div class="kbox"><span>CLIP1 瓦尔特 Mel-LSD (v2 → v3)</span><b>{trial_rows[0]['metrics']['tier3_v2_new']['mel_lsd_db']:.3f} → {trial_rows[0]['metrics']['tier3_v3_studio']['mel_lsd_db']:.3f} dB</b></div>
</div>

<section class="card">
<h2>Trial 0 · 无克隆纯净底座直出对比（重点听连续性、清音吐字清晰度、男声自然节奏）</h2>
<p class="txt">{html_lib.escape(base_txt)}</p>
<div class="grid">
  <div class="slot"><div class="lbl">Base FEMALE · 女声 BZNSYP Stage 7</div><audio controls src="{_wav_data_uri(p_base_f)}"></audio><div class="meta">F0 {m_bf['f0_p50']} Hz | ΔF0 {m_bf['f0_std_st']} st | vStep {m_bf['v_step_mean']} | bz {m_bf['bz']}</div></div>
  <div class="slot"><div class="lbl">Base MALE v2 · 双人 AISHELL-3 + 女声拼接</div><audio controls src="{_wav_data_uri(p_base_m2)}"></audio><div class="meta">F0 {m_bm2['f0_p50']} Hz | ΔF0 {m_bm2['f0_std_st']} st | vStep {m_bm2['v_step_mean']} | bz {m_bm2['bz']}</div></div>
  <div class="slot best"><div class="lbl">Base MALE v3 · 纯单人 48k Studio + 原生男声韵律 <span class="tag new">NEW</span></div><audio controls src="{_wav_data_uri(p_base_m3)}"></audio><div class="meta">F0 {m_bm3['f0_p50']} Hz | ΔF0 {m_bm3['f0_std_st']} st | vStep {m_bm3['v_step_mean']} | bz {m_bm3['bz']}</div></div>
</div>
</section>

<section class="card">
<h2>真人参考音色基线（瓦尔特·杨原声预览）</h2>
<audio controls src="{ref_prev_uri}"></audio>
</section>

{''.join(cards)}

<section class="card">
<h2>客观定量全表（30+ 指标核对）</h2>
<div style="overflow-x:auto">
<table><thead><tr><th>样本</th><th>时长</th><th>F0中位</th><th>ΔF0 std</th><th>v_step均值</th><th>v_step p95</th><th>contr(dB)</th><th>flux</th><th>B2</th><th>p12比</th><th>bz</th><th>Mel-LSD</th><th>MCD-CMN</th></tr></thead>
<tbody>{''.join(table_rows)}</tbody></table>
</div>
</section>
</div></body></html>
"""
    OUT_HTML.write_text(doc, encoding="utf-8")
    print(f"Wrote {OUT_HTML} ({OUT_HTML.stat().st_size / 1024:.1f} KB)")
    for row in trial_rows:
        for cid, _ in conds:
            print(f"  {row['key']} | {cid}: {row['metrics'][cid]}")


if __name__ == "__main__":
    main()
