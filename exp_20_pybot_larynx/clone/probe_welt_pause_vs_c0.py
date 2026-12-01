"""Controlled ablation comparing Real Welt pause borrowing & DTW timing vs C0 upper bound.

Renders per test utterance (without modifying any production model):
1. real            : Real Welt studio reference recording
2. v7_orig         : Current Tier 3 v7 52-shot synthesis (original TTS pauses & timing)
3. v7_real_pause   : Pure real-pause borrowing (syllables 100% untouched; only internal clause
                     pauses matched to Real Welt's exact durations via DTW trough snapping)
4. v7_on_c0_clock  : Real pauses + real syllable timing (`retime(v7_ctrl, real_positions)`)
5. v7_real_time_f0 : Same as #4, plus C0's real voiced F0 contour (isolates pure envelope + BAP gap)
6. c0_on_v7        : Reverse control: C0 real envelope/F0/BAP warped onto v7's original TTS timing
7. c0              : Full Welt C0 vocoder upper bound

Outputs:
- WAVs: exp_20_pybot_larynx/samples/welt_v7_pause_vs_c0/*.wav
- JSON: exp_20_pybot_larynx/samples/welt_v7_pause_vs_c0_report.json
- HTML: d:/ZaWu/PyBotTTS/Downloads/welt-v7-pause-vs-c0-ab.html
"""

from __future__ import annotations

import html as html_lib
import json
import sys
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

EXP_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = EXP_DIR.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp_20_pybot_larynx import HOP, SR
from exp_20_pybot_larynx.clone.build_welt_tier3_v2_ab import (
    _active_slice,
    _load_wav,
    _measure,
    _rms_norm,
    _wav_data_uri,
    _write_pcm16_wav,
    measure_physical_forensics,
)
from exp_20_pybot_larynx.clone.probe_english_envelope import alignment_features
from exp_20_pybot_larynx.clone.probe_english_resynthesis_gap import assemble, path_positions
from exp_20_pybot_larynx.clone.profile import load_base_male_speaker_profile
from exp_20_pybot_larynx.frontend.prosody_stage7 import clear_stage7_prosody_cache
from exp_20_pybot_larynx.larynx.synth import retime
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env, synthesize_larynx_v2
from exp_v15_bznsyp_tts.eval_v15 import _dtw_align_path
from exp_v5_eval.metrics import check_wav_sanity
from pybot_webui import engine
from pybot_webui.presets import VoiceParams

WELT_MANIFEST = EXP_DIR / "crossling_data" / "zh_welt_studio" / "manifest_welt_studio.json"
OUT_WAV_DIR = EXP_DIR / "samples" / "welt_v7_pause_vs_c0"
OUT_REPORT = EXP_DIR / "samples" / "welt_v7_pause_vs_c0_report.json"
OUT_HTML = REPO_ROOT.parent / "Downloads" / "welt-v7-pause-vs-c0-ab.html"


def _frame_db(wav: np.ndarray, n_fr: int) -> np.ndarray:
    arr = np.asarray(wav[: n_fr * HOP], dtype=np.float64)
    if len(arr) < n_fr * HOP:
        arr = np.pad(arr, (0, n_fr * HOP - len(arr)))
    frames = arr.reshape(n_fr, HOP)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    return 20.0 * np.log10(np.maximum(rms, 1e-7))


def _detect_internal_pauses(
    wav: np.ndarray,
    voiced: np.ndarray,
    *,
    min_pause_ms: float = 65.0,
    drop_db: float = 28.0,
) -> list[tuple[int, int]]:
    n_fr = len(voiced)
    fdb = _frame_db(wav, n_fr)
    pk_db = float(np.percentile(fdb, 98))
    act = np.where(voiced | (fdb > pk_db - 24.0))[0]
    if act.size < 8:
        return []
    a0 = int(act[0]) + 4
    a1 = int(act[-1]) - 4
    if a1 <= a0:
        return []
    quiet = (~voiced) & (fdb < pk_db - drop_db)
    quiet[:a0] = False
    quiet[a1:] = False
    min_fr = max(2, int(round(min_pause_ms / 5.0)))
    runs: list[tuple[int, int]] = []
    i = a0
    while i < a1:
        if quiet[i]:
            j = i + 1
            while j < a1 and quiet[j]:
                j += 1
            if (j - i) >= min_fr:
                runs.append((i, j))
            i = j
        else:
            i += 1
    return runs


def _borrow_real_pauses(
    v7_wav: np.ndarray,
    v7_ctrl,
    real_pauses: list[tuple[int, int]],
    to_text: np.ndarray,
    to_real: np.ndarray,
    *,
    fade_samples: int = 288,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Keep v7 speech syllables 100% untouched; replace only internal pause durations with real ones."""
    n_fr = len(v7_ctrl.voiced)
    v7_db = _frame_db(v7_wav, n_fr)
    v7_pk = float(np.percentile(v7_db, 98))
    v7_pauses = _detect_internal_pauses(v7_wav, v7_ctrl.voiced, min_pause_ms=20.0, drop_db=24.0)

    splices: list[tuple[int, int, int, dict[str, Any]]] = []
    used_v7_pauses: set[int] = set()

    for r0, r1 in real_pauses:
        target_fr = r1 - r0
        in_r = (to_real >= r0) & (to_real < r1)
        if np.any(in_r):
            t_est = int(round(float(np.mean(to_text[in_r]))))
        else:
            r_mid = 0.5 * (r0 + r1)
            k_near = int(np.argmin(np.abs(to_real - r_mid)))
            t_est = int(to_text[k_near])
        t_est = max(6, min(n_fr - 6, t_est))

        # Prefer snapping to an existing unvoiced quiet pause in v7 within +-24 frames (120 ms)
        best_p_idx = None
        best_dist = 999
        for pi, (vp0, vp1) in enumerate(v7_pauses):
            if pi in used_v7_pauses:
                continue
            vp_mid = 0.5 * (vp0 + vp1)
            dist = abs(vp_mid - t_est)
            if vp0 - 8 <= t_est <= vp1 + 8:
                dist = 0
            if dist <= 24 and dist < best_dist:
                best_dist = dist
                best_p_idx = pi

        if best_p_idx is not None:
            used_v7_pauses.add(best_p_idx)
            t0, t1 = v7_pauses[best_p_idx]
            snapped = True
        else:
            # Find quietest unvoiced frame within +-18 frames so we never cut inside a vowel
            lo = max(4, t_est - 18)
            hi = min(n_fr - 4, t_est + 19)
            cand_uv = [idx for idx in range(lo, hi) if not v7_ctrl.voiced[idx]]
            cands = cand_uv if cand_uv else list(range(lo, hi))
            t_min = min(cands, key=lambda idx: float(v7_db[idx]))
            t0, t1 = t_min, t_min + 1
            snapped = False

        splices.append(
            (
                t0,
                t1,
                target_fr,
                {
                    "real_range_ms": [round(r0 * 5.0, 1), round(r1 * 5.0, 1)],
                    "real_dur_ms": round(target_fr * 5.0, 1),
                    "v7_orig_range_ms": [round(t0 * 5.0, 1), round(t1 * 5.0, 1)],
                    "v7_orig_dur_ms": round((t1 - t0) * 5.0, 1),
                    "snapped_existing_pause": snapped,
                },
            )
        )

    # Sort strictly by splice start and merge/skip overlaps
    splices.sort(key=lambda x: x[0])
    clean_splices: list[tuple[int, int, int, dict[str, Any]]] = []
    prev_end = 0
    for t0, t1, tgt_fr, info in splices:
        if t0 <= prev_end + 2:
            continue
        clean_splices.append((t0, t1, tgt_fr, info))
        prev_end = t1

    pieces: list[np.ndarray] = []
    logs: list[dict[str, Any]] = []
    cursor_s = 0
    raw = np.asarray(v7_wav, dtype=np.float64)
    for t0, t1, tgt_fr, info in clean_splices:
        s_cut = t0 * HOP
        seg = raw[cursor_s:s_cut].copy()
        if len(seg) > 8:
            f_len = min(fade_samples, len(seg) // 3)
            if f_len >= 4:
                win_out = 0.5 * (1.0 + np.cos(np.linspace(0.0, np.pi, f_len)))
                seg[-f_len:] *= win_out
            pieces.append(seg)
        pieces.append(np.zeros(tgt_fr * HOP, dtype=np.float64))
        cursor_s = t1 * HOP
        # Fade in next speech segment cleanly at boundary
        next_len = min(fade_samples, max(0, (len(raw) - cursor_s) // 3))
        if next_len >= 4:
            win_in = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, next_len)))
            raw[cursor_s : cursor_s + next_len] *= win_in
        logs.append(info)

    if cursor_s < len(raw):
        pieces.append(raw[cursor_s:])
    out_wav = np.concatenate(pieces) if pieces else raw.copy()
    return out_wav, logs


def main() -> None:
    clear_stage7_prosody_cache()
    load_base_male_speaker_profile.cache_clear()

    studio = engine.LarynxStudioEngine()
    studio.ensure_ready()

    OUT_WAV_DIR.mkdir(parents=True, exist_ok=True)
    OUT_HTML.parent.mkdir(parents=True, exist_ok=True)

    wman = json.loads(WELT_MANIFEST.read_text(encoding="utf-8"))
    test_utts = wman["test"]
    selected = [
        ("clip1", "Trial 1 · 瓦尔特自我介绍 (VO_ZH_Archive_Welt_1)", test_utts[0]),
        ("test_u1", f"Trial 2 · 冻结未见多句 ({test_utts[4]['id']})", test_utts[4]),
        ("test_long", f"Trial 3 · 冻结未见长句 ({test_utts[5]['id']})", test_utts[5]),
    ]

    ref_clip1 = _rms_norm(_active_slice(_load_wav(Path(test_utts[0]["path"])), None, None), -20.0)
    mr_clip1 = measure_physical_forensics(ref_clip1, sr=SR)

    cond_order = [
        ("real", "真人原声参考", "ref"),
        ("v7_orig", "v7 52句原版（TTS 自带停顿与节奏）", ""),
        ("v7_real_pause", "v7 + 只借用真人停顿（音节 0 拉伸）", "best"),
        ("v7_on_c0_clock", "v7 + 借用真人全部节奏/时长 (DTW)", "best"),
        ("v7_real_time_f0", "v7 + 真人节奏 + 真人 F0（仅差声道包络+BAP）", ""),
        ("c0_on_v7", "反向对照：C0 真包络/F0/BAP 套用 v7 TTS 节奏", ""),
        ("c0", "Welt C0 · 完整真人参数上限", "ref"),
    ]

    report_items: list[dict[str, Any]] = []
    cards_html: list[str] = []
    agg_by_cond: dict[str, list[dict[str, Any]]] = {k: [] for k, _, _ in cond_order}

    for tag, title, u_item in selected:
        txt = u_item["punct_text"]
        ref_act = _rms_norm(_active_slice(_load_wav(Path(u_item["path"])), None, None), -20.0)

        vp = VoiceParams(
            preset_id="female_std",
            clone_profile_id="hsr_welt_zh",
            imitation_strength=0.95,
            clone_f0=True,
            clone_rate=True,
            emotion_mode="auto",
            auto_breath=True,
            seed=123,
            target_dbfs=-20.0,
        )
        cap: list[tuple[Any, dict[str, Any]]] = []

        def _cap_synth(ctrl, **kw):
            cap.append((ctrl.copy(), kw))
            return synthesize_larynx_v2(ctrl, **kw)

        with patch.object(engine, "synthesize_larynx_v2", _cap_synth):
            clip = studio.synthesize_segment(txt, vp, clip_id=f"pvc_{tag}", apply_zh_calibration=False)

        assert len(cap) == 1, f"Expected single segment render, got {len(cap)}"
        v7_ctrl, synth_kw = cap[0]
        v7_raw = np.asarray(clip.samples, dtype=np.float64)

        controls, coverage = assemble(v7_raw, v7_ctrl, ref_act)
        c0 = controls["c0"]
        c0_on_v7_ctrl = controls["c0_on_v8"]
        c0_kw = {**synth_kw, "subharm_strength": 0.0, "uv_level_boost_db": 0.0}

        # Recompute DTW paths directly to get real_positions for v7 -> real clock & pause mapping
        text_features, _ = alignment_features(v7_raw, v7_ctrl)
        real_features, _ = alignment_features(ref_act, c0)
        to_text, to_real = _dtw_align_path(text_features, real_features)
        real_positions = path_positions(to_real, to_text, len(c0.voiced))

        real_pauses = _detect_internal_pauses(ref_act, c0.voiced, min_pause_ms=65.0, drop_db=28.0)
        v7_pauses_raw = _detect_internal_pauses(v7_raw, v7_ctrl.voiced, min_pause_ms=30.0, drop_db=24.0)

        v7_real_pause_wav, pause_logs = _borrow_real_pauses(v7_raw, v7_ctrl, real_pauses, to_text, to_real)
        v7_on_c0_ctrl = retime(v7_ctrl, real_positions, len(ref_act))
        v7_on_c0_wav = synthesize_larynx_v2(v7_on_c0_ctrl, **synth_kw)

        v7_rtf0_ctrl = v7_on_c0_ctrl.copy()
        both_v = c0.voiced & v7_rtf0_ctrl.voiced
        v7_rtf0_ctrl.f0_hz[both_v] = c0.f0_hz[both_v]
        v7_rtf0_wav = synthesize_larynx_v2(v7_rtf0_ctrl, **synth_kw)

        c0_on_v7_wav = synthesize_larynx_v2(c0_on_v7_ctrl, **c0_kw)
        c0_wav = synthesize_larynx_v2(c0, **c0_kw)

        raw_waves = {
            "real": ref_act,
            "v7_orig": _rms_norm(_active_slice(v7_raw, None, None), -20.0),
            "v7_real_pause": _rms_norm(_active_slice(v7_real_pause_wav, None, None), -20.0),
            "v7_on_c0_clock": _rms_norm(_active_slice(v7_on_c0_wav, None, None), -20.0),
            "v7_real_time_f0": _rms_norm(_active_slice(v7_rtf0_wav, None, None), -20.0),
            "c0_on_v7": _rms_norm(_active_slice(c0_on_v7_wav, None, None), -20.0),
            "c0": _rms_norm(_active_slice(c0_wav, None, None), -20.0),
        }

        print(f"\n=== {tag} ({u_item['id']}) | {txt} ===")
        print(f"  coverage={coverage}")
        print(f"  real_pauses(ms)={[(round(a*5,1), round(b*5,1), round((b-a)*5,1)) for a,b in real_pauses]}")
        print(f"  v7_pauses(ms)  ={[(round(a*5,1), round(b*5,1), round((b-a)*5,1)) for a,b in v7_pauses_raw]}")
        print(f"  pause_borrow   ={pause_logs}")

        slots_html: list[str] = []
        utt_metrics: dict[str, Any] = {}
        for ck, clbl, ccls in cond_order:
            w = raw_waves[ck]
            assert check_wav_sanity(w, SR, expected_sr=SR)["ok"], f"Sanity failed for {tag}/{ck}"
            wp = OUT_WAV_DIR / f"{tag}_{ck}.wav"
            _write_pcm16_wav(wp, w)
            m = _measure(w, mr_clip1, 0.0, same_ref_wav=None if ck == "real" else ref_act)
            m["dur_s"] = round(len(w) / float(SR), 2)
            utt_metrics[ck] = m
            agg_by_cond[ck].append(m)
            lsd_str = f" | LSD={m['mel_lsd_db']:.3f}" if "mel_lsd_db" in m else ""
            mcd_str = f" | MCD={m['mcd_cmn_db']:.2f}" if "mcd_cmn_db" in m else ""
            print(
                f"  {ck:16s}: dur={m['dur_s']:.2f}s B2={m['b2_hz']:5.1f}Hz contr={m['contr']:5.2f}dB "
                f"flux={m['flux']:4.2f} vsep={m['vsep']:.4f}{lsd_str}{mcd_str}",
                flush=True,
            )

            meta = f"时长 {m['dur_s']}s | F0 {m['f0_p50']} Hz | B2 {m['b2_hz']} Hz | contr {m['contr']} dB | flux {m['flux']}"
            if "mel_lsd_db" in m:
                meta += f" | vs真人 LSD {m['mel_lsd_db']} dB"
            slots_html.append(
                f"<div class='slot {ccls}'><div class='lbl'>{html_lib.escape(clbl)}</div>"
                f"<audio controls preload='metadata' src='{_wav_data_uri(wp)}'></audio>"
                f"<div class='meta'>{meta}</div></div>"
            )

        pause_note = (
            " | ".join(
                f"停顿{idx+1}: 真人 {pl['real_dur_ms']:.0f}ms <- v7原 {pl['v7_orig_dur_ms']:.0f}ms"
                f"({'对齐旧停顿' if pl['snapped_existing_pause'] else '谷底切分'})"
                for idx, pl in enumerate(pause_logs)
            )
            if pause_logs
            else "该句真人无 >=65ms 内部长停顿"
        )
        cards_html.append(
            f"<section class='card'><h2>{html_lib.escape(title)}</h2>"
            f"<p class='txt'>{html_lib.escape(txt)}</p>"
            f"<p class='pnote'>{html_lib.escape(pause_note)}</p>"
            f"<div class='grid'>{''.join(slots_html)}</div></section>"
        )

        report_items.append(
            {
                "tag": tag,
                "id": u_item["id"],
                "text": txt,
                "coverage": coverage,
                "real_pauses": real_pauses,
                "v7_orig_pauses": v7_pauses_raw,
                "pause_splices": pause_logs,
                "metrics": utt_metrics,
            }
        )

    def _agg(rows: list[dict[str, Any]]) -> dict[str, float]:
        keys = ["dur_s", "b2_hz", "vsep", "dsep", "contr", "flux", "bz", "mel_lsd_db", "mcd_cmn_db"]
        out: dict[str, float] = {}
        for k in keys:
            vals = [float(r[k]) for r in rows if k in r and np.isfinite(float(r[k]))]
            if vals:
                out[k] = round(float(np.mean(vals)), 4)
        return out

    agg_summary = {ck: _agg(agg_by_cond[ck]) for ck, _, _ in cond_order}
    OUT_REPORT.write_text(
        json.dumps({"utterances": report_items, "summary_mean": agg_summary}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    table_rows = []
    for ck, clbl, ccls in cond_order:
        r = agg_summary[ck]
        hi = " class='hi'" if ccls == "best" else ""
        lsd = f"{r['mel_lsd_db']:.3f}" if "mel_lsd_db" in r else "—"
        mcd = f"{r['mcd_cmn_db']:.2f}" if "mcd_cmn_db" in r else "—"
        table_rows.append(
            f"<tr{hi}><td>{html_lib.escape(clbl)}</td><td>{r.get('dur_s', 0):.2f}s</td>"
            f"<td><b>{r['b2_hz']:.1f} Hz</b></td><td>{r['vsep']:.4f}</td>"
            f"<td>{r['contr']:.2f}</td><td>{r['flux']:.2f}</td><td>{lsd}</td><td>{mcd}</td></tr>"
        )

    doc = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Welt Tier 3 v7 · 借用真人停顿/节奏 vs C0 阶梯拆解</title>
<style>
:root {{ --bg:#0f131a; --card:#171d27; --bd:#273142; --fg:#e8edf5; --mut:#98a4b8; --acc:#4ea8ff; --good:#3ddc97; --gold:#f6c453; }}
body {{ margin:0; padding:24px; background:var(--bg); color:var(--fg); font:14px/1.6 system-ui,-apple-system,sans-serif; }}
.wrap {{ max-width:1320px; margin:0 auto; }}
h1 {{ margin:0 0 6px; font-size:22px; }}
.lead {{ color:var(--mut); margin:0 0 18px; }}
.card {{ background:var(--card); border:1px solid var(--bd); border-radius:12px; padding:16px; margin-bottom:16px; }}
.card h2 {{ margin:0 0 6px; font-size:16px; color:var(--acc); }}
.txt {{ background:#11161f; border-left:3px solid var(--acc); padding:8px 12px; margin:8px 0 6px; white-space:pre-wrap; }}
.pnote {{ color:#9fd3ff; font-size:12px; margin:0 0 12px; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(245px,1fr)); gap:12px; }}
.slot {{ background:#121720; border:1px solid var(--bd); border-radius:9px; padding:10px; }}
.slot.best {{ border-color:var(--good); background:#101d19; }}
.slot.ref {{ border-color:var(--gold); }}
.lbl {{ font-weight:600; margin-bottom:6px; font-size:13px; }}
audio {{ width:100%; height:36px; }}
.meta {{ margin-top:6px; color:var(--mut); font-size:12px; }}
table {{ width:100%; border-collapse:collapse; font-size:12px; }}
th,td {{ border-bottom:1px solid var(--bd); padding:7px 8px; text-align:left; }}
th {{ color:var(--acc); background:#121720; }}
tr.hi {{ background:#11231c; }}
</style></head><body><div class="wrap">
<h1>Welt Tier 3 v7 · 借用真人停顿/节奏 vs C0 阶梯控制变量对照</h1>
<p class="lead">严格控制变量拆解：从 v7 原版出发，依次只换真人停顿（音节波形零改动） → 换全句 DTW 节奏 → 再换真人 F0 → 与 C0 真声道包络对比（及反向对照 <code>c0_on_v7</code>：C0 套用 v7 TTS 节奏）。</p>
{''.join(cards_html)}
<section class="card">
<h2>3 句平均指标阶梯汇总</h2>
<table><thead><tr><th>条件</th><th>平均时长</th><th>B2 带宽</th><th>vsep</th><th>contr</th><th>flux</th><th>vs真人 LSD</th><th>MCD-CMN</th></tr></thead>
<tbody>{''.join(table_rows)}</tbody></table>
</section>
</div></body></html>
"""
    OUT_HTML.write_text(doc, encoding="utf-8")
    print(f"\nWrote {OUT_HTML} ({OUT_HTML.stat().st_size / 1024:.1f} KB)")
    print(f"Wrote {OUT_REPORT}")


if __name__ == "__main__":
    main()
