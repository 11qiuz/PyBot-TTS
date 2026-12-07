"""English Naturalness Step 1: 4-Group BDL Diagnostic Controls + Blind Listening Pack.

Generates four strictly controlled renders per BDL dev sentence via the actual
Studio English path (`LarynxStudioEngine.synthesize_segment` -> Stage 10 ->
`english_phone_transform` -> `_render_larynx_v2`), using F5-TTS samples as offline
donor controls (`0.0 MB` runtime neural weights):

  - `G0` (`base`): Unmodified Studio Stage 10 BDL baseline.
  - `G1` (`delivery`): F5 pauses, phone durations, intra-sentence relative F0
    (anchored to PyBot median), and intra-sentence relative loudness (`energy_delta`).
  - `G2` (`transition`): F5 stop-release -> vowel-onset spectral/BAP relative
    transitions anchored to PyBot's own vowel core, aligned to `G0`'s own
    phone boundaries (`base_spans`).
  - `G3` (`both`): `G1` delivery followed by stop-release -> vowel-onset
    transitions aligned to `G1`'s own phone boundaries (`f5_spans`).

Run:
    D:\\Anaconda\\python.exe -X utf8 -B -m tools.naturalness.en_nat_step1
"""

from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
from html import escape
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import soundfile as sf

from exp_20_pybot_larynx import EXP_DIR, HOP, REPO_ROOT, SR
from exp_20_pybot_larynx.clone.profile import extract_clone_profile_from_wavs
from exp_20_pybot_larynx.crossling.en_frontend_v2 import plan_en_v2
from exp_20_pybot_larynx.crossling.en_stage10_renderer import is_stage10_en_ready
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.multilingual.schema import PhoneEvent, lookup_ipa_info
from exp_v5_eval.metrics import check_wav_sanity
from pybot_webui.engine import LarynxStudioEngine

from .m14_data import Case, ReferenceAlignmentError, analyze, corpus, reference_spans
from .m14_probe import DB_PER_NEPER, energy_delta, equalized_wavs, load_aligner, put_on_clock
from .m15_lj_data import write_json

OUT = EXP_DIR / "samples" / "en_nat_step1"
RULER_MANIFEST = EXP_DIR / "samples" / "m14_naturalness" / "ruler" / "manifest.json"
RULER_AUDIO = EXP_DIR / "samples" / "m14_naturalness" / "ruler" / "audio"

DEV_KEYS: tuple[str, ...] = (
    "bdl_a0523",
    "bdl_a0051",
    "bdl_a0158",
    "bdl_a0223",
    "bdl_a0453",
    "bdl_a0065",
    "bdl_a0044",
    "bdl_a0254",
    "bdl_a0300",
    "bdl_a0286",
)
GROUP_NAMES: tuple[str, ...] = ("G0_base", "G1_delivery", "G2_transition", "G3_both")
OPTION_LETTERS: tuple[str, ...] = ("A", "B", "C", "D")
BLIND_SEED = 20261206
STUDIO_SEED = 2026
_STOP_IPAS = frozenset({"p", "t", "k", "b", "d", "ɡ", "g"})


def log_frame_level(log_env: np.ndarray) -> np.ndarray:
    """Per-frame RMS spectral log level in nepers."""
    return 0.5 * np.log(np.mean(np.exp(2.0 * np.asarray(log_env, dtype=np.float64)), axis=1) + 1e-18)


def build_phone_events_for_spans(
    text: str,
    phone_spans: list[Any],
) -> tuple[list[PhoneEvent], dict[str, Any]]:
    """Build PhoneEvent timeline aligned 1-to-1 with Studio Stage 10 `phone_spans`."""
    v2_phones = plan_en_v2(text)["phones"]
    sp_ipas = [str(s.phone) for s in phone_spans]
    v2_ipas = [str(p["ipa"]) for p in v2_phones]
    v2_match = sp_ipas == v2_ipas
    events: list[PhoneEvent] = []
    for idx, sp in enumerate(phone_spans):
        info = lookup_ipa_info(sp.phone)
        if v2_match:
            ph = v2_phones[idx]
            wid = f"w_{ph.get('word_idx', idx)}_{ph.get('word', '')}"
            p_fin = bool(ph.get("is_phrase_final", False))
            p_ms = float(ph.get("pause_after_ms", 0.0))
        else:
            gap_fr = (int(phone_spans[idx + 1].start) - int(sp.end)) if idx + 1 < len(phone_spans) else 0
            wid = f"w_{idx}"
            p_fin = gap_fr >= 5
            p_ms = float(max(0, gap_fr) * 5.0)
        events.append(
            PhoneEvent(
                ipa=str(sp.phone),
                allophone=str(sp.phone),
                lang="en",
                phone_key=f"en:{sp.phone}",
                prosody_tag=0,
                start_fr=int(sp.start),
                end_fr=int(sp.end),
                word_id=wid,
                word_pos=0,
                is_vowel=(info.manner in ("vowel", "diphthong")),
                is_coda=False,
                is_func_word=False,
                is_phrase_final=p_fin,
                is_pause=False,
                pause_after_ms=p_ms,
            )
        )
    return events, {"v2_ipa_exact_match": v2_match, "n_phones": len(events), "v2_len": len(v2_ipas)}


def pause_frames_and_ms(spans_arr: np.ndarray, total_frames: int) -> dict[str, Any]:
    """Measure internal silent gaps between consecutive phone spans (>= 4 frames / 20 ms)."""
    internal_gaps = [int(b0 - a1) for (_, a1), (b0, _) in zip(spans_arr, spans_arr[1:]) if b0 > a1]
    pauses = [g for g in internal_gaps if g >= 4]
    return {
        "n_pauses": len(pauses),
        "internal_pause_ms": round(sum(pauses) * 5.0, 1),
        "internal_gap_ms": round(sum(internal_gaps) * 5.0, 1),
        "speech_frames": int(np.sum(spans_arr[:, 1] - spans_arr[:, 0])),
        "total_frames": int(total_frames),
        "total_duration_s": round(float(total_frames * HOP) / float(SR), 4),
    }


def apply_delivery_controls(
    base_ctrl: LarynxControl,
    base_spans_arr: np.ndarray,
    f5_ctrl: LarynxControl,
    f5_spans_arr: np.ndarray,
) -> tuple[LarynxControl, dict[str, Any]]:
    """Apply G1 delivery: F5 pauses + durations + relative F0 contour + relative energy contour."""
    retimed = put_on_clock(base_ctrl, base_spans_arr, f5_ctrl, f5_spans_arr)
    retimed.n_samples = len(retimed.voiced) * HOP

    n_fr = len(retimed.voiced)
    speech = np.zeros(n_fr, dtype=bool)
    for a, b in f5_spans_arr:
        aa = max(0, min(n_fr, int(a)))
        bb = max(aa, min(n_fr, int(b)))
        speech[aa:bb] = True

    f5_lvl = log_frame_level(f5_ctrl.log_env)
    thresh = np.percentile(f5_lvl[speech], 90) - 34.0 / DB_PER_NEPER if np.any(speech) else -16.0
    active = speech & (f5_ctrl.voiced | (f5_lvl > thresh))

    # 1. Intra-sentence relative F0 anchored to PyBot's own sentence median
    py_v = active & retimed.voiced & (retimed.f0_hz > 40.0)
    f5_v = active & f5_ctrl.voiced & (f5_ctrl.f0_hz > 40.0)
    f0_fallback = False
    f0_corr_before = None
    f0_corr_after = None
    direct_f0_frames = 0
    interp_f0_frames = 0

    if int(np.sum(py_v)) >= 6 and int(np.sum(f5_v)) >= 6:
        med_py = float(np.median(np.log2(retimed.f0_hz[py_v])))
        med_f5 = float(np.median(np.log2(f5_ctrl.f0_hz[f5_v])))
        rel_f5_voiced = np.log2(f5_ctrl.f0_hz[f5_v]) - med_f5

        shared = py_v & f5_v
        if int(np.sum(shared)) >= 6:
            x0 = np.log2(retimed.f0_hz[shared])
            y0 = np.log2(f5_ctrl.f0_hz[shared])
            if np.std(x0) > 1e-6 and np.std(y0) > 1e-6:
                f0_corr_before = round(float(np.corrcoef(x0, y0)[0, 1]), 4)

        f5_idx = np.flatnonzero(f5_v)
        py_idx = np.flatnonzero(py_v)
        nearest_dist = np.min(np.abs(py_idx[:, None] - f5_idx[None, :]), axis=1)
        rel_interp = np.interp(py_idx.astype(np.float64), f5_idx.astype(np.float64), rel_f5_voiced)
        # Decay gracefully if a PyBot voiced frame is > 4 frames away from any F5 voiced anchor
        w_gap = np.where(nearest_dist <= 4, 1.0, np.clip(1.0 - (nearest_dist - 4) / 6.0, 0.0, 1.0))
        rel_py_orig = np.log2(retimed.f0_hz[py_v]) - med_py
        blended_rel = w_gap * rel_interp + (1.0 - w_gap) * rel_py_orig
        retimed.f0_hz[py_v] = np.clip(np.exp2(med_py + blended_rel), 55.0, 480.0)
        direct_f0_frames = int(np.sum(nearest_dist == 0))
        interp_f0_frames = int(np.sum(nearest_dist > 0))

        if int(np.sum(shared)) >= 6:
            x1 = np.log2(retimed.f0_hz[shared])
            y1 = np.log2(f5_ctrl.f0_hz[shared])
            if np.std(x1) > 1e-6 and np.std(y1) > 1e-6:
                f0_corr_after = round(float(np.corrcoef(x1, y1)[0, 1]), 4)
    else:
        f0_fallback = True

    # 2. Intra-sentence relative loudness contour (`energy_delta`, zero-median)
    matched = active & (retimed.voiced == f5_ctrl.voiced)
    lvl_fallback = False
    energy_rms_db = 0.0
    if int(np.sum(matched)) >= 12:
        gain = np.clip(energy_delta(retimed, f5_ctrl, matched), -1.5, 1.5)
        retimed.log_env[matched] = np.clip(retimed.log_env[matched] + gain[:, None], -16.0, 5.0)
        energy_rms_db = round(float(np.sqrt(np.mean((gain * DB_PER_NEPER) ** 2))), 3)
    else:
        lvl_fallback = True

    return retimed, {
        "base_timing": pause_frames_and_ms(base_spans_arr, len(base_ctrl.voiced)),
        "delivery_timing": pause_frames_and_ms(f5_spans_arr, len(retimed.voiced)),
        "matched_frames": int(np.sum(matched)),
        "active_frames": int(np.sum(active)),
        "f0_corr_before_vs_f5": f0_corr_before,
        "f0_corr_after_vs_f5": f0_corr_after,
        "direct_f0_frames": direct_f0_frames,
        "interp_f0_frames": interp_f0_frames,
        "f0_fallback": f0_fallback,
        "energy_delta_rms_db": energy_rms_db,
        "level_fallback": lvl_fallback,
    }


def _resample_frames(arr: np.ndarray, out_len: int) -> np.ndarray:
    """Linearly resample `[T, D]` array to `[out_len, D]`."""
    if len(arr) == out_len:
        return arr.copy()
    if len(arr) == 1:
        return np.repeat(arr, out_len, axis=0)
    u_src = np.linspace(0.0, 1.0, len(arr))
    u_dst = np.linspace(0.0, 1.0, out_len)
    cols = [np.interp(u_dst, u_src, arr[:, d]) for d in range(arr.shape[1])]
    return np.column_stack(cols)


def apply_stop_vowel_transitions(
    ctrl: LarynxControl,
    events: list[PhoneEvent],
    own_spans_arr: np.ndarray,
    f5_ctrl: LarynxControl,
    f5_spans_arr: np.ndarray,
) -> tuple[LarynxControl, dict[str, Any]]:
    """Apply F5 relative stop-release -> vowel-onset spectral/BAP transition on `ctrl`'s own boundaries."""
    out = ctrl.copy()
    n_py = len(out.voiced)
    n_f5 = len(f5_ctrl.voiced)
    if len(events) != len(own_spans_arr) or len(events) != len(f5_spans_arr):
        raise ValueError("Events and span arrays must align 1-to-1")

    tx_mask = np.zeros(n_py, dtype=bool)
    applied_pairs: list[dict[str, Any]] = []
    skipped_pairs: list[dict[str, Any]] = []

    for idx in range(len(events) - 1):
        ev_s = events[idx]
        ev_v = events[idx + 1]
        if ev_s.ipa not in _STOP_IPAS:
            continue
        if lookup_ipa_info(ev_v.ipa).manner not in ("vowel", "diphthong"):
            continue

        sa, sb = int(own_spans_arr[idx, 0]), int(own_spans_arr[idx, 1])
        va, vb = int(own_spans_arr[idx + 1, 0]), int(own_spans_arr[idx + 1, 1])
        fsa, fsb = int(f5_spans_arr[idx, 0]), int(f5_spans_arr[idx, 1])
        fva, fvb = int(f5_spans_arr[idx + 1, 0]), int(f5_spans_arr[idx + 1, 1])

        gap_py = va - sb
        gap_f5 = fva - fsb
        pair_tag = f"{ev_s.ipa}->{ev_v.ipa}@{idx}"
        if gap_py >= 4 or gap_f5 >= 4 or gap_py < 0 or gap_f5 < 0:
            skipped_pairs.append({"pair": pair_tag, "reason": f"gap(py={gap_py},f5={gap_f5})"})
            continue
        if (sb - sa) < 2 or (fsb - fsa) < 2 or (vb - va) < 4 or (fvb - fva) < 4:
            skipped_pairs.append({"pair": pair_tag, "reason": "too_short"})
            continue

        vc0 = va + int(0.30 * (vb - va))
        vc1 = max(vc0 + 1, va + int(0.70 * (vb - va)))
        fvc0 = fva + int(0.30 * (fvb - fva))
        fvc1 = max(fvc0 + 1, fva + int(0.70 * (fvb - fva)))

        py_core_mask = out.voiced[vc0:vc1] & (out.f0_hz[vc0:vc1] > 40.0)
        f5_core_mask = f5_ctrl.voiced[fvc0:fvc1] & (f5_ctrl.f0_hz[fvc0:fvc1] > 40.0)
        if not np.any(py_core_mask):
            py_core_mask = out.voiced[va:vb] & (out.f0_hz[va:vb] > 40.0)
            vc0, vc1 = va, vb
        if not np.any(f5_core_mask):
            f5_core_mask = f5_ctrl.voiced[fva:fvb] & (f5_ctrl.f0_hz[fva:fvb] > 40.0)
            fvc0, fvc1 = fva, fvb
        if (not np.any(py_core_mask)) or (not np.any(f5_core_mask)):
            skipped_pairs.append({"pair": pair_tag, "reason": "unvoiced_vowel_core"})
            continue

        py_env_core = np.mean(out.log_env[vc0:vc1][py_core_mask], axis=0)
        f5_env_core = np.mean(f5_ctrl.log_env[fvc0:fvc1][f5_core_mask], axis=0)
        py_bap_core = np.mean(out.bap[vc0:vc1][py_core_mask], axis=0)
        f5_bap_core = np.mean(f5_ctrl.bap[fvc0:fvc1][f5_core_mask], axis=0)

        k_rel = min(6, max(2, (sb - sa) // 2))
        f_rel = min(6, max(2, (fsb - fsa) // 2))
        r0, r1 = max(0, sb - k_rel), min(n_py, sb)
        fr0, fr1 = max(0, fsb - f_rel), min(n_f5, fsb)

        k_on = min(8, max(3, (vb - va) // 2))
        f_on = min(8, max(3, (fvb - fva) // 2))
        o0, o1 = max(0, va), min(n_py, va + k_on)
        fo0, fo1 = max(0, fva), min(n_f5, fva + f_on)

        if r1 <= r0 or fr1 <= fr0 or o1 <= o0 or fo1 <= fo0:
            skipped_pairs.append({"pair": pair_tag, "reason": "empty_slice"})
            continue

        # 1. Stop release burst relative to vowel core (bounded frame-level jump to prevent plosive clicks)
        f5_rel_delta_env = _resample_frames(f5_ctrl.log_env[fr0:fr1] - f5_env_core[None, :], r1 - r0)
        f5_rel_delta_bap = _resample_frames(f5_ctrl.bap[fr0:fr1] - f5_bap_core[None, :], r1 - r0)
        raw_rel_env = py_env_core[None, :] + np.clip(f5_rel_delta_env, -4.5, 4.5)
        tgt_rel_env = ctrl.log_env[r0:r1] + np.clip(raw_rel_env - ctrl.log_env[r0:r1], -2.2, 2.2)
        rel_lvl_shift = np.clip(
            log_frame_level(tgt_rel_env) - log_frame_level(ctrl.log_env[r0:r1]),
            -0.9,
            0.9,
        )
        tgt_rel_env = tgt_rel_env + (
            rel_lvl_shift - (log_frame_level(tgt_rel_env) - log_frame_level(ctrl.log_env[r0:r1]))
        )[:, None]
        tgt_rel_bap = np.clip(py_bap_core[None, :] + f5_rel_delta_bap, 0.002, 0.995)
        w_rel = np.linspace(0.35, 1.0, r1 - r0)[:, None]
        out.log_env[r0:r1] = np.clip((1.0 - w_rel) * ctrl.log_env[r0:r1] + w_rel * tgt_rel_env, -16.0, 5.0)
        out.bap[r0:r1] = np.clip((1.0 - w_rel) * ctrl.bap[r0:r1] + w_rel * tgt_rel_bap, 0.002, 0.995)

        # 2. Vowel onset trajectory tapering smoothly to zero into PyBot's own vowel core
        f5_on_delta_env = _resample_frames(f5_ctrl.log_env[fo0:fo1] - f5_env_core[None, :], o1 - o0)
        f5_on_delta_bap = _resample_frames(f5_ctrl.bap[fo0:fo1] - f5_bap_core[None, :], o1 - o0)
        raw_on_env = py_env_core[None, :] + np.clip(f5_on_delta_env, -3.5, 3.5)
        tgt_on_env = ctrl.log_env[o0:o1] + np.clip(raw_on_env - ctrl.log_env[o0:o1], -2.0, 2.0)
        on_lvl_shift = np.clip(
            log_frame_level(tgt_on_env) - log_frame_level(ctrl.log_env[o0:o1]),
            -0.8,
            0.8,
        )
        tgt_on_env = tgt_on_env + (
            on_lvl_shift - (log_frame_level(tgt_on_env) - log_frame_level(ctrl.log_env[o0:o1]))
        )[:, None]
        tgt_on_bap = np.clip(py_bap_core[None, :] + f5_on_delta_bap, 0.002, 0.995)
        w_on = (0.5 * (1.0 + np.cos(np.pi * np.linspace(0.0, 1.0, o1 - o0))))[:, None]
        out.log_env[o0:o1] = np.clip((1.0 - w_on) * ctrl.log_env[o0:o1] + w_on * tgt_on_env, -16.0, 5.0)
        out.bap[o0:o1] = np.clip((1.0 - w_on) * ctrl.bap[o0:o1] + w_on * tgt_on_bap, 0.002, 0.995)

        tx_mask[r0:r1] = True
        tx_mask[o0:o1] = True
        applied_pairs.append({
            "pair": pair_tag,
            "release_frames": [r0, r1],
            "onset_frames": [o0, o1],
        })

    inside_rms_db = (
        round(float(np.sqrt(np.mean(((out.log_env[tx_mask] - ctrl.log_env[tx_mask]) * DB_PER_NEPER) ** 2))), 3)
        if np.any(tx_mask)
        else 0.0
    )
    outside_max = float(np.max(np.abs(out.log_env[~tx_mask] - ctrl.log_env[~tx_mask]))) if np.any(~tx_mask) else 0.0
    return out, {
        "n_applied": len(applied_pairs),
        "n_skipped": len(skipped_pairs),
        "applied_pairs": applied_pairs,
        "skipped_pairs": skipped_pairs,
        "tx_frames": int(np.sum(tx_mask)),
        "inside_env_rms_db": inside_rms_db,
        "outside_env_max_abs_diff": outside_max,
    }


def _controls_match(a: LarynxControl, b: LarynxControl) -> bool:
    return bool(
        np.array_equal(a.log_env, b.log_env)
        and np.array_equal(a.f0_hz, b.f0_hz)
        and np.array_equal(a.bap, b.bap)
        and np.array_equal(a.voiced, b.voiced)
    )


def _encode_wav_b64(wav_path: Path) -> str:
    return base64.b64encode(wav_path.read_bytes()).decode("ascii")


def build_blind_html(blind_items: list[dict[str, Any]], out_html: Path) -> None:
    """Write self-contained A/B/C/D blind listening page with zero condition leakage."""
    payload = {
        "schema": "en-nat-step1-blind-v1",
        "options": list(OPTION_LETTERS),
        "cases": [
            {
                "id": it["blind_id"],
                "text": it["text"],
                "audio": {opt: _encode_wav_b64(Path(it["wav_paths"][opt])) for opt in OPTION_LETTERS},
            }
            for it in blind_items
        ],
    }
    html = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PyBotTTS 纯英文自然度第 1 步 · 匿名四组试听（BDL 10 句）</title>
<style>
:root{color-scheme:dark;--bg:#11171a;--card:#1a2428;--line:#32444a;--ink:#eef3f2;--muted:#a8bab8;--mint:#8de2c9}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 "Microsoft YaHei",system-ui,sans-serif}
main{max-width:960px;margin:auto;padding:28px 18px 60px}h1{margin:0 0 8px;font-size:24px}
.intro{color:var(--muted);margin:0 0 16px}
.toolbar{display:flex;gap:12px;align-items:center;margin-bottom:18px;flex-wrap:wrap}
button,select,input{color:var(--ink);background:var(--bg);border:1px solid var(--line);border-radius:7px;font:inherit;padding:6px 11px}
button{cursor:pointer}button:hover{border-color:var(--mint)}button[aria-pressed=true],.export{background:var(--mint);color:#122420;border-color:var(--mint);font-weight:600}
article{margin:16px 0;padding:18px;border:1px solid var(--line);border-radius:12px;background:var(--card)}
.meta{color:var(--muted);font-size:13px;margin:0 0 4px}h2{margin:0 0 12px;font-size:19px}
.btns{display:flex;gap:8px;flex-wrap:wrap;margin:8px 0}
audio{display:block;width:min(100%,540px);margin:10px 0}
.eval{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-top:8px}
.eval input{flex:1 1 260px}
</style>
</head>
<body>
<main>
<h1>纯英文自然度第 1 步：匿名四组诊断试听（BDL 开发集 10 句）</h1>
<p class="intro">每句包含 A / B / C / D 四个匿名版本（已按句做同响度对齐）。请盲听判断哪组改动真正听得出更自然、哪组改善了读法或过渡。</p>
<div class="toolbar">
  <button class="export" id="exportBtn" type="button">导出试听结果 JSON</button>
  <span id="prog" class="intro"></span>
</div>
<div id="list"></div>
</main>
<script id="pack" type="application/json">__PACK__</script>
<script>
const pack = JSON.parse(document.querySelector('#pack').textContent);
const storeKey = 'PyBotTTS:en_nat_step1:blind_v1';
let saved = {};
try { saved = JSON.parse(localStorage.getItem(storeKey) || '{}'); } catch {}
const listEl = document.querySelector('#list');
const progEl = document.querySelector('#prog');
let activeAudio = null;

function persist() {
  try { localStorage.setItem(storeKey, JSON.stringify(saved)); } catch {}
  const done = pack.cases.filter(c => (saved[c.id]?.best || '') !== '').length;
  progEl.textContent = `已评价 ${done} / ${pack.cases.length} 句`;
}

for (const item of pack.cases) {
  const card = document.createElement('article');
  const rec = saved[item.id] ??= { best: '', ranking: '', heard: [], notes: '' };
  const pMeta = document.createElement('p');
  pMeta.className = 'meta';
  pMeta.textContent = `开发句 ${item.id}`;
  const h = document.createElement('h2');
  h.textContent = item.text;
  h.lang = 'en';

  const player = document.createElement('audio');
  player.controls = true;
  player.preload = 'none';
  player.addEventListener('play', () => {
    if (activeAudio && activeAudio !== player) activeAudio.pause();
    activeAudio = player;
  });

  const btns = document.createElement('div');
  btns.className = 'btns';
  const btnMap = new Map();
  for (const opt of pack.options) {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = `版本 ${opt}`;
    b.addEventListener('click', () => {
      for (const [k, el] of btnMap) el.setAttribute('aria-pressed', String(k === opt));
      if (!rec.heard.includes(opt)) { rec.heard.push(opt); persist(); }
      player.src = 'data:audio/wav;base64,' + item.audio[opt];
      player.play().catch(() => {});
    });
    btns.append(b);
    btnMap.set(opt, b);
  }

  const evalRow = document.createElement('div');
  evalRow.className = 'eval';
  const sel = document.createElement('select');
  sel.add(new Option('哪版最自然？', ''));
  for (const opt of pack.options) sel.add(new Option(`版本 ${opt}`, opt));
  sel.add(new Option('差别很小 / 难区分', 'tie'));
  sel.value = rec.best || '';
  sel.addEventListener('change', () => { rec.best = sel.value; persist(); });

  const rank = document.createElement('input');
  rank.placeholder = '排序如 D>B>C>A（选填）';
  rank.value = rec.ranking || '';
  rank.addEventListener('input', () => { rec.ranking = rank.value; persist(); });

  const note = document.createElement('input');
  note.placeholder = '听感记录：哪处停顿/节奏/爆破过渡变好或怪异';
  note.value = rec.notes || '';
  note.addEventListener('input', () => { rec.notes = note.value; persist(); });

  evalRow.append(sel, rank, note);
  card.append(pMeta, h, btns, player, evalRow);
  listEl.append(card);
}
persist();

document.querySelector('#exportBtn').addEventListener('click', () => {
  const blob = new Blob([JSON.stringify({ schema: pack.schema, answers: saved }, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'en_nat_step1_blind_answers.json';
  a.click();
});
</script>
</body>
</html>
"""
    raw_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    out_html.write_text(html.replace("__PACK__", raw_json), encoding="utf-8")


def run_step1(*, out_dir: Path = OUT, log=print) -> dict[str, Any]:
    if not is_stage10_en_ready():
        raise RuntimeError("Stage 10 English assets are required for en_nat_step1")

    mf = json.loads(RULER_MANIFEST.read_text(encoding="utf-8"))
    by_key = {str(t["key"]): t for t in mf["trials"]}
    bdl_enroll_paths = [REPO_ROOT / p for p in mf["enrollment"]["bdl"]]
    bdl_prof = extract_clone_profile_from_wavs(bdl_enroll_paths, name="bdl_dev", profile_id="en_nat_step1_bdl")

    eng = LarynxStudioEngine()
    eng.ensure_ready()
    with eng._clone_lock:
        eng._clone_profiles["en_nat_step1_bdl"] = bdl_prof

    data = corpus()
    aligner = load_aligner(data)

    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(BLIND_SEED)

    rows: list[dict[str, Any]] = []
    alignment_failures: list[dict[str, Any]] = []
    blind_items: list[dict[str, Any]] = []
    blind_key: dict[str, Any] = {}

    from pybot_webui import crossling as _cw
    real_s10 = _cw.build_stage10_en_control
    real_render = eng._render_larynx_v2

    def _synth_with_verify(text: str, transform_fn):
        s10_hits = 0
        captured_in: list[LarynxControl] = []
        captured_voc: list[LarynxControl] = []
        spans_out: list[Any] = []

        def _s10_spy(*a, **kw):
            nonlocal s10_hits
            s10_hits += 1
            return real_s10(*a, **kw)

        def _render_spy(control, **kw):
            captured_voc.append(control.copy())
            return real_render(control, **kw)

        def _wrapped_transform(ctrl_in, spans):
            spans_out[:] = list(spans)
            res = transform_fn(ctrl_in, spans)
            captured_in.append(res.copy())
            return res

        with patch.object(_cw, "build_stage10_en_control", _s10_spy), patch.object(eng, "_render_larynx_v2", _render_spy):
            clip = eng.synthesize_segment(
                text,
                {
                    "engine_mode": "studio",
                    "clone_profile_id": "en_nat_step1_bdl",
                    "clone_f0": True,
                    "clone_rate": False,
                    "seed": STUDIO_SEED,
                },
                english_phone_transform=_wrapped_transform,
            )

        stage10_ok = s10_hits == 1 and len(spans_out) > 0
        voc_ok = len(captured_voc) == 1 and len(captured_in) == 1 and _controls_match(captured_voc[0], captured_in[0])
        if not stage10_ok:
            raise RuntimeError(f"Expected Stage 10 EN path (hits={s10_hits}, spans={len(spans_out)})")
        if not voc_ok:
            raise RuntimeError("Transformed LarynxControl did not match vocoder input")
        return clip, spans_out, captured_voc[0], True, True

    for s_idx, key in enumerate(DEV_KEYS, start=1):
        trial = by_key[key]
        text = str(trial["text"])
        uid = str(trial["uid"])
        f5_path = RULER_AUDIO / key / "f5.flac"
        f5_case = Case("en", "bdl", uid, text, f5_path, "GMM")

        # G0: baseline first so we have exact Stage 10 spans and base LarynxControl
        base_holder: dict[str, Any] = {}

        def _g0_xform(ctrl_in, spans):
            base_holder["ctrl"] = ctrl_in.copy()
            return ctrl_in.copy()

        clip_g0, studio_spans, voc_g0, s10_0, voc_0 = _synth_with_verify(text, _g0_xform)
        base_ctrl = base_holder["ctrl"]
        base_spans_arr = np.asarray([(int(s.start), int(s.end)) for s in studio_spans], dtype=int)
        events, ev_meta = build_phone_events_for_spans(text, studio_spans)

        # F5 analysis + forced alignment
        f5_wave, f5_ctrl = analyze(f5_case)
        try:
            f5_spans_arr = reference_spans(f5_case, data, aligner, f5_wave, f5_ctrl, events, force_align=True)
        except ReferenceAlignmentError as err:
            alignment_failures.append({"key": key, "text": text, "error": str(err)})
            log(f"[Step1] ALIGNMENT FAILED for {key}: {err}", flush=True)
            continue

        diag: dict[str, Any] = {}

        # G1: delivery only
        def _g1_xform(ctrl_in, spans):
            c1, d1 = apply_delivery_controls(ctrl_in, np.asarray([(s.start, s.end) for s in spans], dtype=int), f5_ctrl, f5_spans_arr)
            diag["G1"] = d1
            return c1

        clip_g1, _, voc_g1, s10_1, voc_1 = _synth_with_verify(text, _g1_xform)

        # G2: transition only on G0's own boundaries
        def _g2_xform(ctrl_in, spans):
            sp_arr = np.asarray([(s.start, s.end) for s in spans], dtype=int)
            c2, d2 = apply_stop_vowel_transitions(ctrl_in, events, sp_arr, f5_ctrl, f5_spans_arr)
            diag["G2"] = d2
            return c2

        clip_g2, _, voc_g2, s10_2, voc_2 = _synth_with_verify(text, _g2_xform)

        # G3: delivery + transition on G1's own boundaries (`f5_spans_arr`)
        def _g3_xform(ctrl_in, spans):
            sp_arr = np.asarray([(s.start, s.end) for s in spans], dtype=int)
            c1, d1 = apply_delivery_controls(ctrl_in, sp_arr, f5_ctrl, f5_spans_arr)
            c3, d3 = apply_stop_vowel_transitions(c1, events, f5_spans_arr, f5_ctrl, f5_spans_arr)
            diag["G3_delivery"] = d1
            diag["G3"] = d3
            return c3

        clip_g3, _, voc_g3, s10_3, voc_3 = _synth_with_verify(text, _g3_xform)

        # Loudness-equalize the 4 groups per sentence on active speech spans at -20.0 dBFS
        sounds = {
            "G0_base": clip_g0.samples,
            "G1_delivery": clip_g1.samples,
            "G2_transition": clip_g2.samples,
            "G3_both": clip_g3.samples,
        }
        g0_span = (int(base_spans_arr[0, 0] * HOP), min(len(clip_g0.samples), int(base_spans_arr[-1, 1] * HOP)))
        f5_span = (int(f5_spans_arr[0, 0] * HOP), min(len(clip_g1.samples), int(f5_spans_arr[-1, 1] * HOP)))
        active_map = {
            "G0_base": g0_span,
            "G1_delivery": f5_span,
            "G2_transition": g0_span,
            "G3_both": f5_span,
        }
        tmp_eq_dir = out_dir / "_tmp_eq" / key
        eq_db = equalized_wavs(tmp_eq_dir, sounds, active_map, target_db=-20.0)

        # Shuffle into opaque blind filenames (`s01_optA.wav` .. `s01_optD.wav`) and delete raw condition names
        blind_id = f"s{s_idx:02d}"
        perm = [GROUP_NAMES[i] for i in rng.permutation(len(GROUP_NAMES))]
        opt_to_wav: dict[str, str] = {}
        opt_to_group: dict[str, str] = {}
        for opt, grp in zip(OPTION_LETTERS, perm):
            src_w = tmp_eq_dir / f"{grp}.wav"
            dst_w = audio_dir / f"{blind_id}_opt{opt}.wav"
            dst_w.write_bytes(src_w.read_bytes())
            src_w.unlink()
            opt_to_wav[opt] = str(dst_w)
            opt_to_group[opt] = grp
        tmp_eq_dir.rmdir()

        eq_g0, _ = sf.read(opt_to_wav[OPTION_LETTERS[perm.index("G0_base")]], dtype="float64")
        eq_g2, _ = sf.read(opt_to_wav[OPTION_LETTERS[perm.index("G2_transition")]], dtype="float64")
        g2_vs_g0_max_diff = float(np.max(np.abs(eq_g2 - eq_g0)))

        # Verify vocoder sanity + non-identity on active edits
        sanity = {
            g: check_wav_sanity(sf.read(opt_to_wav[OPTION_LETTERS[perm.index(g)]], dtype="float64")[0], SR)["ok"]
            for g in GROUP_NAMES
        }
        d1 = diag["G1"]
        d2 = diag["G2"]
        d3 = diag["G3"]
        row = {
            "blind_id": blind_id,
            "key": key,
            "text": text,
            "stage10_verified_all": bool(s10_0 and s10_1 and s10_2 and s10_3),
            "vocoder_entry_verified_all": bool(voc_0 and voc_1 and voc_2 and voc_3),
            "alignment_status": "ok",
            "phone_metadata_fallback": (not ev_meta["v2_ipa_exact_match"]),
            "n_phones": ev_meta["n_phones"],
            "base_duration_s": d1["base_timing"]["total_duration_s"],
            "delivery_duration_s": d1["delivery_timing"]["total_duration_s"],
            "base_pause_ms": d1["base_timing"]["internal_pause_ms"],
            "delivery_pause_ms": d1["delivery_timing"]["internal_pause_ms"],
            "base_n_pauses": d1["base_timing"]["n_pauses"],
            "delivery_n_pauses": d1["delivery_timing"]["n_pauses"],
            "f0_corr_before_vs_f5": d1["f0_corr_before_vs_f5"],
            "f0_corr_after_vs_f5": d1["f0_corr_after_vs_f5"],
            "direct_f0_frames": d1["direct_f0_frames"],
            "interp_f0_frames": d1["interp_f0_frames"],
            "f0_fallback": d1["f0_fallback"],
            "energy_delta_rms_db": d1["energy_delta_rms_db"],
            "level_fallback": d1["level_fallback"],
            "g2_n_stop_vowel_applied": d2["n_applied"],
            "g2_n_stop_vowel_skipped": d2["n_skipped"],
            "g2_skipped_reasons": d2["skipped_pairs"],
            "g2_tx_frames": d2["tx_frames"],
            "g2_inside_env_rms_db": d2["inside_env_rms_db"],
            "g2_outside_env_max_diff": d2["outside_env_max_abs_diff"],
            "g2_vs_g0_wav_max_abs_diff": round(g2_vs_g0_max_diff, 6),
            "g3_n_stop_vowel_applied": d3["n_applied"],
            "g3_inside_env_rms_db": d3["inside_env_rms_db"],
            "g3_outside_env_max_diff": d3["outside_env_max_abs_diff"],
            "equalized_level_dbfs": round(eq_db, 3),
            "wav_sanity_ok": sanity,
        }
        rows.append(row)
        blind_items.append({"blind_id": blind_id, "key": key, "text": text, "wav_paths": opt_to_wav})
        blind_key[blind_id] = {"key": key, "text": text, "mapping": opt_to_group}
        log(
            f"[Step1] {blind_id} ({key}): dur={row['base_duration_s']:.2f}->{row['delivery_duration_s']:.2f}s "
            f"f0_r={row['f0_corr_before_vs_f5']}->{row['f0_corr_after_vs_f5']} "
            f"lvl={row['energy_delta_rms_db']:.2f}dB tx={row['g2_n_stop_vowel_applied']} "
            f"out_diff={row['g2_outside_env_max_diff']:.1e}",
            flush=True,
        )

    tmp_root = out_dir / "_tmp_eq"
    if tmp_root.is_dir():
        tmp_root.rmdir()

    out_html = out_dir / "listen_blind.html"
    build_blind_html(blind_items, out_html)

    manifest_out = {
        "schema": "en-nat-step1-manifest-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "rerun_command": r"D:\Anaconda\python.exe -X utf8 -B -m tools.naturalness.en_nat_step1",
        "runtime_neural_weights_mb": 0.0,
        "speaker": "bdl",
        "enrollment_paths": list(mf["enrollment"]["bdl"]),
        "studio_params": {
            "engine_mode": "studio",
            "clone_f0": True,
            "clone_rate": False,
            "seed": STUDIO_SEED,
        },
        "groups": {
            "G0_base": "Original Studio Stage 10 BDL baseline",
            "G1_delivery": "F5 pauses + phone durations + intra-sentence relative F0 + energy_delta",
            "G2_transition": "F5 stop-release -> vowel-onset relative spectral/BAP transition on G0 own phone boundaries",
            "G3_both": "G1 delivery + stop-release -> vowel-onset relative transition on G1 own phone boundaries",
        },
        "dev_keys": list(DEV_KEYS),
        "blind_seed": BLIND_SEED,
        "listen_html": str(out_html),
        "audio_files": {it["blind_id"]: it["wav_paths"] for it in blind_items},
    }
    results_out = {
        "schema": "en-nat-step1-results-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n_attempted": len(DEV_KEYS),
        "n_aligned": len(rows),
        "alignment_failures": alignment_failures,
        "all_stage10_verified": all(r["stage10_verified_all"] for r in rows),
        "all_vocoder_entry_verified": all(r["vocoder_entry_verified_all"] for r in rows),
        "rows": rows,
    }
    write_json(out_dir / "manifest.json", manifest_out)
    write_json(out_dir / "results.json", results_out)
    write_json(out_dir / "blind_key.json", {"schema": "en-nat-step1-blind-key-v1", "items": blind_key})
    return results_out


def main() -> None:
    ap = argparse.ArgumentParser(description="English Naturalness Step 1: 4-group BDL diagnostic pack.")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    args = ap.parse_args()
    res = run_step1(out_dir=args.out_dir)
    print(
        f"[Step1-Done] aligned={res['n_aligned']}/{res['n_attempted']} "
        f"stage10_ok={res['all_stage10_verified']} vocoder_ok={res['all_vocoder_entry_verified']} "
        f"failures={len(res['alignment_failures'])}",
        flush=True,
    )


if __name__ == "__main__":
    main()
