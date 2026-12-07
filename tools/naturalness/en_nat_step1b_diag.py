"""BDL 5-Sentence Vocoder Expressivity & Full-Phone Motion Diagnostic Pack (Step 1b).

Compares 4 Studio-rendered conditions (blind A/B/C/D) against raw F5 reference:
  - `G0_base`: Unmodified Studio Stage 10 BDL baseline.
  - `G3_both`: Step 1 delivery + localized stop-release -> vowel-onset transition.
  - `D_motion`: `G1` delivery + within-phone relative spectral motion across ALL phones
    (`m14_localize.phone_components` + `exchange_envelope`), keeping each phone's static mean.
  - `C0_F5`: Full analyzed F5 LarynxControl (`f5_ctrl`) fed directly into Studio's
    `_render_larynx_v2` (testing the PyBot vocoder expressivity ceiling).
  - `F5_raw`: Original decoded 24 kHz `f5.flac` upper-bound reference.

Run:
    D:\\Anaconda\\python.exe -X utf8 -B -m tools.naturalness.en_nat_step1b_diag
"""

from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import soundfile as sf

from exp_20_pybot_larynx import EXP_DIR, HOP, REPO_ROOT, SR
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames
from exp_20_pybot_larynx.clone.probe_english_envelope import exchange_envelope
from exp_20_pybot_larynx.clone.probe_paired_timbre import visible_wave
from exp_20_pybot_larynx.clone.profile import extract_clone_profile_from_wavs
from exp_20_pybot_larynx.crossling.en_stage10_renderer import is_stage10_en_ready
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_v5_eval.metrics import check_wav_sanity
from pybot_webui.engine import LarynxStudioEngine

from .en_nat_step1 import (
    OPTION_LETTERS,
    RULER_AUDIO,
    RULER_MANIFEST,
    STUDIO_SEED,
    apply_delivery_controls,
    apply_stop_vowel_transitions,
    build_phone_events_for_spans,
    log_frame_level,
)
from .m14_data import Case, analyze, corpus, reference_spans
from .m14_f5_replay import same_clock_error
from .m14_localize import phone_components
from .m14_probe import DB_PER_NEPER, equalized_wavs, load_aligner, wave_metrics
from .m15_lj_data import write_json

OUT = EXP_DIR / "samples" / "en_nat_step1b"
DIAG_KEYS: tuple[str, ...] = (
    "bdl_a0051",  # s02
    "bdl_a0223",  # s04
    "bdl_a0453",  # s05
    "bdl_a0044",  # s07
    "bdl_a0300",  # s09
)
BLIND_GROUPS: tuple[str, ...] = ("G0_base", "G3_both", "D_motion", "C0_F5")
BLIND_SEED = 20261207


def apply_delivery_plus_phone_motion(
    base_ctrl: LarynxControl,
    base_spans_arr: np.ndarray,
    f5_ctrl: LarynxControl,
    f5_spans_arr: np.ndarray,
) -> tuple[LarynxControl, dict[str, Any]]:
    """Apply G1 delivery + within-phone relative spectral motion across ALL phones (`D_motion`)."""
    c1, d1 = apply_delivery_controls(base_ctrl, base_spans_arr, f5_ctrl, f5_spans_arr)
    n_fr = len(c1.voiced)
    speech = np.zeros(n_fr, dtype=bool)
    for a, b in f5_spans_arr:
        aa = max(0, min(n_fr, int(a)))
        bb = max(aa, min(n_fr, int(b)))
        speech[aa:bb] = True
    f5_lvl = log_frame_level(f5_ctrl.log_env)
    thresh = np.percentile(f5_lvl[speech], 90) - 34.0 / DB_PER_NEPER if np.any(speech) else -16.0
    active = speech & (f5_ctrl.voiced | (f5_lvl > thresh))
    matched = active & (c1.voiced == f5_ctrl.voiced)

    delta = f5_ctrl.log_env - c1.log_env
    _, motion = phone_components(delta, f5_spans_arr, matched, f5_ctrl.voiced)
    motion_clipped = np.clip(motion, -2.5, 2.5)
    out = exchange_envelope(c1, np.clip(c1.log_env + motion_clipped, -16.0, 5.0), matched)

    # Verify per-frame power preservation (`exchange_envelope`) & motion magnitude
    env_diff = out.log_env - c1.log_env
    lvl_diff_db = np.abs(log_frame_level(out.log_env) - log_frame_level(c1.log_env)) * DB_PER_NEPER
    mean_resid, _ = phone_components(env_diff, f5_spans_arr, matched, f5_ctrl.voiced)
    motion_rms_db = (
        round(float(np.sqrt(np.mean((env_diff[matched] * DB_PER_NEPER) ** 2))), 3)
        if np.any(matched)
        else 0.0
    )
    frame_power_max_db = (
        round(float(np.max(lvl_diff_db[matched])), 9)
        if np.any(matched)
        else 0.0
    )
    mean_shift_max_db = (
        round(float(np.max(np.abs(mean_resid[matched])) * DB_PER_NEPER), 6)
        if np.any(matched)
        else 0.0
    )
    return out, {
        **d1,
        "motion_matched_frames": int(np.sum(matched)),
        "motion_rms_db": motion_rms_db,
        "frame_power_max_diff_db": frame_power_max_db,
        "phone_mean_residual_max_db": mean_shift_max_db,
    }


def build_c0_f5_control(base_ctrl: LarynxControl, f5_ctrl: LarynxControl) -> LarynxControl:
    """Adapt analyzed F5 LarynxControl for clean entry into Studio's `_render_larynx_v2`."""
    n_fr = len(f5_ctrl.voiced)

    def _fill_arr(src_arr: np.ndarray | None, fallback_ref: np.ndarray | None, default_val: float) -> np.ndarray:
        if src_arr is not None and len(src_arr) == n_fr and np.all(np.isfinite(src_arr)):
            return np.asarray(src_arr, dtype=np.float64).copy()
        val = float(np.median(fallback_ref)) if (fallback_ref is not None and len(fallback_ref) > 0) else default_val
        return np.full(n_fr, val, dtype=np.float64)

    return LarynxControl(
        f0_hz=np.asarray(f5_ctrl.f0_hz, dtype=np.float64).copy(),
        voiced=np.asarray(f5_ctrl.voiced, dtype=bool).copy(),
        log_env=np.clip(np.asarray(f5_ctrl.log_env, dtype=np.float64), -16.0, 5.0),
        bap=np.clip(np.asarray(f5_ctrl.bap, dtype=np.float64), 0.002, 0.995),
        glottal_tilt_db_per_oct=_fill_arr(f5_ctrl.glottal_tilt_db_per_oct, base_ctrl.glottal_tilt_db_per_oct, 0.0),
        jitter_frac=_fill_arr(f5_ctrl.jitter_frac, base_ctrl.jitter_frac, 0.005),
        shimmer_frac=_fill_arr(f5_ctrl.shimmer_frac, base_ctrl.shimmer_frac, 0.025),
        n_samples=n_fr * HOP,
        rd=_fill_arr(f5_ctrl.rd, base_ctrl.rd, 1.05),
    )


def _controls_match(a: LarynxControl, b: LarynxControl) -> bool:
    return bool(
        np.array_equal(a.log_env, b.log_env)
        and np.array_equal(a.f0_hz, b.f0_hz)
        and np.array_equal(a.bap, b.bap)
        and np.array_equal(a.voiced, b.voiced)
    )


def _encode_wav_b64(wav_path: Path) -> str:
    return base64.b64encode(wav_path.read_bytes()).decode("ascii")


def build_diag_html(items: list[dict[str, Any]], out_html: Path) -> None:
    """Build standalone 5-sentence listening page with blind A/B/C/D options + labeled F5 upper bound."""
    payload = {
        "schema": "en-nat-step1b-diag-v1",
        "options": list(OPTION_LETTERS),
        "cases": [
            {
                "id": it["diag_id"],
                "text": it["text"],
                "audio": {
                    **{opt: _encode_wav_b64(Path(it["blind_wavs"][opt])) for opt in OPTION_LETTERS},
                    "F5_raw": _encode_wav_b64(Path(it["f5_ref_wav"])),
                },
            }
            for it in items
        ],
    }
    html = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PyBotTTS 纯英文自然度 1b：发声器表达上限与全句音素动态诊断（5 句）</title>
<style>
:root{color-scheme:dark;--bg:#11171a;--card:#1a2428;--line:#32444a;--ink:#eef3f2;--muted:#a8bab8;--mint:#8de2c9;--amber:#f3c87a}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 "Microsoft YaHei",system-ui,sans-serif}
main{max-width:980px;margin:auto;padding:28px 18px 60px}h1{margin:0 0 8px;font-size:23px}
.intro{color:var(--muted);margin:0 0 16px}
.toolbar{display:flex;gap:12px;align-items:center;margin-bottom:18px;flex-wrap:wrap}
button,select,input{color:var(--ink);background:var(--bg);border:1px solid var(--line);border-radius:7px;font:inherit;padding:6px 11px}
button{cursor:pointer}button:hover{border-color:var(--mint)}
button[aria-pressed=true],.export{background:var(--mint);color:#122420;border-color:var(--mint);font-weight:600}
button.ref{border-color:var(--amber);color:var(--amber)}
button.ref[aria-pressed=true]{background:var(--amber);color:#241a08}
article{margin:16px 0;padding:18px;border:1px solid var(--line);border-radius:12px;background:var(--card)}
.meta{color:var(--muted);font-size:13px;margin:0 0 4px}h2{margin:0 0 12px;font-size:19px}
.btns{display:flex;gap:8px;flex-wrap:wrap;margin:8px 0}
audio{display:block;width:min(100%,560px);margin:10px 0}
.eval{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-top:8px}
.eval input{flex:1 1 240px}
</style>
</head>
<body>
<main>
<h1>纯英文自然度 1b：发声器上限与全句音素动态诊断（5 句）</h1>
<p class="intro">每句包含 A / B / C / D 四个匿名合成版本 + 1 个已标明的「F5 原声上限」（已按活跃语音 -20 dBFS 同响度对齐）。请先听 F5 原声作参照，再判断哪个匿名版本最接近自然真人，以及离 F5 还有多远。</p>
<div class="toolbar">
  <button class="export" id="exportBtn" type="button">导出诊断试听 JSON</button>
  <span id="prog" class="intro"></span>
</div>
<div id="list"></div>
</main>
<script id="pack" type="application/json">__PACK__</script>
<script>
const pack = JSON.parse(document.querySelector('#pack').textContent);
const storeKey = 'PyBotTTS:en_nat_step1b:diag_v1';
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
  const rec = saved[item.id] ??= { best: '', gap: '', ranking: '', heard: [], notes: '' };
  const pMeta = document.createElement('p');
  pMeta.className = 'meta';
  pMeta.textContent = `诊断句 ${item.id}`;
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
  const choices = [...pack.options.map(o => [o, `版本 ${o}`, false]), ['F5_raw', '参考上限：F5 原声', true]];
  for (const [key, label, isRef] of choices) {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = label;
    if (isRef) b.className = 'ref';
    b.addEventListener('click', () => {
      for (const [k, el] of btnMap) el.setAttribute('aria-pressed', String(k === key));
      if (!rec.heard.includes(key)) { rec.heard.push(key); persist(); }
      player.src = 'data:audio/wav;base64,' + item.audio[key];
      player.play().catch(() => {});
    });
    btns.append(b);
    btnMap.set(key, b);
  }

  const evalRow = document.createElement('div');
  evalRow.className = 'eval';
  const sel = document.createElement('select');
  sel.add(new Option('哪版最自然 / 最接近 F5？', ''));
  for (const opt of pack.options) sel.add(new Option(`版本 ${opt}`, opt));
  sel.add(new Option('四版差不多 / 仍分不出', 'tie'));
  sel.value = rec.best || '';
  sel.addEventListener('change', () => { rec.best = sel.value; persist(); });

  const gapSel = document.createElement('select');
  gapSel.add(new Option('最好那版离 F5 原声？', ''));
  gapSel.add(new Option('很接近 F5（说明发声器上限够用）', 'close_to_f5'));
  gapSel.add(new Option('介于两者之间（改善明显但仍有差距）', 'partial_gap'));
  gapSel.add(new Option('仍然明显合成感，像 PyBot（瓶颈在发声器）', 'far_from_f5'));
  gapSel.value = rec.gap || '';
  gapSel.addEventListener('change', () => { rec.gap = gapSel.value; persist(); });

  const rank = document.createElement('input');
  rank.placeholder = '排序如 D>B>C>A（选填）';
  rank.value = rec.ranking || '';
  rank.addEventListener('input', () => { rec.ranking = rank.value; persist(); });

  const note = document.createElement('input');
  note.placeholder = '备注：哪版音质/自然度跳变明显，或仍发虚/电音';
  note.value = rec.notes || '';
  note.addEventListener('input', () => { rec.notes = note.value; persist(); });

  evalRow.append(sel, gapSel, rank, note);
  card.append(pMeta, h, btns, player, evalRow);
  listEl.append(card);
}
persist();

document.querySelector('#exportBtn').addEventListener('click', () => {
  const blob = new Blob([JSON.stringify({ schema: pack.schema, answers: saved }, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'en_nat_step1b_diag_answers.json';
  a.click();
});
</script>
</body>
</html>
"""
    raw_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    out_html.write_text(html.replace("__PACK__", raw_json), encoding="utf-8")


def run_step1b(*, out_dir: Path = OUT, log=print) -> dict[str, Any]:
    if not is_stage10_en_ready():
        raise RuntimeError("Stage 10 English assets are required")

    mf = json.loads(RULER_MANIFEST.read_text(encoding="utf-8"))
    by_key = {str(t["key"]): t for t in mf["trials"]}
    bdl_enroll_paths = [REPO_ROOT / p for p in mf["enrollment"]["bdl"]]
    bdl_prof = extract_clone_profile_from_wavs(bdl_enroll_paths, name="bdl_dev", profile_id="en_nat_step1b_bdl")

    eng = LarynxStudioEngine()
    eng.ensure_ready()
    with eng._clone_lock:
        eng._clone_profiles["en_nat_step1b_bdl"] = bdl_prof

    data = corpus()
    aligner = load_aligner(data)
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(BLIND_SEED)

    from pybot_webui import crossling as _cw
    real_s10 = _cw.build_stage10_en_control
    real_render = eng._render_larynx_v2

    def _synth(text: str, transform_fn):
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

        def _wrapped(ctrl_in, spans):
            spans_out[:] = list(spans)
            res = transform_fn(ctrl_in, spans)
            captured_in.append(res.copy())
            return res

        with patch.object(_cw, "build_stage10_en_control", _s10_spy), patch.object(eng, "_render_larynx_v2", _render_spy):
            clip = eng.synthesize_segment(
                text,
                {
                    "engine_mode": "studio",
                    "clone_profile_id": "en_nat_step1b_bdl",
                    "clone_f0": True,
                    "clone_rate": False,
                    "seed": STUDIO_SEED,
                },
                english_phone_transform=_wrapped,
            )
        if not (s10_hits == 1 and len(spans_out) > 0):
            raise RuntimeError(f"Expected Stage 10 EN path (hits={s10_hits}, spans={len(spans_out)})")
        if not (len(captured_voc) == 1 and len(captured_in) == 1 and _controls_match(captured_voc[0], captured_in[0])):
            raise RuntimeError("Vocoder input did not match returned LarynxControl")
        return clip, spans_out, True, True

    rows: list[dict[str, Any]] = []
    diag_items: list[dict[str, Any]] = []
    blind_key: dict[str, Any] = {}

    for d_idx, key in enumerate(DIAG_KEYS, start=1):
        trial = by_key[key]
        text = str(trial["text"])
        uid = str(trial["uid"])
        f5_case = Case("en", "bdl", uid, text, RULER_AUDIO / key / "f5.flac", "GMM")

        # 1. G0_base
        clip_g0, studio_spans, s10_0, voc_0 = _synth(text, lambda c, sp: c.copy())
        base_spans_arr = np.asarray([(int(s.start), int(s.end)) for s in studio_spans], dtype=int)
        events, _ = build_phone_events_for_spans(text, studio_spans)

        # 2. F5 analyze & GMM align
        f5_wave, f5_ctrl = analyze(f5_case)
        f5_spans_arr = reference_spans(f5_case, data, aligner, f5_wave, f5_ctrl, events, force_align=True)
        ref_mel = mel_frames(visible_wave(f5_wave), SR)

        # 3. G3_both (delivery + stop->vowel transition on f5_spans)
        g3_meta: dict[str, Any] = {}

        def _g3_fn(c_in, spans):
            sp_arr = np.asarray([(s.start, s.end) for s in spans], dtype=int)
            c1, d1 = apply_delivery_controls(c_in, sp_arr, f5_ctrl, f5_spans_arr)
            c3, d3 = apply_stop_vowel_transitions(c1, events, f5_spans_arr, f5_ctrl, f5_spans_arr)
            g3_meta["delivery"] = d1
            g3_meta["tx"] = d3
            return c3

        clip_g3, _, s10_3, voc_3 = _synth(text, _g3_fn)

        # 4. D_motion (delivery + full-phone within-phone spectral motion)
        dm_meta: dict[str, Any] = {}

        def _dm_fn(c_in, spans):
            sp_arr = np.asarray([(s.start, s.end) for s in spans], dtype=int)
            cm, dm = apply_delivery_plus_phone_motion(c_in, sp_arr, f5_ctrl, f5_spans_arr)
            dm_meta.update(dm)
            return cm

        clip_dm, _, s10_dm, voc_dm = _synth(text, _dm_fn)

        # 5. C0_F5 (full analyzed F5 controls entered directly into Studio `_render_larynx_v2`)
        clip_c0, _, s10_c0, voc_c0 = _synth(text, lambda c_in, spans: build_c0_f5_control(c_in, f5_ctrl))

        # Loudness-equalize all 5 tracks per sentence at -20.0 dBFS on active speech span
        sounds = {
            "G0_base": clip_g0.samples,
            "G3_both": clip_g3.samples,
            "D_motion": clip_dm.samples,
            "C0_F5": clip_c0.samples,
            "F5_raw": f5_wave,
        }
        g0_span = (int(base_spans_arr[0, 0] * HOP), min(len(clip_g0.samples), int(base_spans_arr[-1, 1] * HOP)))
        f5_span = (int(f5_spans_arr[0, 0] * HOP), min(len(f5_wave), int(f5_spans_arr[-1, 1] * HOP)))
        active_map = {
            "G0_base": g0_span,
            "G3_both": f5_span,
            "D_motion": f5_span,
            "C0_F5": f5_span,
            "F5_raw": f5_span,
        }
        tmp_eq = out_dir / "_tmp_eq" / key
        eq_db = equalized_wavs(tmp_eq, sounds, active_map, target_db=-20.0)

        diag_id = f"d{d_idx:02d}"
        perm = [BLIND_GROUPS[i] for i in rng.permutation(len(BLIND_GROUPS))]
        blind_wavs: dict[str, str] = {}
        opt_to_group: dict[str, str] = {}
        for opt, grp in zip(OPTION_LETTERS, perm):
            src_w = tmp_eq / f"{grp}.wav"
            dst_w = audio_dir / f"{diag_id}_opt{opt}.wav"
            dst_w.write_bytes(src_w.read_bytes())
            src_w.unlink()
            blind_wavs[opt] = str(dst_w)
            opt_to_group[opt] = grp

        f5_ref_dst = audio_dir / f"{diag_id}_f5_ref.wav"
        f5_src = tmp_eq / "F5_raw.wav"
        f5_ref_dst.write_bytes(f5_src.read_bytes())
        f5_src.unlink()
        tmp_eq.rmdir()

        # Acoustic closeness metrics vs F5_raw
        mel_lsd_vs_f5: dict[str, float] = {}
        same_clock_lsd_vs_f5: dict[str, float] = {}
        sanity: dict[str, bool] = {}
        f5_eq, _ = sf.read(f5_ref_dst, dtype="float64")
        for grp in BLIND_GROUPS:
            wp = blind_wavs[OPTION_LETTERS[perm.index(grp)]]
            w_arr, _ = sf.read(wp, dtype="float64")
            sanity[grp] = bool(check_wav_sanity(w_arr, SR)["ok"])
            mel_lsd_vs_f5[grp] = round(float(wave_metrics(w_arr, ref_mel)["mel_lsd_db"]), 3)
            if grp != "G0_base":
                n_cmp = min(len(f5_eq), len(w_arr))
                same_clock_lsd_vs_f5[grp] = round(float(same_clock_error(f5_eq[:n_cmp], w_arr[:n_cmp])), 3)
        sanity["F5_raw"] = bool(check_wav_sanity(f5_eq, SR)["ok"])

        row = {
            "diag_id": diag_id,
            "key": key,
            "text": text,
            "stage10_verified_all": bool(s10_0 and s10_3 and s10_dm and s10_c0),
            "vocoder_entry_verified_all": bool(voc_0 and voc_3 and voc_dm and voc_c0),
            "motion_matched_frames": dm_meta["motion_matched_frames"],
            "motion_rms_db": dm_meta["motion_rms_db"],
            "phone_mean_residual_max_db": dm_meta["phone_mean_residual_max_db"],
            "mel_lsd_vs_f5_db": mel_lsd_vs_f5,
            "same_clock_lsd_vs_f5_db": same_clock_lsd_vs_f5,
            "equalized_level_dbfs": round(eq_db, 3),
            "wav_sanity_ok": sanity,
        }
        rows.append(row)
        diag_items.append({
            "diag_id": diag_id,
            "key": key,
            "text": text,
            "blind_wavs": blind_wavs,
            "f5_ref_wav": str(f5_ref_dst),
        })
        blind_key[diag_id] = {"key": key, "text": text, "mapping": opt_to_group}
        log(
            f"[Step1b] {diag_id} ({key}): motion_rms={dm_meta['motion_rms_db']:.2f}dB "
            f"mean_resid={dm_meta['phone_mean_residual_max_db']:.2e}dB "
            f"same_clk_lsd(G3/D_motion/C0_F5)="
            f"{same_clock_lsd_vs_f5['G3_both']:.2f}/{same_clock_lsd_vs_f5['D_motion']:.2f}/{same_clock_lsd_vs_f5['C0_F5']:.2f}dB",
            flush=True,
        )

    tmp_root = out_dir / "_tmp_eq"
    if tmp_root.is_dir():
        tmp_root.rmdir()

    out_html = out_dir / "listen_diag.html"
    build_diag_html(diag_items, out_html)

    mean_same_clock = {
        g: round(float(np.mean([r["same_clock_lsd_vs_f5_db"][g] for r in rows])), 3)
        for g in ("G3_both", "D_motion", "C0_F5")
    }
    mean_mel_lsd = {
        g: round(float(np.mean([r["mel_lsd_vs_f5_db"][g] for r in rows])), 3)
        for g in BLIND_GROUPS
    }
    results_out = {
        "schema": "en-nat-step1b-results-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "rerun_command": r"D:\Anaconda\python.exe -X utf8 -B -m tools.naturalness.en_nat_step1b_diag",
        "runtime_neural_weights_mb": 0.0,
        "n_sentences": len(rows),
        "all_stage10_verified": all(r["stage10_verified_all"] for r in rows),
        "all_vocoder_entry_verified": all(r["vocoder_entry_verified_all"] for r in rows),
        "mean_mel_lsd_vs_f5_db": mean_mel_lsd,
        "mean_same_clock_lsd_vs_f5_db": mean_same_clock,
        "rows": rows,
    }
    manifest_out = {
        "schema": "en-nat-step1b-manifest-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "rerun_command": r"D:\Anaconda\python.exe -X utf8 -B -m tools.naturalness.en_nat_step1b_diag",
        "dev_keys": list(DIAG_KEYS),
        "blind_groups": list(BLIND_GROUPS),
        "reference_upper_bound": "F5_raw",
        "listen_html": str(out_html),
        "items": diag_items,
    }
    write_json(out_dir / "manifest.json", manifest_out)
    write_json(out_dir / "results.json", results_out)
    write_json(out_dir / "blind_key.json", {"schema": "en-nat-step1b-blind-key-v1", "items": blind_key})
    return results_out


def main() -> None:
    ap = argparse.ArgumentParser(description="BDL 5-sentence Vocoder Expressivity & Full-Phone Motion diagnostic pack.")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    args = ap.parse_args()
    res = run_step1b(out_dir=args.out_dir)
    print(
        f"[Step1b-Done] n={res['n_sentences']} same_clk_mean={res['mean_same_clock_lsd_vs_f5_db']} "
        f"stage10_ok={res['all_stage10_verified']} vocoder_ok={res['all_vocoder_entry_verified']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
