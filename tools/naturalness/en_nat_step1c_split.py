"""Option A (Step 1c): BDL 5-Sentence `S_env_noglob` vs `S_env_bap` Decomposition.

Isolates whether the jump from `D_motion` to `C0_F5` comes primarily from:
  - `S_env_noglob`: F5 delivery + de-globalized full phone spectral shape
    (per-IPA + contextual mean + within-phone motion), keeping PyBot `bap`/`voiced`
    and preserving PyBot's global voiced/unvoiced LTAS.
  - `S_env_bap`: `S_env_noglob` PLUS F5 `voiced` boundary transitions and
    relative 6-band `bap` anchored to PyBot's voicing-class BAP medians.

Compared blindly against `G0_base` and `C0_F5`, with labeled `F5_raw` reference.

Run:
    D:\\Anaconda\\python.exe -X utf8 -B -m tools.naturalness.en_nat_step1c_split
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
    build_phone_events_for_spans,
    log_frame_level,
)
from .en_nat_step1b_diag import DIAG_KEYS, build_c0_f5_control
from .m14_data import Case, analyze, corpus, reference_spans
from .m14_f5_replay import same_clock_error
from .m14_probe import DB_PER_NEPER, equalized_wavs, load_aligner, wave_metrics
from .m15_lj_data import write_json

OUT = EXP_DIR / "samples" / "en_nat_step1c"
BLIND_GROUPS: tuple[str, ...] = ("G0_base", "S_env_noglob", "S_env_bap", "C0_F5")
BLIND_SEED = 20261208


def _speech_and_active_masks(f5_ctrl: LarynxControl, f5_spans_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n_fr = len(f5_ctrl.voiced)
    speech = np.zeros(n_fr, dtype=bool)
    for a, b in f5_spans_arr:
        aa = max(0, min(n_fr, int(a)))
        bb = max(aa, min(n_fr, int(b)))
        speech[aa:bb] = True
    f5_lvl = log_frame_level(f5_ctrl.log_env)
    thresh = np.percentile(f5_lvl[speech], 90) - 34.0 / DB_PER_NEPER if np.any(speech) else -16.0
    active = speech & (f5_ctrl.voiced | (f5_lvl > thresh))
    return speech, active


def _deglobalized_shape_delta(
    c1: LarynxControl,
    f5_ctrl: LarynxControl,
    target_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return de-globalized spectral shape delta over `target_mask` (per voicing class of F5)."""
    delta = np.asarray(f5_ctrl.log_env, dtype=np.float64) - np.asarray(c1.log_env, dtype=np.float64)
    delta_shape = delta - delta.mean(axis=1, keepdims=True)
    noglob = np.zeros_like(delta_shape)
    for v in (True, False):
        take = target_mask & (f5_ctrl.voiced == v)
        if np.any(take):
            glob = np.mean(delta_shape[take], axis=0)
            noglob[take] = delta_shape[take] - glob[None, :]
    return noglob, delta_shape


def apply_env_noglob(
    base_ctrl: LarynxControl,
    base_spans_arr: np.ndarray,
    f5_ctrl: LarynxControl,
    f5_spans_arr: np.ndarray,
) -> tuple[LarynxControl, dict[str, Any]]:
    """Apply G1 delivery + de-globalized full phone spectral shape (keeps PyBot bap & voiced)."""
    c1, d1 = apply_delivery_controls(base_ctrl, base_spans_arr, f5_ctrl, f5_spans_arr)
    _, active = _speech_and_active_masks(f5_ctrl, f5_spans_arr)
    matched = active & (c1.voiced == f5_ctrl.voiced)
    noglob, _ = _deglobalized_shape_delta(c1, f5_ctrl, matched)
    out = exchange_envelope(c1, np.clip(c1.log_env + noglob, -16.0, 5.0), matched)

    # Check global LTAS shift vs c1 over matched frames
    ltas_shifts_db: dict[str, float] = {}
    for v_lbl, v in (("voiced", True), ("unvoiced", False)):
        m = matched & (c1.voiced == v)
        if np.any(m):
            g_diff = np.mean(out.log_env[m] - c1.log_env[m], axis=0)
            g_shape = g_diff - g_diff.mean()
            ltas_shifts_db[v_lbl] = round(float(np.sqrt(np.mean(g_shape ** 2)) * DB_PER_NEPER), 4)
        else:
            ltas_shifts_db[v_lbl] = 0.0

    env_rms_db = (
        round(float(np.sqrt(np.mean(((out.log_env[matched] - c1.log_env[matched]) * DB_PER_NEPER) ** 2))), 3)
        if np.any(matched)
        else 0.0
    )
    return out, {
        **d1,
        "matched_frames": int(np.sum(matched)),
        "noglob_env_rms_db": env_rms_db,
        "global_ltas_shape_shift_db": ltas_shifts_db,
    }


def apply_env_plus_bap_voiced(
    base_ctrl: LarynxControl,
    base_spans_arr: np.ndarray,
    f5_ctrl: LarynxControl,
    f5_spans_arr: np.ndarray,
) -> tuple[LarynxControl, dict[str, Any]]:
    """Apply `S_env_noglob` + F5 voiced boundary transitions + relative 6-band BAP."""
    c1, d1 = apply_delivery_controls(base_ctrl, base_spans_arr, f5_ctrl, f5_spans_arr)
    speech, active = _speech_and_active_masks(f5_ctrl, f5_spans_arr)

    # Reference PyBot voicing-class BAP medians & F0 median BEFORE altering voiced flags
    py_bap_med: dict[bool, np.ndarray] = {}
    f5_bap_med: dict[bool, np.ndarray] = {}
    for v in (True, False):
        m_py = active & (c1.voiced == v)
        m_f5 = active & (f5_ctrl.voiced == v)
        py_bap_med[v] = np.median(c1.bap[m_py], axis=0) if np.any(m_py) else np.median(c1.bap, axis=0)
        f5_bap_med[v] = np.median(f5_ctrl.bap[m_f5], axis=0) if np.any(m_f5) else np.median(f5_ctrl.bap, axis=0)

    py_v_ref = active & c1.voiced & (c1.f0_hz > 40.0)
    f5_v_ref = speech & f5_ctrl.voiced & (f5_ctrl.f0_hz > 40.0)
    med_py = float(np.median(np.log2(c1.f0_hz[py_v_ref]))) if np.any(py_v_ref) else float(np.median(np.log2(f5_ctrl.f0_hz[f5_v_ref]))) if np.any(f5_v_ref) else np.log2(120.0)
    med_f5 = float(np.median(np.log2(f5_ctrl.f0_hz[f5_v_ref]))) if np.any(f5_v_ref) else med_py

    # De-globalized spectral shape over active frames
    matched_orig = active & (c1.voiced == f5_ctrl.voiced)
    # Use matched frames when possible; also de-globalize switched voicing frames consistently
    noglob, _ = _deglobalized_shape_delta(c1, f5_ctrl, active)
    out = exchange_envelope(c1, np.clip(c1.log_env + noglob, -16.0, 5.0), active)

    # Inject F5 voiced boundary transitions + anchored F0 on speech
    voiced_flips = int(np.sum(out.voiced[speech] != f5_ctrl.voiced[speech]))
    out.voiced[speech] = f5_ctrl.voiced[speech]
    out.f0_hz[speech] = 0.0
    if np.any(f5_v_ref):
        out.f0_hz[f5_v_ref] = np.clip(np.exp2(med_py + (np.log2(f5_ctrl.f0_hz[f5_v_ref]) - med_f5)), 55.0, 480.0)

    # Inject relative 6-band BAP anchored to PyBot's voicing-class BAP medians
    for v in (True, False):
        take = active & (out.voiced == v)
        if np.any(take):
            rel_bap = f5_ctrl.bap[take] - f5_bap_med[v][None, :]
            out.bap[take] = np.clip(py_bap_med[v][None, :] + rel_bap, 0.002, 0.995)

    bap_rms = round(float(np.sqrt(np.mean((out.bap[active] - c1.bap[active]) ** 2))), 4) if np.any(active) else 0.0
    return out, {
        **d1,
        "matched_orig_frames": int(np.sum(matched_orig)),
        "active_frames": int(np.sum(active)),
        "voiced_boundary_flips": voiced_flips,
        "bap_delta_rms": bap_rms,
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


def build_split_html(items: list[dict[str, Any]], out_html: Path) -> None:
    """Build standalone 5-sentence listening page (opaque A/B/C/D + labeled F5 upper bound)."""
    payload = {
        "schema": "en-nat-step1c-split-v1",
        "options": list(OPTION_LETTERS),
        "cases": [
            {
                "id": it["split_id"],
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
<title>PyBotTTS 纯英文自然度 1c：谱形 vs 气声清浊拆解（5 句）</title>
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
<h1>纯英文自然度 1c：谱形 vs `bap`/清浊边界 拆解盲听（5 句）</h1>
<p class="intro">每句包含 A / B / C / D 四个匿名合成版本 + 1 个已标明的「参考上限：F5 原声」（均已按活跃语音 -20 dBFS 对齐）。请判断哪版最接近自然真人，尤其是另外两个接近版本之间能否听出差异。</p>
<div class="toolbar">
  <button class="export" id="exportBtn" type="button">导出拆解试听 JSON</button>
  <span id="prog" class="intro"></span>
</div>
<div id="list"></div>
</main>
<script id="pack" type="application/json">__PACK__</script>
<script>
const pack = JSON.parse(document.querySelector('#pack').textContent);
const storeKey = 'PyBotTTS:en_nat_step1c:split_v1';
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
  const rec = saved[item.id] ??= { best: '', second: '', ranking: '', heard: [], notes: '' };
  const pMeta = document.createElement('p');
  pMeta.className = 'meta';
  pMeta.textContent = `拆解句 ${item.id}`;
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
  sel.add(new Option('第一名（最接近 F5）？', ''));
  for (const opt of pack.options) sel.add(new Option(`版本 ${opt}`, opt));
  sel.value = rec.best || '';
  sel.addEventListener('change', () => { rec.best = sel.value; persist(); });

  const sel2 = document.createElement('select');
  sel2.add(new Option('第二名（或最接近第一名）？', ''));
  for (const opt of pack.options) sel2.add(new Option(`版本 ${opt}`, opt));
  sel2.add(new Option('和第一名几乎没差别', 'same_as_best'));
  sel2.value = rec.second || '';
  sel2.addEventListener('change', () => { rec.second = sel2.value; persist(); });

  const rank = document.createElement('input');
  rank.placeholder = '完整排序如 D>B>C>A（推荐填）';
  rank.value = rec.ranking || '';
  rank.addEventListener('input', () => { rec.ranking = rank.value; persist(); });

  const note = document.createElement('input');
  note.placeholder = '备注：清浊过渡/气声感或音色保真度差异';
  note.value = rec.notes || '';
  note.addEventListener('input', () => { rec.notes = note.value; persist(); });

  evalRow.append(sel, sel2, rank, note);
  card.append(pMeta, h, btns, player, evalRow);
  listEl.append(card);
}
persist();

document.querySelector('#exportBtn').addEventListener('click', () => {
  const blob = new Blob([JSON.stringify({ schema: pack.schema, answers: saved }, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'en_nat_step1c_split_answers.json';
  a.click();
});
</script>
</body>
</html>
"""
    raw_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    out_html.write_text(html.replace("__PACK__", raw_json), encoding="utf-8")


def run_step1c(*, out_dir: Path = OUT, log=print) -> dict[str, Any]:
    if not is_stage10_en_ready():
        raise RuntimeError("Stage 10 English assets are required")

    mf = json.loads(RULER_MANIFEST.read_text(encoding="utf-8"))
    by_key = {str(t["key"]): t for t in mf["trials"]}
    bdl_enroll_paths = [REPO_ROOT / p for p in mf["enrollment"]["bdl"]]
    bdl_prof = extract_clone_profile_from_wavs(bdl_enroll_paths, name="bdl_dev", profile_id="en_nat_step1c_bdl")

    eng = LarynxStudioEngine()
    eng.ensure_ready()
    with eng._clone_lock:
        eng._clone_profiles["en_nat_step1c_bdl"] = bdl_prof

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
                    "clone_profile_id": "en_nat_step1c_bdl",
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
    split_items: list[dict[str, Any]] = []
    blind_key: dict[str, Any] = {}

    for c_idx, key in enumerate(DIAG_KEYS, start=1):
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

        # 3. S_env_noglob
        ng_meta: dict[str, Any] = {}

        def _ng_fn(c_in, spans):
            sp_arr = np.asarray([(s.start, s.end) for s in spans], dtype=int)
            co, dm = apply_env_noglob(c_in, sp_arr, f5_ctrl, f5_spans_arr)
            ng_meta.update(dm)
            return co

        clip_ng, _, s10_ng, voc_ng = _synth(text, _ng_fn)

        # 4. S_env_bap
        eb_meta: dict[str, Any] = {}

        def _eb_fn(c_in, spans):
            sp_arr = np.asarray([(s.start, s.end) for s in spans], dtype=int)
            co, dm = apply_env_plus_bap_voiced(c_in, sp_arr, f5_ctrl, f5_spans_arr)
            eb_meta.update(dm)
            return co

        clip_eb, _, s10_eb, voc_eb = _synth(text, _eb_fn)

        # 5. C0_F5
        clip_c0, _, s10_c0, voc_c0 = _synth(text, lambda c_in, spans: build_c0_f5_control(c_in, f5_ctrl))

        sounds = {
            "G0_base": clip_g0.samples,
            "S_env_noglob": clip_ng.samples,
            "S_env_bap": clip_eb.samples,
            "C0_F5": clip_c0.samples,
            "F5_raw": f5_wave,
        }
        g0_span = (int(base_spans_arr[0, 0] * HOP), min(len(clip_g0.samples), int(base_spans_arr[-1, 1] * HOP)))
        f5_span = (int(f5_spans_arr[0, 0] * HOP), min(len(f5_wave), int(f5_spans_arr[-1, 1] * HOP)))
        active_map = {
            "G0_base": g0_span,
            "S_env_noglob": f5_span,
            "S_env_bap": f5_span,
            "C0_F5": f5_span,
            "F5_raw": f5_span,
        }
        tmp_eq = out_dir / "_tmp_eq" / key
        eq_db = equalized_wavs(tmp_eq, sounds, active_map, target_db=-20.0)

        split_id = f"c{c_idx:02d}"
        perm = [BLIND_GROUPS[i] for i in rng.permutation(len(BLIND_GROUPS))]
        blind_wavs: dict[str, str] = {}
        opt_to_group: dict[str, str] = {}
        for opt, grp in zip(OPTION_LETTERS, perm):
            src_w = tmp_eq / f"{grp}.wav"
            dst_w = audio_dir / f"{split_id}_opt{opt}.wav"
            dst_w.write_bytes(src_w.read_bytes())
            src_w.unlink()
            blind_wavs[opt] = str(dst_w)
            opt_to_group[opt] = grp

        f5_ref_dst = audio_dir / f"{split_id}_f5_ref.wav"
        f5_src = tmp_eq / "F5_raw.wav"
        f5_ref_dst.write_bytes(f5_src.read_bytes())
        f5_src.unlink()
        tmp_eq.rmdir()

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
            "split_id": split_id,
            "key": key,
            "text": text,
            "stage10_verified_all": bool(s10_0 and s10_ng and s10_eb and s10_c0),
            "vocoder_entry_verified_all": bool(voc_0 and voc_ng and voc_eb and voc_c0),
            "noglob_env_rms_db": ng_meta["noglob_env_rms_db"],
            "global_ltas_shape_shift_db": ng_meta["global_ltas_shape_shift_db"],
            "voiced_boundary_flips": eb_meta["voiced_boundary_flips"],
            "bap_delta_rms": eb_meta["bap_delta_rms"],
            "mel_lsd_vs_f5_db": mel_lsd_vs_f5,
            "same_clock_lsd_vs_f5_db": same_clock_lsd_vs_f5,
            "equalized_level_dbfs": round(eq_db, 3),
            "wav_sanity_ok": sanity,
        }
        rows.append(row)
        split_items.append({
            "split_id": split_id,
            "key": key,
            "text": text,
            "blind_wavs": blind_wavs,
            "f5_ref_wav": str(f5_ref_dst),
        })
        blind_key[split_id] = {"key": key, "text": text, "mapping": opt_to_group}
        log(
            f"[Step1c] {split_id} ({key}): flips={eb_meta['voiced_boundary_flips']} bap_rms={eb_meta['bap_delta_rms']:.3f} "
            f"same_clk_lsd(noglob/bap/C0_F5)="
            f"{same_clock_lsd_vs_f5['S_env_noglob']:.2f}/{same_clock_lsd_vs_f5['S_env_bap']:.2f}/{same_clock_lsd_vs_f5['C0_F5']:.2f}dB",
            flush=True,
        )

    tmp_root = out_dir / "_tmp_eq"
    if tmp_root.is_dir():
        tmp_root.rmdir()

    out_html = out_dir / "listen_split.html"
    build_split_html(split_items, out_html)

    mean_same_clock = {
        g: round(float(np.mean([r["same_clock_lsd_vs_f5_db"][g] for r in rows])), 3)
        for g in ("S_env_noglob", "S_env_bap", "C0_F5")
    }
    mean_mel_lsd = {
        g: round(float(np.mean([r["mel_lsd_vs_f5_db"][g] for r in rows])), 3)
        for g in BLIND_GROUPS
    }
    results_out = {
        "schema": "en-nat-step1c-results-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "rerun_command": r"D:\Anaconda\python.exe -X utf8 -B -m tools.naturalness.en_nat_step1c_split",
        "runtime_neural_weights_mb": 0.0,
        "n_sentences": len(rows),
        "all_stage10_verified": all(r["stage10_verified_all"] for r in rows),
        "all_vocoder_entry_verified": all(r["vocoder_entry_verified_all"] for r in rows),
        "mean_mel_lsd_vs_f5_db": mean_mel_lsd,
        "mean_same_clock_lsd_vs_f5_db": mean_same_clock,
        "rows": rows,
    }
    manifest_out = {
        "schema": "en-nat-step1c-manifest-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "rerun_command": r"D:\Anaconda\python.exe -X utf8 -B -m tools.naturalness.en_nat_step1c_split",
        "dev_keys": list(DIAG_KEYS),
        "blind_groups": list(BLIND_GROUPS),
        "reference_upper_bound": "F5_raw",
        "listen_html": str(out_html),
        "items": split_items,
    }
    write_json(out_dir / "manifest.json", manifest_out)
    write_json(out_dir / "results.json", results_out)
    write_json(out_dir / "blind_key.json", {"schema": "en-nat-step1c-blind-key-v1", "items": blind_key})
    return results_out


def main() -> None:
    ap = argparse.ArgumentParser(description="Option A: BDL 5-sentence S_env_noglob vs S_env_bap split.")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    args = ap.parse_args()
    res = run_step1c(out_dir=args.out_dir)
    print(
        f"[Step1c-Done] n={res['n_sentences']} same_clk_mean={res['mean_same_clock_lsd_vs_f5_db']} "
        f"stage10_ok={res['all_stage10_verified']} vocoder_ok={res['all_vocoder_entry_verified']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
