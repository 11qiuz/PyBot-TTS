"""5-Sentence Anonymous A/B/C Comparison: Studio_release vs Studio_v8 vs MultiS13_male_hq.

Strictly 0.0 MB runtime neural network weights and pure unseen text + independent
12-clip BDL enrollment. Evaluates the 5 `DIAG_KEYS` (`bdl_a0051`, `bdl_a0223`,
`bdl_a0453`, `bdl_a0044`, `bdl_a0300`), equalized per sentence to `-20 dBFS`,
with zero arm/key leakage in `listen_blind.html`.

Run:
    PYTHONPATH = D:\\ZaWu\\PyBotTTS\\PyBot-TTS;D:\\ZaWu\\PyBotTTS\\.venvs\\pybot-eval-site;D:\\ZaWu\\PyBotTTS\\.venvs\\pybot-ruler-site
    D:\\Anaconda\\python.exe -X utf8 -B -m tools.naturalness.en_nat_step2_clone_ab
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from exp_20_pybot_larynx import EXP_DIR, HOP, N_FFT, REPO_ROOT, SR
from exp_20_pybot_larynx.clone import adapter as _ad
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames
from exp_20_pybot_larynx.clone.probe_paired_timbre import visible_wave
from exp_20_pybot_larynx.clone.profile import extract_clone_profile_from_wavs
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env, log_env_to_cep
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env
from exp_v5_eval.metrics import check_wav_sanity
from pybot_webui.engine import LarynxStudioEngine

from .en_nat_step1 import RULER_AUDIO, RULER_MANIFEST, STUDIO_SEED, log_frame_level
from .en_nat_step1b_diag import DIAG_KEYS
from .m14_probe import DB_PER_NEPER, equalized_wavs, wave_metrics
from .m15_lj_data import write_json

OUT = EXP_DIR / "samples" / "en_nat_step2_clone_ab"
ARMS: tuple[str, ...] = ("Studio_release", "Studio_v8", "MultiS13_male_hq")
LETTERS: tuple[str, ...] = ("A", "B", "C")
BLIND_SEED = 20261211


def _to_16k(w24: np.ndarray) -> np.ndarray:
    g = math.gcd(SR, 16000)
    return resample_poly(np.asarray(w24, dtype=np.float64), 16000 // g, SR // g).astype(np.float32)


def _l2_norm(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-12 else v


def _band_stats_wav(w: np.ndarray) -> dict[str, Any]:
    env, _, voiced, _ = analyze_true_harmonic_env(np.asarray(w, dtype=np.float64), sr=SR, hop=HOP, n_fft=N_FFT, bap_scale=0.50)
    lvl = log_frame_level(env)
    act = voiced | (lvl > np.percentile(lvl, 90) - 34.0 / DB_PER_NEPER)
    m2 = act[:-1] & act[1:]
    cep = log_env_to_cep(env, n_cep=64)
    q8 = float(np.median(np.linalg.norm(cep[voiced, 8:24], axis=1))) if np.any(voiced) else 0.0
    out: dict[str, Any] = {"q8_24": round(q8, 3)}
    for name, lo, hi in (("c1_7", 1, 8), ("c8_23", 8, 24)):
        c_sub = np.zeros_like(cep)
        c_sub[:, lo:hi] = cep[:, lo:hi]
        e_sub = cep_to_log_env(c_sub, n_bins=env.shape[1]) * DB_PER_NEPER
        ea = e_sub[act]
        out[name] = {
            "temporal_std_db": round(float(np.sqrt(np.mean((ea - ea.mean(axis=0, keepdims=True)) ** 2))), 3),
            "frame_flux_db": round(float(np.sqrt(np.mean(np.diff(e_sub, axis=0)[m2] ** 2))) if np.any(m2) else 0.0, 3),
        }
    return out


def _encode_wav_b64(wav_path: Path) -> str:
    return base64.b64encode(wav_path.read_bytes()).decode("ascii")


def build_clone_ab_html(blind_items: list[dict[str, Any]], out_html: Path) -> None:
    """Write standalone 5-sentence 3-way A/B/C blind listening page with zero leakage."""
    payload = {
        "schema": "en-nat-step2-clone-ab-v1",
        "options": list(LETTERS),
        "cases": [
            {
                "id": it["blind_id"],
                "text": it["text"],
                "audio": {opt: _encode_wav_b64(Path(it["wav_paths"][opt])) for opt in LETTERS},
            }
            for it in blind_items
        ],
    }
    html = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PyBotTTS 纯英文自然度 · 5 句简短匿名对比试听（A / B / C）</title>
<style>
:root{color-scheme:dark;--bg:#11171a;--card:#1a2428;--line:#32444a;--ink:#eef3f2;--muted:#a8bab8;--mint:#8de2c9}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 "Microsoft YaHei",system-ui,sans-serif}
main{max-width:960px;margin:auto;padding:28px 18px 60px}h1{margin:0 0 8px;font-size:23px}
.intro{color:var(--muted);margin:0 0 16px}
.toolbar{display:flex;gap:12px;align-items:center;margin-bottom:18px;flex-wrap:wrap}
button,select,input{color:var(--ink);background:var(--bg);border:1px solid var(--line);border-radius:7px;font:inherit;padding:6px 11px}
button{cursor:pointer}button:hover{border-color:var(--mint)}button[aria-pressed=true],.export{background:var(--mint);color:#122420;border-color:var(--mint);font-weight:600}
article{margin:16px 0;padding:18px;border:1px solid var(--line);border-radius:12px;background:var(--card)}
.meta{color:var(--muted);font-size:13px;margin:0 0 4px}h2{margin:0 0 12px;font-size:19px}
.btns{display:flex;gap:8px;flex-wrap:wrap;margin:8px 0}
audio{display:block;width:min(100%,540px);margin:10px 0}
.eval{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-top:8px}
.eval input{flex:1 1 220px}
</style>
</head>
<body>
<main>
<h1>纯英文 5 句简短匿名试听（A / B / C）</h1>
<p class="intro">每句仅含 A / B / C 三个纯文本 0.0 MB 运行时版本（均已按句对齐到 -20 dBFS）。请分别选择：哪版说话更自然流畅、哪版更像目标男声或音色更稳；听不出差异可直接选“分不出”。</p>
<div class="toolbar">
  <button class="export" id="exportBtn" type="button">导出试听 JSON</button>
  <span id="prog" class="intro"></span>
</div>
<div id="list"></div>
</main>
<script id="pack" type="application/json">__PACK__</script>
<script>
const pack = JSON.parse(document.querySelector('#pack').textContent);
const storeKey = 'PyBotTTS:en_nat_step2:clone_ab_v1';
let saved = {};
try { saved = JSON.parse(localStorage.getItem(storeKey) || '{}'); } catch {}
const listEl = document.querySelector('#list');
const progEl = document.querySelector('#prog');
let activeAudio = null;

function persist() {
  try { localStorage.setItem(storeKey, JSON.stringify(saved)); } catch {}
  const done = pack.cases.filter(c => (saved[c.id]?.best_natural || '') !== '').length;
  progEl.textContent = `已评价 ${done} / ${pack.cases.length} 句`;
}

for (const item of pack.cases) {
  const card = document.createElement('article');
  const rec = saved[item.id] ??= { best_natural: '', best_timbre: '', ranking: '', heard: [], notes: '' };
  const pMeta = document.createElement('p');
  pMeta.className = 'meta';
  pMeta.textContent = `对比句 ${item.id}`;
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
  const selNat = document.createElement('select');
  selNat.add(new Option('自然度：哪版最自然？', ''));
  for (const opt of pack.options) selNat.add(new Option(`版本 ${opt}`, opt));
  selNat.add(new Option('分不出自然度高低', 'tie'));
  selNat.value = rec.best_natural || '';
  selNat.addEventListener('change', () => { rec.best_natural = selNat.value; persist(); });

  const selTim = document.createElement('select');
  selTim.add(new Option('音色/相似度：哪版最稳？', ''));
  for (const opt of pack.options) selTim.add(new Option(`版本 ${opt}`, opt));
  selTim.add(new Option('音色差不多', 'tie'));
  selTim.value = rec.best_timbre || '';
  selTim.addEventListener('change', () => { rec.best_timbre = selTim.value; persist(); });

  const rank = document.createElement('input');
  rank.placeholder = '自然度排序如 B>C>A（选填）';
  rank.value = rec.ranking || '';
  rank.addEventListener('input', () => { rec.ranking = rank.value; persist(); });

  const note = document.createElement('input');
  note.placeholder = '备注：机械感/发音问题/音色变化（选填）';
  note.value = rec.notes || '';
  note.addEventListener('input', () => { rec.notes = note.value; persist(); });

  evalRow.append(selNat, selTim, rank, note);
  card.append(pMeta, h, btns, player, evalRow);
  listEl.append(card);
}
persist();

document.querySelector('#exportBtn').addEventListener('click', () => {
  const blob = new Blob([JSON.stringify({ schema: pack.schema, answers: saved }, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'en_nat_step2_clone_ab_answers.json';
  a.click();
});
</script>
</body>
</html>
"""
    raw_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html.replace("__PACK__", raw_json), encoding="utf-8")


def run_clone_ab(*, out_dir: Path = OUT, skip_judge: bool = False, log=print) -> dict[str, Any]:
    """Generate the 5-sentence 3-way BDL blind listening pack and objective diagnostics."""
    mf = json.loads(RULER_MANIFEST.read_text(encoding="utf-8"))
    by_key = {str(t["key"]): t for t in mf["trials"]}
    bdl_enroll = [REPO_ROOT / p for p in mf["enrollment"]["bdl"]]
    rms_enroll = [REPO_ROOT / p for p in mf["enrollment"]["rms"]]
    bdl_prof = extract_clone_profile_from_wavs(bdl_enroll, name="bdl_clone_ab", profile_id="en_nat_clone_ab_bdl")

    eng = LarynxStudioEngine()
    eng.ensure_ready()
    with eng._clone_lock:
        eng._clone_profiles["en_nat_clone_ab_bdl"] = bdl_prof

    real_clone = _ad.apply_clone_to_control
    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(BLIND_SEED)

    rows: list[dict[str, Any]] = []
    blind_items: list[dict[str, Any]] = []
    blind_key: dict[str, Any] = {}
    judge_jobs: list[tuple[str, str, str, np.ndarray]] = []
    agg_dyn: dict[str, list[dict[str, Any]]] = {a: [] for a in ARMS}
    s13_bases: list[str] = []

    for idx, key in enumerate(DIAG_KEYS, start=1):
        tr = by_key[key]
        text = str(tr["text"])
        human_mel = mel_frames(visible_wave(sf.read(REPO_ROOT / tr["human"], dtype="float64")[0]), SR)
        f5_mel = mel_frames(visible_wave(sf.read(RULER_AUDIO / key / "f5.flac", dtype="float64")[0]), SR)

        sounds: dict[str, np.ndarray] = {}
        durs: dict[str, float] = {}

        # 1. Studio_release
        c_rel = eng.synthesize_segment(text, {
            "engine_mode": "studio",
            "clone_profile_id": "en_nat_clone_ab_bdl",
            "clone_f0": True,
            "clone_rate": False,
            "seed": STUDIO_SEED,
        })
        sounds["Studio_release"] = c_rel.samples
        durs["Studio_release"] = round(float(c_rel.duration_s), 4)

        # 2. Studio_v8
        def _v8_clone(*a, **kw):
            return real_clone(*a, **{**kw, "ceiling": "v8"})

        with patch("pybot_webui.engine.apply_clone_to_control", _v8_clone):
            c_v8 = eng.synthesize_segment(text, {
                "engine_mode": "studio",
                "clone_profile_id": "en_nat_clone_ab_bdl",
                "clone_f0": True,
                "clone_rate": False,
                "seed": STUDIO_SEED,
            })
        sounds["Studio_v8"] = c_v8.samples
        durs["Studio_v8"] = round(float(c_v8.duration_s), 4)

        # 3. MultiS13_male_hq
        c_s13 = eng.synthesize_segment(text, {
            "engine_mode": "multilingual_s13",
            "quality_tier": "hq",
            "base_voice_policy": "auto",
            "clone_profile_id": "en_nat_clone_ab_bdl",
            "clone_f0": True,
            "clone_rate": False,
            "seed": STUDIO_SEED,
        })
        if "male" not in str(c_s13.base_id).lower():
            raise RuntimeError(f"Expected male base for BDL multilingual_s13, got {c_s13.base_id!r}")
        s13_bases.append(str(c_s13.base_id))
        sounds["MultiS13_male_hq"] = c_s13.samples
        durs["MultiS13_male_hq"] = round(float(c_s13.duration_s), 4)

        tmp_eq = out_dir / "_tmp_eq" / key
        eq_db = equalized_wavs(tmp_eq, sounds, target_db=-20.0)

        blind_id = f"k{idx:02d}"
        perm = [ARMS[i] for i in rng.permutation(len(ARMS))]
        wav_paths: dict[str, str] = {}
        opt_to_arm: dict[str, str] = {}
        sanity: dict[str, bool] = {}
        mel_h: dict[str, float] = {}
        mel_f5: dict[str, float] = {}
        dyn_row: dict[str, dict[str, Any]] = {}

        for opt, arm in zip(LETTERS, perm):
            src_w = tmp_eq / f"{arm}.wav"
            dst_w = audio_dir / f"{blind_id}_opt{opt}.wav"
            dst_w.write_bytes(src_w.read_bytes())
            src_w.unlink()
            wav_paths[opt] = str(dst_w)
            opt_to_arm[opt] = arm

            w_arr, _ = sf.read(dst_w, dtype="float64")
            ok = bool(check_wav_sanity(w_arr, SR)["ok"])
            if not ok:
                raise RuntimeError(f"WAV sanity check failed for {key}/{arm}")
            sanity[arm] = ok
            mel_h[arm] = round(float(wave_metrics(w_arr, human_mel)["mel_lsd_db"]), 3)
            mel_f5[arm] = round(float(wave_metrics(w_arr, f5_mel)["mel_lsd_db"]), 3)
            st = _band_stats_wav(w_arr)
            dyn_row[arm] = st
            agg_dyn[arm].append(st)
            judge_jobs.append((key, arm, text, _to_16k(w_arr)))
        tmp_eq.rmdir()

        rows.append({
            "blind_id": blind_id,
            "key": key,
            "text": text,
            "durations_s": durs,
            "s13_base_id": str(c_s13.base_id),
            "s13_quality_tier": str(c_s13.quality_tier),
            "equalized_level_dbfs": round(eq_db, 3),
            "wav_sanity_ok": sanity,
            "mel_lsd_vs_human_db": mel_h,
            "mel_lsd_vs_f5_db": mel_f5,
            "cepstral_dynamics": dyn_row,
        })
        blind_items.append({"blind_id": blind_id, "key": key, "text": text, "wav_paths": wav_paths})
        blind_key[blind_id] = {"key": key, "text": text, "mapping": opt_to_arm}
        log(f"[CloneAB] {blind_id} ({key}) s13_base={c_s13.base_id} tier={c_s13.quality_tier} eq={eq_db:.2f}dBFS", flush=True)

    if (out_dir / "_tmp_eq").is_dir():
        (out_dir / "_tmp_eq").rmdir()

    asr_summary: dict[str, Any] = {}
    ecapa_summary: dict[str, Any] = {}
    if not skip_judge:
        from tools.judge.judge_cli import (
            JudgeModels,
            _edit_distance,
            load_audio_16k_mono,
            normalize_for_wer,
        )

        jm = JudgeModels(load_asr=True)
        bdl_cent = _l2_norm(np.mean(np.stack([jm.embed(load_audio_16k_mono(p)) for p in bdl_enroll], axis=0), axis=0))
        rms_cent = _l2_norm(np.mean(np.stack([jm.embed(load_audio_16k_mono(p)) for p in rms_enroll], axis=0), axis=0))

        embs = {(k, a): jm.embed(w16) for k, a, _, w16 in judge_jobs}
        with ThreadPoolExecutor(max_workers=6) as pool:
            asrs = dict(pool.map(lambda j: ((j[0], j[1]), jm.transcribe(j[3], "en")), judge_jobs))

        for arm in ARMS:
            tot_ed, tot_ref = 0, 0
            s_bdl, s_rms = [], []
            per_sent = []
            for key, a, ref_txt, _ in judge_jobs:
                if a != arm:
                    continue
                rw = normalize_for_wer(ref_txt)
                hyp = asrs[(key, arm)]
                hw = normalize_for_wer(hyp)
                ed = _edit_distance(rw, hw)
                tot_ed += ed
                tot_ref += len(rw)
                emb = embs[(key, arm)]
                s_bdl.append(float(np.dot(emb, bdl_cent)))
                s_rms.append(float(np.dot(emb, rms_cent)))
                per_sent.append({"key": key, "edits": int(ed), "asr": hyp})
            asr_summary[arm] = {
                "corpus_wer": round(float(tot_ed / max(1, tot_ref)), 4),
                "total_edits": int(tot_ed),
                "total_ref_words": int(tot_ref),
                "per_sentence": per_sent,
            }
            mb, mr = float(np.mean(s_bdl)), float(np.mean(s_rms))
            ecapa_summary[arm] = {
                "sim_bdl": round(mb, 4),
                "sim_rms_foil": round(mr, 4),
                "bdl_vs_rms_margin": round(mb - mr, 4),
            }

    dyn_means = {
        arm: {
            "q8_24": round(float(np.mean([r["q8_24"] for r in agg_dyn[arm]])), 3),
            "c1_7": {
                m: round(float(np.mean([r["c1_7"][m] for r in agg_dyn[arm]])), 3)
                for m in ("temporal_std_db", "frame_flux_db")
            },
            "c8_23": {
                m: round(float(np.mean([r["c8_23"][m] for r in agg_dyn[arm]])), 3)
                for m in ("temporal_std_db", "frame_flux_db")
            },
        }
        for arm in ARMS
    }

    out_html = out_dir / "listen_blind.html"
    build_clone_ab_html(blind_items, out_html)

    results = {
        "schema": "en-nat-step2-clone-ab-results-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "rerun_command": r"D:\Anaconda\python.exe -X utf8 -B -m tools.naturalness.en_nat_step2_clone_ab",
        "runtime_neural_weights_mb": 0.0,
        "n_sentences": len(rows),
        "all_wav_sanity_ok": all(all(r["wav_sanity_ok"].values()) for r in rows),
        "s13_bases_used": sorted(set(s13_bases)),
        "cepstral_dynamics_mean": dyn_means,
        "mean_mel_lsd_vs_human_db": {
            a: round(float(np.mean([r["mel_lsd_vs_human_db"][a] for r in rows])), 3) for a in ARMS
        },
        "mean_mel_lsd_vs_f5_db": {
            a: round(float(np.mean([r["mel_lsd_vs_f5_db"][a] for r in rows])), 3) for a in ARMS
        },
        "whisper_intelligibility": asr_summary,
        "ecapa_speaker": ecapa_summary,
        "rows": rows,
    }
    manifest = {
        "schema": "en-nat-step2-clone-ab-manifest-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "arms": list(ARMS),
        "keys": list(DIAG_KEYS),
        "listen_html": str(out_html),
        "items": blind_items,
    }
    write_json(out_dir / "results.json", results)
    write_json(out_dir / "manifest.json", manifest)
    write_json(out_dir / "blind_key.json", {"schema": "en-nat-step2-clone-ab-blind-key-v1", "items": blind_key})

    md_lines = [
        "# 5-Sentence BDL Comparison: Studio_release vs Studio_v8 vs MultiS13_male_hq",
        "",
        f"- Runtime ML weights: `0.0 MB` | s13 base: `{results['s13_bases_used']}` | All WAV OK: `{results['all_wav_sanity_ok']}`",
        "",
        "| Arm | q8 | c1..7 std/flux | c8..23 std/flux | WER (ed) | sim_bdl | sim_rms | bdl-rms | LSD_H / LSD_F5 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        dm = dyn_means[arm]
        w_str = f"{asr_summary[arm]['corpus_wer']} ({asr_summary[arm]['total_edits']})" if asr_summary else "-"
        e_b = ecapa_summary[arm]["sim_bdl"] if ecapa_summary else "-"
        e_r = ecapa_summary[arm]["sim_rms_foil"] if ecapa_summary else "-"
        e_m = ecapa_summary[arm]["bdl_vs_rms_margin"] if ecapa_summary else "-"
        md_lines.append(
            f"| `{arm}` | {dm['q8_24']} | {dm['c1_7']['temporal_std_db']} / {dm['c1_7']['frame_flux_db']} | "
            f"{dm['c8_23']['temporal_std_db']} / {dm['c8_23']['frame_flux_db']} | {w_str} | "
            f"{e_b} | {e_r} | {e_m} | "
            f"{results['mean_mel_lsd_vs_human_db'][arm]} / {results['mean_mel_lsd_vs_f5_db'][arm]} |"
        )
    (out_dir / "summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="5-sentence 3-way BDL blind listening pack.")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--skip-judge", action="store_true")
    args = ap.parse_args()
    res = run_clone_ab(out_dir=args.out_dir, skip_judge=args.skip_judge)
    print(f"[CloneAB-Done] n={res['n_sentences']} dyn={res['cepstral_dynamics_mean']} ecapa={res['ecapa_speaker']}", flush=True)


if __name__ == "__main__":
    main()
