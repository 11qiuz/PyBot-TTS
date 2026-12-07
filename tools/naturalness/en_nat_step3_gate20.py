"""Formal Step 3 RULER-R1 20-Sentence Blind Gate: Fixed_Male_HQ vs Old_PyBot_Studio.

Evaluates the locked 0.0 MB runtime neural-weight candidate (`Fixed_Male_HQ`:
`multilingual_s13`, `quality_tier="hq"`, `base_voice_policy="male_s16"`,
`deep_habit=False`, default `habit_imitation_strength=0.35`, `clone_f0=True`,
`clone_rate=False`) against `Old_PyBot_Studio` (`engine_mode="studio"`) on the 20
frozen unseen non-ARCTIC RULER-R1 LJSpeech sentences (10 short + 10 long), with
level-matched `-20 dBFS` A/B pairs and 4 left/right-swapped consistency repeats.

Formal gate criteria:
    - `wins >= 15 / 20` outright forced A/B wins over `Old_PyBot_Studio`
    - `consistent_repeats >= 3 / 4`

Commands:
    run     [--speaker bdl|rms] [--out PATH] [--skip-judge]
    listen  [--speaker bdl|rms] [--out PATH] [--html PATH]
    import  ANSWERS.json [--speaker bdl|rms] [--out PATH]
    report  [--speaker bdl|rms] [--out PATH]
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from exp_20_pybot_larynx import EXP_DIR, REPO_ROOT, SR
from exp_20_pybot_larynx.clone.profile import extract_clone_profile_from_wavs
from exp_v5_eval.metrics import check_wav_sanity
from pybot_webui.engine import LarynxStudioEngine

from . import v1_vocoder_audit as v1
from .en_nat_step1 import RULER_MANIFEST, STUDIO_SEED
from .en_nat_step2_clone_ab import _band_stats_wav, _l2_norm, _to_16k
from .m14_data import normalized
from .m14_probe import equalized_wavs
from .m15_lj_data import read_json, write_json
from .ruler_r1_data import file_sha
from .ruler_r1_stats import wilson
from .ruler_r2_diag import one_sided_binomial_p

OUT_ROOT = EXP_DIR / "samples" / "en_nat_step3_gate20"
RULER_R1_STIMULI = EXP_DIR / "samples" / "ruler_r1" / "stimuli.json"
GATE_SEED = 20261212
GATE_THRESHOLD = 15
MIN_CONSISTENT_REPEATS = 3
TARGET_MODE = "Fixed_Male_HQ"
BASE_MODE = "Old_PyBot_Studio"
SPEAKER_OFFSETS = {"bdl": 0, "rms": 100}


def default_out_dir(speaker: str) -> Path:
    return OUT_ROOT / speaker.lower()


def default_html_path(speaker: str) -> Path:
    return OUT_ROOT / f"listen_blind_{speaker.lower()}.html"


def _page_template(speaker: str) -> str:
    sp = speaker.lower()
    sp_u = sp.upper()
    return (
        v1.PAGE.replace("PyBotTTS V1 声码器与 C0 上限盲听", f"PyBotTTS 纯英文自然度 20 句正式盲听门禁（{sp_u}）")
        .replace('"v1-vocoder-"', f'"en-nat-step3-gate20-{sp}-"')
        .replace('"v1-vocoder-answers-v1"', f'"en-nat-step3-gate20-{sp}-answers-v1"')
        .replace('"v1_vocoder_answers.json"', f'"en_nat_step3_gate20_{sp}_answers.json"')
    )


def load_ruler_r1_cases(
    *,
    speaker: str = "bdl",
    stimuli_path: Path = RULER_R1_STIMULI,
    manifest_path: Path = RULER_MANIFEST,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Load frozen 10 short + 10 long RULER-R1 sentences and verify zero overlap with dev/enroll."""
    stim = read_json(stimuli_path)
    chosen = [dict(c) for c in stim["chosen"]]
    short_cases = [c for c in chosen if c.get("stratum") == "short"]
    long_cases = [c for c in chosen if c.get("stratum") == "long"]
    if len(short_cases) != 10 or len(long_cases) != 10:
        raise ValueError(f"Expected 10 short + 10 long cases in {stimuli_path}, got {len(short_cases)}+{len(long_cases)}")

    mf = read_json(manifest_path)
    trial_norm = {normalized(t["text"]) for t in mf["trials"]}
    enroll_norm = {normalized(Path(p).stem) for p in mf["enrollment"][speaker]}
    chosen_norm = {normalized(c["text"]) for c in chosen}
    overlap = chosen_norm & trial_norm
    if overlap:
        raise AssertionError(f"Overlap between RULER-R1 chosen texts and pilot/dev trials: {sorted(overlap)}")
    if len(chosen_norm) != 20:
        raise AssertionError("Duplicate normalized texts in RULER-R1 chosen sentences")
    _ = enroll_norm
    return short_cases, long_cases


def _wav_path(out_dir: Path, uid: str, mode: str) -> Path:
    return out_dir / "wavs" / uid / f"{mode}.wav"


def run_gate20(
    *,
    speaker: str = "bdl",
    out_dir: Path | None = None,
    skip_judge: bool = False,
    log=print,
) -> dict[str, Any]:
    """Synthesize all 40 WAVs (20 RULER-R1 sentences x 2 arms) with 0.0 MB runtime weights, then score."""
    sp = speaker.lower()
    if sp not in SPEAKER_OFFSETS:
        raise ValueError(f"Unsupported speaker={speaker!r}; expected one of {tuple(SPEAKER_OFFSETS)}")
    out = out_dir or default_out_dir(sp)

    short_cases, long_cases = load_ruler_r1_cases(speaker=sp)
    all_cases = short_cases + long_cases
    mf = read_json(RULER_MANIFEST)
    enroll_paths = [REPO_ROOT / p for p in mf["enrollment"][sp]]
    bdl_paths = [REPO_ROOT / p for p in mf["enrollment"]["bdl"]]
    rms_paths = [REPO_ROOT / p for p in mf["enrollment"]["rms"]]

    prof_id = f"en_nat_gate20_{sp}"
    tgt_prof = extract_clone_profile_from_wavs(enroll_paths, name=prof_id, profile_id=prof_id)

    eng = LarynxStudioEngine()
    eng.ensure_ready()
    with eng._clone_lock:
        eng._clone_profiles[prof_id] = tgt_prof

    rows: list[dict[str, Any]] = []
    agg_dyn: dict[str, list[dict[str, Any]]] = {BASE_MODE: [], TARGET_MODE: []}
    judge_jobs: list[tuple[str, str, str, np.ndarray]] = []
    s13_bases: set[str] = set()

    for idx, case in enumerate(all_cases, start=1):
        uid = str(case["id"])
        text = str(case["text"])
        stratum = str(case["stratum"])

        rec_old = eng.synthesize_segment(
            text,
            {
                "engine_mode": "studio",
                "clone_profile_id": prof_id,
                "clone_f0": True,
                "clone_rate": False,
                "seed": STUDIO_SEED,
            },
        )
        rec_new = eng.synthesize_segment(
            text,
            {
                "engine_mode": "multilingual_s13",
                "quality_tier": "hq",
                "base_voice_policy": "male_s16",
                "deep_habit": False,
                "clone_profile_id": prof_id,
                "clone_f0": True,
                "clone_rate": False,
                "seed": STUDIO_SEED,
            },
        )
        if "male" not in str(rec_new.base_id).lower():
            raise RuntimeError(f"Expected male base for {sp} Fixed_Male_HQ, got {rec_new.base_id!r}")
        s13_bases.add(str(rec_new.base_id))

        pair_dir = out / "wavs" / uid
        eq_db = equalized_wavs(pair_dir, {BASE_MODE: rec_old.samples, TARGET_MODE: rec_new.samples}, target_db=-20.0)

        dyn_row: dict[str, dict[str, Any]] = {}
        sanity_row: dict[str, bool] = {}
        for mode in (BASE_MODE, TARGET_MODE):
            w_eq, _ = sf.read(_wav_path(out, uid, mode), dtype="float64")
            ok = bool(check_wav_sanity(w_eq, SR)["ok"])
            if not ok:
                raise RuntimeError(f"WAV sanity check failed for {uid}/{mode}")
            sanity_row[mode] = ok
            st = _band_stats_wav(w_eq)
            dyn_row[mode] = st
            agg_dyn[mode].append(st)
            judge_jobs.append((mode, uid, text, _to_16k(w_eq)))

        rows.append(
            {
                "idx": idx,
                "id": uid,
                "stratum": stratum,
                "text": text,
                "durations_s": {
                    BASE_MODE: round(float(rec_old.duration_s), 4),
                    TARGET_MODE: round(float(rec_new.duration_s), 4),
                },
                "equalized_level_dbfs": round(float(eq_db), 3),
                "wav_sanity_ok": sanity_row,
                "s13_base_id": str(rec_new.base_id),
                "cepstral_dynamics": dyn_row,
            }
        )
        log(f"[Gate20-{sp.upper()}] {idx:02d}/20 {uid} ({stratum}) eq={eq_db:.2f}dBFS dur={rec_old.duration_s:.2f}/{rec_new.duration_s:.2f}s", flush=True)

    dyn_mean = {
        mode: {
            "q8_24": round(float(np.mean([r["q8_24"] for r in agg_dyn[mode]])), 3),
            "c1_7": {
                k: round(float(np.mean([r["c1_7"][k] for r in agg_dyn[mode]])), 3)
                for k in ("temporal_std_db", "frame_flux_db")
            },
            "c8_23": {
                k: round(float(np.mean([r["c8_23"][k] for r in agg_dyn[mode]])), 3)
                for k in ("temporal_std_db", "frame_flux_db")
            },
        }
        for mode in (BASE_MODE, TARGET_MODE)
    }

    asr_summary: dict[str, Any] = {}
    ecapa_summary: dict[str, Any] = {}
    if not skip_judge:
        from tools.judge.judge_cli import (
            JudgeModels,
            _edit_distance,
            load_audio_16k_mono,
            normalize_for_wer,
        )

        log(f"[Judge] Loading Whisper + ECAPA to score {len(judge_jobs)} WAVs...", flush=True)
        jm = JudgeModels(load_asr=True)
        bdl_cent = _l2_norm(np.mean(np.stack([jm.embed(load_audio_16k_mono(p)) for p in bdl_paths], axis=0), axis=0))
        rms_cent = _l2_norm(np.mean(np.stack([jm.embed(load_audio_16k_mono(p)) for p in rms_paths], axis=0), axis=0))

        embs = {(mode, uid): jm.embed(w16) for mode, uid, _, w16 in judge_jobs}
        with ThreadPoolExecutor(max_workers=6) as pool:
            asrs = dict(pool.map(lambda j: ((j[0], j[1]), jm.transcribe(j[3], "en")), judge_jobs))

        for mode in (BASE_MODE, TARGET_MODE):
            tot_ed, tot_ref = 0, 0
            s_bdl, s_rms = [], []
            per_sent = []
            for m, uid, ref_txt, _ in judge_jobs:
                if m != mode:
                    continue
                rw = normalize_for_wer(ref_txt)
                hyp = asrs[(mode, uid)]
                hw = normalize_for_wer(hyp)
                ed = _edit_distance(rw, hw)
                tot_ed += ed
                tot_ref += len(rw)
                sb = float(np.dot(embs[(mode, uid)], bdl_cent))
                sr_v = float(np.dot(embs[(mode, uid)], rms_cent))
                s_bdl.append(sb)
                s_rms.append(sr_v)
                per_sent.append({"id": uid, "edits": int(ed), "ref_words": int(len(rw)), "asr": hyp, "sim_bdl": round(sb, 4), "sim_rms": round(sr_v, 4)})
            mb, mr = float(np.mean(s_bdl)), float(np.mean(s_rms))
            margin = (mb - mr) if sp == "bdl" else (mr - mb)
            asr_summary[mode] = {
                "corpus_wer": round(float(tot_ed / max(1, tot_ref)), 4),
                "total_edits": int(tot_ed),
                "total_ref_words": int(tot_ref),
                "per_sentence": per_sent,
            }
            ecapa_summary[mode] = {
                "sim_bdl": round(mb, 4),
                "sim_rms": round(mr, 4),
                "target_vs_foil_margin": round(margin, 4),
            }

    payload = {
        "schema": "en-nat-step3-gate20-objective-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "speaker": sp,
        "runtime_neural_weights_mb": 0.0,
        "n_sentences": len(rows),
        "all_wav_sanity_ok": all(all(r["wav_sanity_ok"].values()) for r in rows),
        "s13_bases_used": sorted(s13_bases),
        "cepstral_dynamics_mean": dyn_mean,
        "whisper_intelligibility": asr_summary,
        "ecapa_speaker": ecapa_summary,
        "rows": rows,
    }
    write_json(out / "objective_report.json", payload)

    md_lines = [
        f"# Step 3 20-Sentence RULER-R1 Pre-Flight ({sp.upper()})",
        "",
        f"- Runtime ML weights: `0.0 MB` | WAV sanity: `{payload['all_wav_sanity_ok']}` | s13 bases: `{payload['s13_bases_used']}`",
        "",
        "| Arm | q8 | c1..7 std/flux | c8..23 std/flux | WER (ed/words) | sim_bdl | sim_rms | margin |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mode in (BASE_MODE, TARGET_MODE):
        dm = dyn_mean[mode]
        w_str = (
            f"{asr_summary[mode]['corpus_wer']} ({asr_summary[mode]['total_edits']}/{asr_summary[mode]['total_ref_words']})"
            if asr_summary
            else "-"
        )
        sb = ecapa_summary[mode]["sim_bdl"] if ecapa_summary else "-"
        sr_v = ecapa_summary[mode]["sim_rms"] if ecapa_summary else "-"
        mg = ecapa_summary[mode]["target_vs_foil_margin"] if ecapa_summary else "-"
        md_lines.append(
            f"| `{mode}` | {dm['q8_24']} | {dm['c1_7']['temporal_std_db']} / {dm['c1_7']['frame_flux_db']} | "
            f"{dm['c8_23']['temporal_std_db']} / {dm['c8_23']['frame_flux_db']} | {w_str} | {sb} | {sr_v} | {mg} |"
        )
    (out / "summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return payload


def build_gate20_pairs(
    short_ids: list[str],
    long_ids: list[str],
    *,
    target_mode: str = TARGET_MODE,
    base_mode: str = BASE_MODE,
    seed: int = GATE_SEED,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build 20 balanced main pairs (10 short + 10 long) + 4 swapped repeats strictly >= 5 later."""
    if len(short_ids) != 10 or len(long_ids) != 10:
        raise ValueError("Formal gate expects 10 short and 10 long IDs")
    rng = np.random.default_rng(seed)

    pairs: list[dict[str, Any]] = []
    for stratum, uids in (("short", short_ids), ("long", long_ids)):
        sides = np.array([True] * 5 + [False] * 5, dtype=bool)
        rng.shuffle(sides)
        for uid, left_is_a in zip(uids, sides):
            t_key, b_key = f"{uid}/{target_mode}", f"{uid}/{base_mode}"
            pairs.append(
                {
                    "group": "gate20_en_nat_step3",
                    "case": uid,
                    "a": t_key,
                    "b": b_key,
                    "target": t_key,
                    "target_mode": target_mode,
                    "base_mode": base_mode,
                    "stratum": stratum,
                    "left_is_a": bool(left_is_a),
                }
            )

    for i, p in enumerate(pairs):
        p["id"] = f"p{i:02d}"

    main = [pairs[i] for i in rng.permutation(len(pairs))]

    chosen_ids: set[str] = set()
    repeats: list[dict[str, Any]] = []
    for r_idx, stratum in enumerate(("short", "short", "long", "long")):
        front_pool = [p for p in main[:10] if p["stratum"] == stratum and p["id"] not in chosen_ids]
        if front_pool:
            src = front_pool[int(rng.integers(len(front_pool)))]
        else:
            src = [p for p in main if p["stratum"] == stratum and p["id"] not in chosen_ids][0]
        chosen_ids.add(src["id"])
        r = dict(src)
        r["id"] = f"r{r_idx}"
        r["repeat_of"] = src["id"]
        r["left_is_a"] = not src["left_is_a"]
        repeats.append(r)

    combined = list(main)
    pos_by_id = {p["id"]: idx for idx, p in enumerate(combined)}
    for r in repeats:
        orig_idx = pos_by_id[r["repeat_of"]]
        min_ins = min(len(combined), max(14, orig_idx + 5))
        ins_idx = int(rng.integers(min_ins, len(combined) + 1))
        combined.insert(ins_idx, r)
        pos_by_id = {p["id"]: idx for idx, p in enumerate(combined)}

    for r in repeats:
        idx_r = pos_by_id[r["id"]]
        idx_orig = pos_by_id[r["repeat_of"]]
        assert idx_r >= idx_orig + 5, f"Repeat {r['id']} at {idx_r} must follow {r['repeat_of']} at {idx_orig} by >= 5"

    return combined, {"short": list(short_ids), "long": list(long_ids)}


def build_listen_spec(
    out_dir: Path,
    *,
    speaker: str = "bdl",
    stimuli_path: Path = RULER_R1_STIMULI,
    manifest_path: Path = RULER_MANIFEST,
) -> dict[str, Any]:
    sp = speaker.lower()
    seed = GATE_SEED + SPEAKER_OFFSETS[sp]
    short_cases, long_cases = load_ruler_r1_cases(speaker=sp, stimuli_path=stimuli_path, manifest_path=manifest_path)
    short_ids = [c["id"] for c in short_cases]
    long_ids = [c["id"] for c in long_cases]
    pairs, meta = build_gate20_pairs(short_ids, long_ids, seed=seed)
    meta["speaker"] = sp

    audio_paths: dict[str, Path] = {}
    for p in pairs:
        for key in (p["a"], p["b"]):
            if key in audio_paths:
                continue
            uid, mode = key.split("/", 1)
            wav = _wav_path(out_dir, uid, mode)
            if not wav.is_file():
                raise FileNotFoundError(f"Missing audio for {key}: {wav}")
            audio_paths[key] = wav

    keys = sorted(audio_paths)
    rng = np.random.default_rng(seed + 1)
    audio_ids = {k: f"a{i:03d}" for i, k in zip(rng.permutation(len(keys)), keys)}

    presented = []
    for p in pairs:
        left, right = (p["a"], p["b"]) if p["left_is_a"] else (p["b"], p["a"])
        presented.append(
            {
                **p,
                "left": left,
                "right": right,
                "left_audio": audio_ids[left],
                "right_audio": audio_ids[right],
            }
        )

    audio_map = {
        aid: (
            audio_paths[k].relative_to(EXP_DIR).as_posix()
            if audio_paths[k].is_relative_to(EXP_DIR)
            else audio_paths[k].as_posix()
        )
        for k, aid in audio_ids.items()
    }
    payload: dict[str, Any] = {
        "schema": f"en-nat-step3-gate20-{sp}-listen-v1",
        "seed": seed,
        "meta": meta,
        "pairs": presented,
        "audio": audio_map,
    }
    payload["fingerprint"] = v1.file_fingerprint(payload)
    return payload


def build_listen_page(
    *,
    speaker: str = "bdl",
    out_dir: Path | None = None,
    html_path: Path | None = None,
    stimuli_path: Path = RULER_R1_STIMULI,
    manifest_path: Path = RULER_MANIFEST,
    log=print,
) -> dict[str, Any]:
    sp = speaker.lower()
    out = out_dir or default_out_dir(sp)
    out_html = html_path or default_html_path(sp)
    payload = build_listen_spec(out, speaker=sp, stimuli_path=stimuli_path, manifest_path=manifest_path)
    write_json(out / "listen_spec.json", payload)

    audio: dict[str, str] = {}
    for aid, rel in payload["audio"].items():
        p = Path(rel)
        wav_path = p if p.is_absolute() else (EXP_DIR / p)
        audio[aid] = "data:audio/wav;base64," + base64.b64encode(wav_path.read_bytes()).decode("ascii")

    pairs = [[p["id"], p["left_audio"], p["right_audio"]] for p in payload["pairs"]]
    html = (
        _page_template(sp)
        .replace("__N__", str(len(pairs)))
        .replace("__FP__", payload["fingerprint"])
        .replace("__PAIRS__", json.dumps(pairs))
        .replace("__AUDIO__", json.dumps(audio))
    )
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html, encoding="utf-8")
    log(
        f"Wrote {out_html} ({out_html.stat().st_size / 1e6:.1f} MB, {len(pairs)} pairs, "
        f"{len(audio)} clips, fingerprint {payload['fingerprint']})",
        flush=True,
    )
    return payload


def import_answers(out_dir: Path, answers_path: Path, *, speaker: str = "bdl") -> dict[str, Any]:
    sp = speaker.lower()
    payload = read_json(out_dir / "listen_spec.json")
    if payload["fingerprint"] != v1.file_fingerprint(payload):
        raise ValueError("Listening spec fingerprint is invalid")
    answers = json.loads(Path(answers_path).read_text(encoding="utf-8"))
    exp_schema = f"en-nat-step3-gate20-{sp}-answers-v1"
    if answers.get("schema") != exp_schema or answers.get("fingerprint") != payload["fingerprint"]:
        raise ValueError(f"Answer file schema/fingerprint mismatch (expected {exp_schema} / {payload['fingerprint']})")

    rows = []
    for p in payload["pairs"]:
        a = answers["answers"].get(p["id"])
        if a is None:
            raise ValueError(f"Unanswered pair {p['id']}")
        preferred = p["left"] if a["choice"] == "left" else p["right"]
        rows.append(
            {
                "id": p["id"],
                "group": p["group"],
                "stratum": p["stratum"],
                "case": p["case"],
                "a": p["a"],
                "b": p["b"],
                "target": p["target"],
                "target_mode": p["target_mode"],
                "base_mode": p["base_mode"],
                "repeat_of": p.get("repeat_of"),
                "preferred": preferred,
                "plays": a["plays_left"] + a["plays_right"],
                "ms": a["ms"],
            }
        )
    result = {
        "schema": f"en-nat-step3-gate20-{sp}-human-v1",
        "fingerprint": payload["fingerprint"],
        "answers_sha256": file_sha(answers_path),
        "started": answers["started"],
        "finished": answers["finished"],
        "imported": datetime.now(timezone.utc).isoformat(),
        "rows": rows,
    }
    write_json(out_dir / "human.json", result)
    return result


def report_gate20(out_dir: Path, *, speaker: str = "bdl", log=print) -> dict[str, Any]:
    sp = speaker.lower()
    human = read_json(out_dir / "human.json")
    rows = human["rows"]
    originals = {r["id"]: r for r in rows if not r["repeat_of"]}
    repeats = [r for r in rows if r["repeat_of"]]
    inconsistent = [
        {"repeat_id": r["id"], "original_id": r["repeat_of"], "stratum": r["stratum"], "case": r["case"]}
        for r in repeats
        if originals[r["repeat_of"]]["preferred"] != r["preferred"]
    ]
    consistent_repeats = len(repeats) - len(inconsistent)

    orig_list = list(originals.values())
    n = len(orig_list)
    wins = sum(r["preferred"] == r["target"] for r in orig_list)
    lo, hi = wilson(wins, n)
    p_val = one_sided_binomial_p(wins, n)

    if wins >= GATE_THRESHOLD and consistent_repeats >= MIN_CONSISTENT_REPEATS:
        verdict = "PASS"
    elif wins >= GATE_THRESHOLD:
        verdict = "INCONCLUSIVE_LOW_CONSISTENCY"
    else:
        verdict = "FAIL"

    strata: dict[str, Any] = {}
    for st in ("short", "long"):
        st_rows = [r for r in orig_list if r["stratum"] == st]
        sw = sum(r["preferred"] == r["target"] for r in st_rows)
        strata[st] = {"wins": sw, "n": len(st_rows), "rate": sw / len(st_rows) if st_rows else None}

    payload = {
        "schema": f"en-nat-step3-gate20-{sp}-report-v1",
        "created": datetime.now(timezone.utc).isoformat(),
        "speaker": sp,
        "listener": {
            "pairs": n,
            "repeats": len(repeats),
            "consistent_repeats": consistent_repeats,
            "inconsistent": inconsistent,
            "median_ms": float(np.median([r["ms"] for r in rows])),
        },
        "gate": {
            "target_mode": TARGET_MODE,
            "base_mode": BASE_MODE,
            "wins": wins,
            "n": n,
            "rate": wins / n if n else None,
            "wilson95": [lo, hi],
            "p_one_sided": p_val,
            "threshold": GATE_THRESHOLD,
            "min_consistent_repeats": MIN_CONSISTENT_REPEATS,
            "verdict": verdict,
            "strata": strata,
        },
    }
    write_json(out_dir / "report.json", payload)
    lines = [
        f"Listener ({sp.upper()}): {consistent_repeats}/{len(repeats)} repeats consistent; median {payload['listener']['median_ms'] / 1000:.1f} s/pair.",
        f"Verdict: **{verdict}** (`{wins}/{n}` = {wins / n:.0%} [{lo:.0%}, {hi:.0%}], p = {p_val:.4f})",
        f"- Short: `{strata['short']['wins']}/{strata['short']['n']}`, Long: `{strata['long']['wins']}/{strata['long']['n']}`",
    ]
    text = "\n".join(lines)
    (out_dir / "report.md").write_text(text + "\n", encoding="utf-8")
    log(text, flush=True)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("run", "listen", "import", "report"))
    ap.add_argument("answers", nargs="?", type=Path)
    ap.add_argument("--speaker", choices=("bdl", "rms"), default="bdl")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--html", type=Path, default=None)
    ap.add_argument("--skip-judge", action="store_true")
    args = ap.parse_args()

    out_dir = args.out or default_out_dir(args.speaker)
    if args.action == "run":
        run_gate20(speaker=args.speaker, out_dir=out_dir, skip_judge=args.skip_judge)
    elif args.action == "listen":
        build_listen_page(speaker=args.speaker, out_dir=out_dir, html_path=args.html)
    elif args.action == "import":
        if args.answers is None:
            ap.error("import requires the exported answers path")
        import_answers(out_dir, args.answers, speaker=args.speaker)
    else:
        report_gate20(out_dir, speaker=args.speaker)


if __name__ == "__main__":
    main()
