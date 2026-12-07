"""Stage P4 BDL RULER-R1 Blind Listening Package (36 A/B Pairs).

Evaluates two blinded head-to-head questions using 0.0 MB runtime neural weights:
  1. `f5_vs_studio` (20 sentences: 10 short + 10 long, +4 swapped repeats):
     Formal RULER-R1 gate comparing `P4_f5_aew_500` vs `Old_PyBot_Studio` (`wins >= 15/20`,
     `consistent_repeats >= 3/4`).
  2. `f5_vs_real` (10 stratified sentences: 5 short + 5 long, +2 swapped repeats):
     Direct naturalness/clarity comparison between `P4_f5_aew_500` and `P4_real_aew_500`.

Commands:
    run     [--out PATH] [--p4-root PATH]
    listen  [--out PATH] [--html PATH]
    import  ANSWERS.json [--out PATH]
    report  [--out PATH]
"""

from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import soundfile as sf

from exp_20_pybot_larynx import EXP_DIR, REPO_ROOT, SR
from exp_20_pybot_larynx.clone.profile import VoiceCloneProfile, extract_clone_profile_from_wavs, load_voiced_pool
from exp_20_pybot_larynx.multilingual.knowledge_ipa_native import MultilingualIPAKnowledge
from exp_v5_eval.metrics import check_wav_sanity
from pybot_webui.engine import LarynxStudioEngine

from . import v1_vocoder_audit as v1
from .en_nat_p4_bank import OUT_ROOT as P4_OUT_ROOT
from .en_nat_step1 import RULER_MANIFEST, STUDIO_SEED
from .en_nat_step2_clone_ab import _band_stats_wav, _l2_norm, _to_16k
from .en_nat_step3_diag import _synth_s13
from .en_nat_step3_gate20 import (
    GATE_THRESHOLD,
    MIN_CONSISTENT_REPEATS,
    RULER_R1_STIMULI,
    build_gate20_pairs,
    load_ruler_r1_cases,
)
from .m14_probe import equalized_wavs
from .m15_lj_data import read_json, write_json
from .ruler_r1_data import file_sha
from .ruler_r1_stats import wilson
from .ruler_r2_diag import one_sided_binomial_p

OUT_DIR = P4_OUT_ROOT / "blind_bdl"
DEFAULT_HTML = P4_OUT_ROOT / "listen_blind_p4_bdl.html"
RMS_OUT_DIR = P4_OUT_ROOT / "blind_rms"
RMS_HTML = P4_OUT_ROOT / "listen_blind_p4_rms.html"
BLIND_SEED = 20261218
STUDIO_ARM = "Old_PyBot_Studio"
REAL_ARM = "P4_real_aew_500"
F5_ARM = "P4_f5_aew_500"
ALL_ARMS: tuple[str, ...] = (STUDIO_ARM, REAL_ARM, F5_ARM)


def _page_template() -> str:
    return (
        v1.PAGE.replace("PyBotTTS V1 声码器与 C0 上限盲听", "PyBotTTS Stage P4 纯英盲听评测（BDL, 36 对）")
        .replace('"v1-vocoder-"', '"en-nat-p4-blind-bdl-"')
        .replace('"v1-vocoder-answers-v1"', '"en-nat-p4-blind-bdl-answers-v1"')
        .replace('"v1_vocoder_answers.json"', '"en_nat_p4_blind_bdl_answers.json"')
    )


def _wav_path(out_dir: Path, uid: str, arm: str) -> Path:
    return out_dir / "wavs" / uid / f"{arm}.wav"


def _load_p4_bank_bundle(p4_root: Path, bank_name: str) -> dict[str, Any]:
    bdir = p4_root / bank_name
    kb = MultilingualIPAKnowledge.load(bdir / f"knowledge_{bank_name}.npz")
    dry_prof = VoiceCloneProfile.from_json((bdir / f"{bank_name}_dry_profile.json").read_text(encoding="utf-8"))
    src_prof = VoiceCloneProfile.from_json((bdir / f"{bank_name}_en_profile.json").read_text(encoding="utf-8"))
    src_prof.voiced_pool = load_voiced_pool(bdir / f"{bank_name}_en_pool.npz")
    return {
        "bank_name": bank_name,
        "kb": kb,
        "coh": dry_prof.reconstruct_coherent_phasor(),
        "src_prof": src_prof,
    }


def run_p4_blind(
    *,
    out_dir: Path = OUT_DIR,
    p4_root: Path = P4_OUT_ROOT,
    log=print,
) -> dict[str, Any]:
    """Synthesize & equal-level normalize all 20 BDL RULER-R1 sentences across 3 arms (60 WAVs)."""
    short_c, long_c = load_ruler_r1_cases(speaker="bdl")
    all_cases = short_c + long_c

    mf = read_json(RULER_MANIFEST)
    enroll_paths = [REPO_ROOT / p for p in mf["enrollment"]["bdl"]]
    prof_id = "en_nat_p4_blind_bdl"
    tgt_prof = extract_clone_profile_from_wavs(enroll_paths, name=prof_id, profile_id=prof_id)

    bundles = {
        REAL_ARM: _load_p4_bank_bundle(p4_root, "real_aew_500"),
        F5_ARM: _load_p4_bank_bundle(p4_root, "f5_aew_500"),
    }

    eng = LarynxStudioEngine()
    eng.ensure_ready()
    with eng._clone_lock:
        eng._clone_profiles[prof_id] = tgt_prof

    rows: list[dict[str, Any]] = []
    for idx, case in enumerate(all_cases, start=1):
        uid = str(case["id"])
        text = str(case["text"])
        stratum = str(case["stratum"])

        rec_studio = eng.synthesize_segment(
            text,
            {
                "engine_mode": "studio",
                "clone_profile_id": prof_id,
                "clone_f0": True,
                "clone_rate": False,
                "seed": STUDIO_SEED,
            },
        )
        waves: dict[str, np.ndarray] = {STUDIO_ARM: rec_studio.samples}
        durations: dict[str, float] = {STUDIO_ARM: round(float(rec_studio.duration_s), 4)}

        for arm_name, bundle in bundles.items():
            with (
                patch(
                    "exp_20_pybot_larynx.multilingual.renderer._resolve_base_choice",
                    lambda *a, _b=bundle, **kw: ("male", _b["bank_name"], "p4_eval", {}, {}, _b["kb"]),
                ),
                patch(
                    "exp_20_pybot_larynx.multilingual.renderer.get_coherent_phasor_for_base",
                    lambda *a, _b=bundle, **kw: _b["coh"],
                ),
                patch(
                    "exp_20_pybot_larynx.clone.xling_profile.load_base_source_profile",
                    lambda *a, _b=bundle, **kw: _b["src_prof"],
                ),
            ):
                rec_p4 = _synth_s13(eng, text, profile_id=prof_id)
            waves[arm_name] = rec_p4.samples
            durations[arm_name] = round(float(rec_p4.duration_s), 4)

        pair_dir = out_dir / "wavs" / uid
        eq_db = equalized_wavs(pair_dir, waves, target_db=-20.0)

        sanity: dict[str, bool] = {}
        for arm in ALL_ARMS:
            w_eq, _ = sf.read(_wav_path(out_dir, uid, arm), dtype="float64")
            ok = bool(check_wav_sanity(w_eq, SR)["ok"])
            if not ok:
                raise RuntimeError(f"WAV sanity check failed for {uid}/{arm}")
            sanity[arm] = ok

        rows.append(
            {
                "idx": idx,
                "id": uid,
                "stratum": stratum,
                "text": text,
                "durations_s": durations,
                "equalized_level_dbfs": round(float(eq_db), 3),
                "wav_sanity_ok": sanity,
            }
        )
        log(
            f"[P4-Blind] {idx:02d}/20 {uid} ({stratum}) eq={eq_db:.2f}dBFS "
            f"dur={durations[STUDIO_ARM]:.2f}/{durations[REAL_ARM]:.2f}/{durations[F5_ARM]:.2f}s",
            flush=True,
        )

    manifest = {
        "schema": "en-nat-p4-blind-bdl-manifest-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "speaker": "bdl",
        "runtime_neural_weights_mb": 0.0,
        "arms": list(ALL_ARMS),
        "n_sentences": len(rows),
        "all_wav_sanity_ok": all(all(r["wav_sanity_ok"].values()) for r in rows),
        "rows": rows,
    }
    write_json(out_dir / "manifest.json", manifest)
    return manifest


def _two_sided_binomial_p(wins: int, n: int) -> float:
    if n <= 0:
        return 1.0
    if wins * 2 == n:
        return 1.0
    lo = min(wins, n - wins)
    total = sum(math.comb(n, k) for k in range(0, lo + 1)) * 2.0 / float(2**n)
    return min(1.0, total)


def build_p4_blind_pairs(
    short_ids: list[str],
    long_ids: list[str],
    *,
    seed: int = BLIND_SEED,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build 36 pairs: 20+4 `f5_vs_studio` and 10+2 `f5_vs_real` with swapped >=5-spaced repeats."""
    if len(short_ids) != 10 or len(long_ids) != 10:
        raise ValueError(f"Expected 10 short and 10 long IDs, got {len(short_ids)}+{len(long_ids)}")
    rng = np.random.default_rng(seed)

    main_pairs: list[dict[str, Any]] = []

    # Group 1: f5_vs_studio across all 20 sentences (left/right balanced 5/5 within short & long)
    for stratum, uids in (("short", short_ids), ("long", long_ids)):
        sides = np.array([True] * 5 + [False] * 5, dtype=bool)
        rng.shuffle(sides)
        for uid, left_is_a in zip(uids, sides):
            t_key, b_key = f"{uid}/{F5_ARM}", f"{uid}/{STUDIO_ARM}"
            main_pairs.append(
                {
                    "group": "f5_vs_studio",
                    "case": uid,
                    "a": t_key,
                    "b": b_key,
                    "target": t_key,
                    "target_mode": F5_ARM,
                    "base_mode": STUDIO_ARM,
                    "stratum": stratum,
                    "left_is_a": bool(left_is_a),
                }
            )

    # Group 2: f5_vs_real across 10 stratified sentences (5 short + 5 long, left/right 5/5 total)
    g2_short_idx = sorted(int(i) for i in rng.permutation(len(short_ids))[:5])
    g2_long_idx = sorted(int(i) for i in rng.permutation(len(long_ids))[:5])
    g2_short_ids = [short_ids[i] for i in g2_short_idx]
    g2_long_ids = [long_ids[i] for i in g2_long_idx]
    flip_majority = bool(rng.integers(2))
    g2_specs = (
        ("short", g2_short_ids, 3 if not flip_majority else 2),
        ("long", g2_long_ids, 2 if not flip_majority else 3),
    )
    for stratum, uids, n_left in g2_specs:
        sides = np.array([True] * n_left + [False] * (len(uids) - n_left), dtype=bool)
        rng.shuffle(sides)
        for uid, left_is_a in zip(uids, sides):
            t_key, b_key = f"{uid}/{F5_ARM}", f"{uid}/{REAL_ARM}"
            main_pairs.append(
                {
                    "group": "f5_vs_real",
                    "case": uid,
                    "a": t_key,
                    "b": b_key,
                    "target": t_key,
                    "target_mode": F5_ARM,
                    "base_mode": REAL_ARM,
                    "stratum": stratum,
                    "left_is_a": bool(left_is_a),
                }
            )

    for i, p in enumerate(main_pairs):
        p["id"] = f"p{i:02d}"

    combined = [main_pairs[i] for i in rng.permutation(len(main_pairs))]

    # Select 4 repeats for f5_vs_studio (2 short + 2 long) and 2 for f5_vs_real (1 short + 1 long)
    repeat_targets = (
        ("f5_vs_studio", "short"),
        ("f5_vs_studio", "short"),
        ("f5_vs_studio", "long"),
        ("f5_vs_studio", "long"),
        ("f5_vs_real", "short"),
        ("f5_vs_real", "long"),
    )
    chosen_ids: set[str] = set()
    repeats: list[dict[str, Any]] = []
    for r_idx, (grp, stratum) in enumerate(repeat_targets):
        early_pool = [
            p for p in combined[:18] if p["group"] == grp and p["stratum"] == stratum and p["id"] not in chosen_ids
        ]
        pool = early_pool or [p for p in combined[:-6] if p["group"] == grp and p["stratum"] == stratum and p["id"] not in chosen_ids]
        if not pool:
            pool = [p for p in combined if p["group"] == grp and p["stratum"] == stratum and p["id"] not in chosen_ids]
        src = pool[int(rng.integers(len(pool)))]
        chosen_ids.add(src["id"])
        r = dict(src)
        r["id"] = f"r{r_idx}"
        r["repeat_of"] = src["id"]
        r["left_is_a"] = not src["left_is_a"]
        repeats.append(r)

    pos_by_id = {p["id"]: idx for idx, p in enumerate(combined)}
    for r in repeats:
        orig_idx = pos_by_id[r["repeat_of"]]
        min_ins = min(len(combined), max(18, orig_idx + 5))
        ins_idx = int(rng.integers(min_ins, len(combined) + 1))
        combined.insert(ins_idx, r)
        pos_by_id = {p["id"]: idx for idx, p in enumerate(combined)}

    for r in repeats:
        idx_r = pos_by_id[r["id"]]
        idx_orig = pos_by_id[r["repeat_of"]]
        assert idx_r >= idx_orig + 5, f"Repeat {r['id']} at {idx_r} too close to {r['repeat_of']} at {idx_orig}"

    meta = {
        "short": list(short_ids),
        "long": list(long_ids),
        "f5_vs_real_short": g2_short_ids,
        "f5_vs_real_long": g2_long_ids,
    }
    return combined, meta


def build_p4_listen_spec(
    out_dir: Path,
    *,
    stimuli_path: Path = RULER_R1_STIMULI,
    manifest_path: Path = RULER_MANIFEST,
    seed: int = BLIND_SEED,
) -> dict[str, Any]:
    short_c, long_c = load_ruler_r1_cases(speaker="bdl", stimuli_path=stimuli_path, manifest_path=manifest_path)
    pairs, meta = build_p4_blind_pairs([c["id"] for c in short_c], [c["id"] for c in long_c], seed=seed)

    audio_paths: dict[str, Path] = {}
    for p in pairs:
        for key in (p["a"], p["b"]):
            if key in audio_paths:
                continue
            uid, arm = key.split("/", 1)
            wp = _wav_path(out_dir, uid, arm)
            if not wp.is_file():
                raise FileNotFoundError(f"Missing audio for {key}: {wp}")
            audio_paths[key] = wp

    keys = sorted(audio_paths)
    rng = np.random.default_rng(seed + 1)
    audio_ids = {k: f"a{i:03d}" for i, k in zip(rng.permutation(len(keys)), keys)}

    presented = []
    for p in pairs:
        left, right = (p["a"], p["b"]) if p["left_is_a"] else (p["b"], p["a"])
        presented.append({**p, "left": left, "right": right, "left_audio": audio_ids[left], "right_audio": audio_ids[right]})

    audio_map = {
        aid: (audio_paths[k].relative_to(EXP_DIR).as_posix() if audio_paths[k].is_relative_to(EXP_DIR) else audio_paths[k].as_posix())
        for k, aid in audio_ids.items()
    }
    payload: dict[str, Any] = {
        "schema": "en-nat-p4-blind-bdl-listen-v1",
        "seed": seed,
        "meta": meta,
        "pairs": presented,
        "audio": audio_map,
    }
    payload["fingerprint"] = v1.file_fingerprint(payload)
    return payload


def build_p4_listen_page(
    *,
    out_dir: Path = OUT_DIR,
    html_path: Path = DEFAULT_HTML,
    stimuli_path: Path = RULER_R1_STIMULI,
    manifest_path: Path = RULER_MANIFEST,
    log=print,
) -> dict[str, Any]:
    payload = build_p4_listen_spec(out_dir, stimuli_path=stimuli_path, manifest_path=manifest_path)
    write_json(out_dir / "listen_spec.json", payload)

    audio: dict[str, str] = {}
    for aid, rel in payload["audio"].items():
        p = Path(rel)
        wp = p if p.is_absolute() else (EXP_DIR / p)
        audio[aid] = "data:audio/wav;base64," + base64.b64encode(wp.read_bytes()).decode("ascii")

    pairs = [[p["id"], p["left_audio"], p["right_audio"]] for p in payload["pairs"]]
    html = (
        _page_template()
        .replace("__N__", str(len(pairs)))
        .replace("__FP__", payload["fingerprint"])
        .replace("__PAIRS__", json.dumps(pairs))
        .replace("__AUDIO__", json.dumps(audio))
    )
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(html, encoding="utf-8")
    log(
        f"[P4-Listen] Wrote {html_path} ({html_path.stat().st_size / 1e6:.2f} MB, {len(pairs)} pairs, "
        f"{len(audio)} clips, fingerprint {payload['fingerprint']})",
        flush=True,
    )
    return payload


def _parse_answers_rows(out_dir: Path, answers_path: Path, exp_schema: str, human_schema: str) -> dict[str, Any]:
    payload = read_json(out_dir / "listen_spec.json")
    if payload["fingerprint"] != v1.file_fingerprint(payload):
        raise ValueError("Listening spec fingerprint is invalid")
    answers = json.loads(Path(answers_path).read_text(encoding="utf-8"))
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
        "schema": human_schema,
        "fingerprint": payload["fingerprint"],
        "answers_sha256": file_sha(answers_path),
        "started": answers["started"],
        "finished": answers["finished"],
        "imported": datetime.now(timezone.utc).isoformat(),
        "rows": rows,
    }
    write_json(out_dir / "human.json", result)
    return result


def import_p4_answers(out_dir: Path, answers_path: Path) -> dict[str, Any]:
    return _parse_answers_rows(
        out_dir,
        answers_path,
        "en-nat-p4-blind-bdl-answers-v1",
        "en-nat-p4-blind-bdl-human-v1",
    )


def report_p4_blind(out_dir: Path, *, log=print) -> dict[str, Any]:
    human = read_json(out_dir / "human.json")
    rows = human["rows"]
    all_orig = {r["id"]: r for r in rows if not r["repeat_of"]}
    all_rep = [r for r in rows if r["repeat_of"]]

    groups_out: dict[str, Any] = {}
    md_lines = ["# Stage P4 BDL Blind Listening Report", ""]

    for grp in ("f5_vs_studio", "f5_vs_real"):
        g_orig = [r for r in rows if r["group"] == grp and not r["repeat_of"]]
        g_rep = [r for r in rows if r["group"] == grp and r["repeat_of"]]
        incon = [
            {"repeat_id": r["id"], "original_id": r["repeat_of"], "stratum": r["stratum"], "case": r["case"]}
            for r in g_rep
            if all_orig[r["repeat_of"]]["preferred"] != r["preferred"]
        ]
        cons_rep = len(g_rep) - len(incon)
        n = len(g_orig)
        wins = sum(r["preferred"] == r["target"] for r in g_orig)
        lo, hi = wilson(wins, n)
        p1 = one_sided_binomial_p(wins, n)
        p2 = _two_sided_binomial_p(wins, n)
        strata = {}
        for st in ("short", "long"):
            st_rows = [r for r in g_orig if r["stratum"] == st]
            sw = sum(r["preferred"] == r["target"] for r in st_rows)
            strata[st] = {"wins": sw, "n": len(st_rows), "rate": sw / len(st_rows) if st_rows else None}

        entry: dict[str, Any] = {
            "target_mode": g_orig[0]["target_mode"],
            "base_mode": g_orig[0]["base_mode"],
            "wins": wins,
            "n": n,
            "rate": wins / n if n else None,
            "wilson95": [lo, hi],
            "p_one_sided": p1,
            "p_two_sided": p2,
            "repeats": len(g_rep),
            "consistent_repeats": cons_rep,
            "inconsistent": incon,
            "strata": strata,
        }
        if grp == "f5_vs_studio":
            if wins >= GATE_THRESHOLD and cons_rep >= MIN_CONSISTENT_REPEATS:
                verdict = "PASS"
            elif wins >= GATE_THRESHOLD:
                verdict = "INCONCLUSIVE_LOW_CONSISTENCY"
            else:
                verdict = "FAIL"
            entry["verdict"] = verdict
            entry["threshold"] = GATE_THRESHOLD
            entry["min_consistent_repeats"] = MIN_CONSISTENT_REPEATS
            md_lines.append(
                f"- `{grp}` (`{F5_ARM}` vs `{STUDIO_ARM}`): **{verdict}** `{wins}/{n}` ({wins / n:.0%} [{lo:.0%}, {hi:.0%}], "
                f"p1={p1:.4f}, repeats={cons_rep}/{len(g_rep)}, short={strata['short']['wins']}/{strata['short']['n']}, "
                f"long={strata['long']['wins']}/{strata['long']['n']})"
            )
        else:
            md_lines.append(
                f"- `{grp}` (`{F5_ARM}` vs `{REAL_ARM}`): `{wins}/{n}` ({wins / n:.0%} [{lo:.0%}, {hi:.0%}], "
                f"p2={p2:.4f}, repeats={cons_rep}/{len(g_rep)}, short={strata['short']['wins']}/{strata['short']['n']}, "
                f"long={strata['long']['wins']}/{strata['long']['n']})"
            )
        groups_out[grp] = entry

    overall_incon = sum(len(v["inconsistent"]) for v in groups_out.values())
    payload = {
        "schema": "en-nat-p4-blind-bdl-report-v1",
        "created": datetime.now(timezone.utc).isoformat(),
        "listener": {
            "total_pairs": len(all_orig),
            "total_repeats": len(all_rep),
            "consistent_repeats": len(all_rep) - overall_incon,
            "median_ms": float(np.median([r["ms"] for r in rows])),
        },
        "groups": groups_out,
    }
    write_json(out_dir / "report.json", payload)
    md_lines.append(
        f"- Overall listener: {len(all_rep) - overall_incon}/{len(all_rep)} repeats consistent, "
        f"median {payload['listener']['median_ms'] / 1000.0:.1f} s/pair."
    )
    txt = "\n".join(md_lines)
    (out_dir / "report.md").write_text(txt + "\n", encoding="utf-8")
    log(txt, flush=True)
    return payload


def _rms_page_template() -> str:
    return (
        v1.PAGE.replace("PyBotTTS V1 声码器与 C0 上限盲听", "PyBotTTS Stage P4 纯英盲听门禁（RMS, 24 对）")
        .replace('"v1-vocoder-"', '"en-nat-p4-blind-rms-"')
        .replace('"v1-vocoder-answers-v1"', '"en-nat-p4-blind-rms-answers-v1"')
        .replace('"v1_vocoder_answers.json"', '"en_nat_p4_blind_rms_answers.json"')
    )


def run_p4_rms_gate20(
    *,
    out_dir: Path = RMS_OUT_DIR,
    p4_root: Path = P4_OUT_ROOT,
    skip_judge: bool = False,
    log=print,
) -> dict[str, Any]:
    """Synthesize RMS RULER-R1 20 sentences (`Old_PyBot_Studio` vs `P4_f5_aew_500`), equalize & score."""
    from concurrent.futures import ThreadPoolExecutor

    short_c, long_c = load_ruler_r1_cases(speaker="rms")
    all_cases = short_c + long_c
    mf = read_json(RULER_MANIFEST)
    rms_paths = [REPO_ROOT / p for p in mf["enrollment"]["rms"]]
    bdl_paths = [REPO_ROOT / p for p in mf["enrollment"]["bdl"]]

    prof_id = "en_nat_p4_blind_rms"
    tgt_prof = extract_clone_profile_from_wavs(rms_paths, name=prof_id, profile_id=prof_id)
    bundle = _load_p4_bank_bundle(p4_root, "f5_aew_500")

    eng = LarynxStudioEngine()
    eng.ensure_ready()
    with eng._clone_lock:
        eng._clone_profiles[prof_id] = tgt_prof

    rows: list[dict[str, Any]] = []
    agg_dyn: dict[str, list[dict[str, Any]]] = {STUDIO_ARM: [], F5_ARM: []}
    judge_jobs: list[tuple[str, str, str, np.ndarray]] = []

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
        with (
            patch(
                "exp_20_pybot_larynx.multilingual.renderer._resolve_base_choice",
                lambda *a, _b=bundle, **kw: ("male", _b["bank_name"], "p4_eval", {}, {}, _b["kb"]),
            ),
            patch(
                "exp_20_pybot_larynx.multilingual.renderer.get_coherent_phasor_for_base",
                lambda *a, _b=bundle, **kw: _b["coh"],
            ),
            patch(
                "exp_20_pybot_larynx.clone.xling_profile.load_base_source_profile",
                lambda *a, _b=bundle, **kw: _b["src_prof"],
            ),
        ):
            rec_new = _synth_s13(eng, text, profile_id=prof_id)

        eq_db = equalized_wavs(out_dir / "wavs" / uid, {STUDIO_ARM: rec_old.samples, F5_ARM: rec_new.samples}, target_db=-20.0)
        dyn_row: dict[str, Any] = {}
        sanity_row: dict[str, bool] = {}
        for arm in (STUDIO_ARM, F5_ARM):
            w_eq, _ = sf.read(_wav_path(out_dir, uid, arm), dtype="float64")
            ok = bool(check_wav_sanity(w_eq, SR)["ok"])
            if not ok:
                raise RuntimeError(f"RMS WAV sanity check failed for {uid}/{arm}")
            sanity_row[arm] = ok
            st = _band_stats_wav(w_eq)
            dyn_row[arm] = st
            agg_dyn[arm].append(st)
            judge_jobs.append((arm, uid, text, _to_16k(w_eq)))

        rows.append(
            {
                "idx": idx,
                "id": uid,
                "stratum": stratum,
                "text": text,
                "durations_s": {STUDIO_ARM: round(float(rec_old.duration_s), 4), F5_ARM: round(float(rec_new.duration_s), 4)},
                "equalized_level_dbfs": round(float(eq_db), 3),
                "wav_sanity_ok": sanity_row,
                "cepstral_dynamics": dyn_row,
            }
        )
        log(f"[P4-Gate20-RMS] {idx:02d}/20 {uid} ({stratum}) eq={eq_db:.2f}dBFS dur={rec_old.duration_s:.2f}/{rec_new.duration_s:.2f}s", flush=True)

    dyn_mean = {
        arm: {
            "q8_24": round(float(np.mean([r["q8_24"] for r in agg_dyn[arm]])), 3),
            "c1_7": {k: round(float(np.mean([r["c1_7"][k] for r in agg_dyn[arm]])), 3) for k in ("temporal_std_db", "frame_flux_db")},
            "c8_23": {k: round(float(np.mean([r["c8_23"][k] for r in agg_dyn[arm]])), 3) for k in ("temporal_std_db", "frame_flux_db")},
        }
        for arm in (STUDIO_ARM, F5_ARM)
    }

    asr_summary: dict[str, Any] = {}
    ecapa_summary: dict[str, Any] = {}
    if not skip_judge:
        from tools.judge.judge_cli import JudgeModels, _edit_distance, load_audio_16k_mono, normalize_for_wer

        jm = JudgeModels(load_asr=True)
        bdl_cent = _l2_norm(np.mean(np.stack([jm.embed(load_audio_16k_mono(p)) for p in bdl_paths], axis=0), axis=0))
        rms_cent = _l2_norm(np.mean(np.stack([jm.embed(load_audio_16k_mono(p)) for p in rms_paths], axis=0), axis=0))
        embs = {(arm, uid): jm.embed(w16) for arm, uid, _, w16 in judge_jobs}
        with ThreadPoolExecutor(max_workers=6) as pool:
            asrs = dict(pool.map(lambda j: ((j[0], j[1]), jm.transcribe(j[3], "en")), judge_jobs))

        for arm in (STUDIO_ARM, F5_ARM):
            tot_ed, tot_ref, s_bdl, s_rms, per_sent = 0, 0, [], [], []
            for a_m, uid, ref_txt, _ in judge_jobs:
                if a_m != arm:
                    continue
                rw = normalize_for_wer(ref_txt)
                hyp = asrs[(arm, uid)]
                ed = _edit_distance(rw, normalize_for_wer(hyp))
                tot_ed += ed
                tot_ref += len(rw)
                sb = float(np.dot(embs[(arm, uid)], bdl_cent))
                sr_v = float(np.dot(embs[(arm, uid)], rms_cent))
                s_bdl.append(sb)
                s_rms.append(sr_v)
                per_sent.append({"id": uid, "edits": int(ed), "ref_words": int(len(rw)), "asr": hyp, "sim_rms": round(sr_v, 4), "sim_bdl": round(sb, 4)})
            mb, mr = float(np.mean(s_bdl)), float(np.mean(s_rms))
            asr_summary[arm] = {"corpus_wer": round(float(tot_ed / max(1, tot_ref)), 4), "total_edits": int(tot_ed), "total_ref_words": int(tot_ref), "per_sentence": per_sent}
            ecapa_summary[arm] = {"sim_rms": round(mr, 4), "sim_bdl": round(mb, 4), "target_vs_foil_margin": round(mr - mb, 4)}

    payload = {
        "schema": "en-nat-p4-blind-rms-objective-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "speaker": "rms",
        "runtime_neural_weights_mb": 0.0,
        "n_sentences": len(rows),
        "all_wav_sanity_ok": all(all(r["wav_sanity_ok"].values()) for r in rows),
        "cepstral_dynamics_mean": dyn_mean,
        "whisper_intelligibility": asr_summary,
        "ecapa_speaker": ecapa_summary,
        "rows": rows,
    }
    write_json(out_dir / "objective_report.json", payload)

    md_lines = [
        "# Stage P4 RMS RULER-R1 Objective Pre-Flight",
        "",
        f"- Runtime ML weights: `0.0 MB` | WAV sanity: `{payload['all_wav_sanity_ok']}`",
        "",
        "| Arm | q8 | c1..7 std/flux | c8..23 std/flux | WER (ed/words) | sim_rms | sim_bdl | margin |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in (STUDIO_ARM, F5_ARM):
        dm = dyn_mean[arm]
        w_str = f"{asr_summary[arm]['corpus_wer']} ({asr_summary[arm]['total_edits']}/{asr_summary[arm]['total_ref_words']})" if asr_summary else "-"
        sr_v = ecapa_summary[arm]["sim_rms"] if ecapa_summary else "-"
        sb = ecapa_summary[arm]["sim_bdl"] if ecapa_summary else "-"
        mg = ecapa_summary[arm]["target_vs_foil_margin"] if ecapa_summary else "-"
        md_lines.append(
            f"| `{arm}` | {dm['q8_24']} | {dm['c1_7']['temporal_std_db']} / {dm['c1_7']['frame_flux_db']} | "
            f"{dm['c8_23']['temporal_std_db']} / {dm['c8_23']['frame_flux_db']} | {w_str} | {sr_v} | {sb} | {mg} |"
        )
    (out_dir / "summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return payload


def build_p4_rms_listen_spec(
    out_dir: Path,
    *,
    stimuli_path: Path = RULER_R1_STIMULI,
    manifest_path: Path = RULER_MANIFEST,
    seed: int = BLIND_SEED + 100,
) -> dict[str, Any]:
    short_c, long_c = load_ruler_r1_cases(speaker="rms", stimuli_path=stimuli_path, manifest_path=manifest_path)
    pairs, meta = build_gate20_pairs([c["id"] for c in short_c], [c["id"] for c in long_c], target_mode=F5_ARM, base_mode=STUDIO_ARM, seed=seed)
    meta["speaker"] = "rms"

    audio_paths: dict[str, Path] = {}
    for p in pairs:
        for key in (p["a"], p["b"]):
            if key in audio_paths:
                continue
            uid, arm = key.split("/", 1)
            wp = _wav_path(out_dir, uid, arm)
            if not wp.is_file():
                raise FileNotFoundError(f"Missing audio for {key}: {wp}")
            audio_paths[key] = wp

    keys = sorted(audio_paths)
    rng = np.random.default_rng(seed + 1)
    audio_ids = {k: f"a{i:03d}" for i, k in zip(rng.permutation(len(keys)), keys)}
    presented = [{**p, "left": (p["a"] if p["left_is_a"] else p["b"]), "right": (p["b"] if p["left_is_a"] else p["a"])} for p in pairs]
    for p in presented:
        p["left_audio"] = audio_ids[p["left"]]
        p["right_audio"] = audio_ids[p["right"]]

    audio_map = {
        aid: (audio_paths[k].relative_to(EXP_DIR).as_posix() if audio_paths[k].is_relative_to(EXP_DIR) else audio_paths[k].as_posix())
        for k, aid in audio_ids.items()
    }
    payload: dict[str, Any] = {
        "schema": "en-nat-p4-blind-rms-listen-v1",
        "seed": seed,
        "meta": meta,
        "pairs": presented,
        "audio": audio_map,
    }
    payload["fingerprint"] = v1.file_fingerprint(payload)
    return payload


def build_p4_rms_listen_page(
    *,
    out_dir: Path = RMS_OUT_DIR,
    html_path: Path = RMS_HTML,
    stimuli_path: Path = RULER_R1_STIMULI,
    manifest_path: Path = RULER_MANIFEST,
    log=print,
) -> dict[str, Any]:
    payload = build_p4_rms_listen_spec(out_dir, stimuli_path=stimuli_path, manifest_path=manifest_path)
    write_json(out_dir / "listen_spec.json", payload)

    audio: dict[str, str] = {}
    for aid, rel in payload["audio"].items():
        p = Path(rel)
        wp = p if p.is_absolute() else (EXP_DIR / p)
        audio[aid] = "data:audio/wav;base64," + base64.b64encode(wp.read_bytes()).decode("ascii")

    pairs = [[p["id"], p["left_audio"], p["right_audio"]] for p in payload["pairs"]]
    html = (
        _rms_page_template()
        .replace("__N__", str(len(pairs)))
        .replace("__FP__", payload["fingerprint"])
        .replace("__PAIRS__", json.dumps(pairs))
        .replace("__AUDIO__", json.dumps(audio))
    )
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(html, encoding="utf-8")
    log(f"[P4-Listen-RMS] Wrote {html_path} ({html_path.stat().st_size / 1e6:.2f} MB, {len(pairs)} pairs, {len(audio)} clips, fingerprint {payload['fingerprint']})", flush=True)
    return payload


def import_p4_rms_answers(out_dir: Path, answers_path: Path) -> dict[str, Any]:
    return _parse_answers_rows(
        out_dir,
        answers_path,
        "en-nat-p4-blind-rms-answers-v1",
        "en-nat-p4-blind-rms-human-v1",
    )


def report_p4_rms_gate20(out_dir: Path, *, log=print) -> dict[str, Any]:
    human = read_json(out_dir / "human.json")
    rows = human["rows"]
    originals = {r["id"]: r for r in rows if not r["repeat_of"]}
    repeats = [r for r in rows if r["repeat_of"]]
    inconsistent = [
        {"repeat_id": r["id"], "original_id": r["repeat_of"], "stratum": r["stratum"], "case": r["case"]}
        for r in repeats
        if originals[r["repeat_of"]]["preferred"] != r["preferred"]
    ]
    cons_rep = len(repeats) - len(inconsistent)
    orig_list = list(originals.values())
    n = len(orig_list)
    wins = sum(r["preferred"] == r["target"] for r in orig_list)
    lo, hi = wilson(wins, n)
    p1 = one_sided_binomial_p(wins, n)

    if wins >= GATE_THRESHOLD and cons_rep >= MIN_CONSISTENT_REPEATS:
        verdict = "PASS"
    elif wins >= GATE_THRESHOLD:
        verdict = "INCONCLUSIVE_LOW_CONSISTENCY"
    else:
        verdict = "FAIL"

    strata = {}
    for st in ("short", "long"):
        st_rows = [r for r in orig_list if r["stratum"] == st]
        sw = sum(r["preferred"] == r["target"] for r in st_rows)
        strata[st] = {"wins": sw, "n": len(st_rows), "rate": sw / len(st_rows) if st_rows else None}

    payload = {
        "schema": "en-nat-p4-blind-rms-report-v1",
        "created": datetime.now(timezone.utc).isoformat(),
        "speaker": "rms",
        "listener": {
            "pairs": n,
            "repeats": len(repeats),
            "consistent_repeats": cons_rep,
            "inconsistent": inconsistent,
            "median_ms": float(np.median([r["ms"] for r in rows])),
        },
        "gate": {
            "target_mode": F5_ARM,
            "base_mode": STUDIO_ARM,
            "wins": wins,
            "n": n,
            "rate": wins / n if n else None,
            "wilson95": [lo, hi],
            "p_one_sided": p1,
            "threshold": GATE_THRESHOLD,
            "min_consistent_repeats": MIN_CONSISTENT_REPEATS,
            "verdict": verdict,
            "strata": strata,
        },
    }
    write_json(out_dir / "report.json", payload)
    lines = [
        f"Listener (RMS P4): {cons_rep}/{len(repeats)} repeats consistent; median {payload['listener']['median_ms'] / 1000:.1f} s/pair.",
        f"Verdict: **{verdict}** (`{wins}/{n}` = {wins / n:.0%} [{lo:.0%}, {hi:.0%}], p = {p1:.4f})",
        f"- Short: `{strata['short']['wins']}/{strata['short']['n']}`, Long: `{strata['long']['wins']}/{strata['long']['n']}`",
    ]
    txt = "\n".join(lines)
    (out_dir / "report.md").write_text(txt + "\n", encoding="utf-8")
    log(txt, flush=True)
    return payload


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=("run", "listen", "import", "report"))
    ap.add_argument("answers", nargs="?", type=Path)
    ap.add_argument("--speaker", choices=("bdl", "rms"), default="bdl")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--p4-root", type=Path, default=P4_OUT_ROOT)
    ap.add_argument("--html", type=Path, default=None)
    ap.add_argument("--skip-judge", action="store_true")
    args = ap.parse_args()

    out_dir = args.out or (RMS_OUT_DIR if args.speaker == "rms" else OUT_DIR)
    html_path = args.html or (RMS_HTML if args.speaker == "rms" else DEFAULT_HTML)

    if args.speaker == "rms":
        if args.action == "run":
            run_p4_rms_gate20(out_dir=out_dir, p4_root=args.p4_root, skip_judge=args.skip_judge)
        elif args.action == "listen":
            build_p4_rms_listen_page(out_dir=out_dir, html_path=html_path)
        elif args.action == "import":
            if args.answers is None:
                ap.error("import requires ANSWERS.json path")
            import_p4_rms_answers(out_dir, args.answers)
        else:
            report_p4_rms_gate20(out_dir)
    else:
        if args.action == "run":
            run_p4_blind(out_dir=out_dir, p4_root=args.p4_root)
        elif args.action == "listen":
            build_p4_listen_page(out_dir=out_dir, html_path=html_path)
        elif args.action == "import":
            if args.answers is None:
                ap.error("import requires ANSWERS.json path")
            import_p4_answers(out_dir, args.answers)
        else:
            report_p4_blind(out_dir)


if __name__ == "__main__":
    main()
