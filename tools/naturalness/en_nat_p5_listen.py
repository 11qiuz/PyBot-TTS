"""Stage P5 Dual-Speaker US Female RULER-R1 Blind Listening Gate (`clb` + `slt`).

Generates 24-pair (20 unique RULER-R1 sentences + 4 swapped >=5-spaced repeats)
equal-level blinded A/B listening gates comparing `P5_f5_lnh_500` (with
`male_parity` xling-source + F1-F2 clarity guard) against `Old_PyBot_Studio`
using strictly 0.0 MB runtime neural weights.

Commands:
    run     --speaker {clb,slt,both} [--out PATH] [--p5-root PATH] [--skip-judge]
    listen  --speaker {clb,slt,both} [--out PATH] [--html PATH]
    import  ANSWERS.json --speaker {clb,slt} [--out PATH]
    report  --speaker {clb,slt} [--out PATH]
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import soundfile as sf

from exp_20_pybot_larynx import EXP_DIR, SR
from exp_20_pybot_larynx.clone import xling_profile as _xp
from exp_20_pybot_larynx.clone.profile import extract_clone_profile_from_wavs
from exp_v5_eval.metrics import check_wav_sanity
from pybot_webui.engine import LarynxStudioEngine

from . import v1_vocoder_audit as v1
from .en_nat_p4_listen import STUDIO_ARM, _load_p4_bank_bundle, _parse_answers_rows, _wav_path
from .en_nat_p5_female_bank import (
    OUT_ROOT as P5_OUT_ROOT,
    _xling_cfg_for_mode,
    ensure_female_enrollment,
)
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
from .ruler_r1_stats import wilson
from .ruler_r2_diag import one_sided_binomial_p

SPEAKERS: tuple[str, ...] = ("clb", "slt")
F5_ARM = "P5_f5_lnh_500"
BLIND_SEEDS: dict[str, int] = {"clb": 20261228, "slt": 20261328}


def _norm_speaker(speaker: str) -> str:
    sp = str(speaker).strip().lower()
    if sp not in SPEAKERS:
        raise ValueError(f"Unsupported speaker={speaker!r}; expected one of {SPEAKERS}")
    return sp


def default_out_dir(speaker: str, *, p5_root: Path = P5_OUT_ROOT) -> Path:
    return p5_root / f"blind_{_norm_speaker(speaker)}"


def default_html_path(speaker: str, *, p5_root: Path = P5_OUT_ROOT) -> Path:
    return p5_root / f"listen_blind_p5_{_norm_speaker(speaker)}.html"


def _answer_schema(speaker: str) -> str:
    return f"en-nat-p5-blind-{_norm_speaker(speaker)}-answers-v1"


def _page_template(speaker: str) -> str:
    sp = _norm_speaker(speaker)
    sp_u = sp.upper()
    return (
        v1.PAGE.replace("PyBotTTS V1 声码器与 C0 上限盲听", f"PyBotTTS Stage P5 纯英女声盲听门禁（{sp_u}, 24 对）")
        .replace('"v1-vocoder-"', f'"en-nat-p5-blind-{sp}-"')
        .replace('"v1-vocoder-answers-v1"', f'"{_answer_schema(sp)}"')
        .replace('"v1_vocoder_answers.json"', f'"en_nat_p5_blind_{sp}_answers.json"')
    )


def run_p5_gate20(
    speaker: str,
    *,
    out_dir: Path | None = None,
    p5_root: Path = P5_OUT_ROOT,
    skip_judge: bool = False,
    log=print,
) -> dict[str, Any]:
    """Synthesize & equalize 20 RULER-R1 sentences for `clb` or `slt`, then score pre-flight."""
    sp = _norm_speaker(speaker)
    out = out_dir or default_out_dir(sp, p5_root=p5_root)
    out.mkdir(parents=True, exist_ok=True)

    clb_paths, slt_paths, _ = ensure_female_enrollment(out_root=p5_root)
    target_paths = clb_paths if sp == "clb" else slt_paths
    prof_id = f"en_nat_p5_blind_{sp}"
    tgt_prof = extract_clone_profile_from_wavs(target_paths, name=prof_id, profile_id=prof_id)

    short_c, long_c = load_ruler_r1_cases(speaker="bdl")
    all_cases = short_c + long_c

    bundle = _load_p4_bank_bundle(p5_root, "f5_lnh_500")
    cfg_par = _xling_cfg_for_mode("male_parity")
    real_apply = _xp.apply_xling_clone_to_control

    def _wrapped_apply(*args: Any, **kwargs: Any):
        if kwargs.get("cfg") is None:
            kwargs["cfg"] = cfg_par
        return real_apply(*args, **kwargs)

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
                lambda *a, _b=bundle, **kw: ("sf", _b["bank_name"], "p5_blind", {}, {}, _b["kb"]),
            ),
            patch(
                "exp_20_pybot_larynx.multilingual.renderer.get_coherent_phasor_for_base",
                lambda *a, _b=bundle, **kw: _b["coh"],
            ),
            patch(
                "exp_20_pybot_larynx.clone.xling_profile.load_base_source_profile",
                lambda *a, _b=bundle, **kw: _b["src_prof"],
            ),
            patch(
                "exp_20_pybot_larynx.clone.xling_profile.apply_xling_clone_to_control",
                _wrapped_apply,
            ),
        ):
            rec_new = _synth_s13(
                eng,
                text,
                profile_id=prof_id,
                base_voice_policy="female_sf",
                quality_tier="hq",
                deep_habit=False,
                clone_f0=True,
                clone_rate=False,
            )

        eq_db = equalized_wavs(out / "wavs" / uid, {STUDIO_ARM: rec_old.samples, F5_ARM: rec_new.samples}, target_db=-20.0)
        dyn_row: dict[str, Any] = {}
        sanity_row: dict[str, bool] = {}
        for arm in (STUDIO_ARM, F5_ARM):
            w_eq, _ = sf.read(_wav_path(out, uid, arm), dtype="float64")
            ok = bool(check_wav_sanity(w_eq, SR)["ok"])
            if not ok:
                raise RuntimeError(f"P5 {sp.upper()} WAV sanity check failed for {uid}/{arm}")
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
        log(
            f"[P5-Gate20-{sp.upper()}] {idx:02d}/20 {uid} ({stratum}) eq={eq_db:.2f}dBFS "
            f"dur={rec_old.duration_s:.2f}/{rec_new.duration_s:.2f}s",
            flush=True,
        )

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
        clb_cent = _l2_norm(np.mean(np.stack([jm.embed(load_audio_16k_mono(p)) for p in clb_paths], axis=0), axis=0))
        slt_cent = _l2_norm(np.mean(np.stack([jm.embed(load_audio_16k_mono(p)) for p in slt_paths], axis=0), axis=0))
        embs = {(arm, uid): jm.embed(w16) for arm, uid, _, w16 in judge_jobs}
        with ThreadPoolExecutor(max_workers=6) as pool:
            asrs = dict(pool.map(lambda j: ((j[0], j[1]), jm.transcribe(j[3], "en")), judge_jobs))

        for arm in (STUDIO_ARM, F5_ARM):
            tot_ed, tot_ref, s_clb, s_slt, per_sent = 0, 0, [], [], []
            for a_m, uid, ref_txt, _ in judge_jobs:
                if a_m != arm:
                    continue
                rw = normalize_for_wer(ref_txt)
                hyp = asrs[(arm, uid)]
                ed = _edit_distance(rw, normalize_for_wer(hyp))
                tot_ed += ed
                tot_ref += len(rw)
                sc = float(np.dot(embs[(arm, uid)], clb_cent))
                ss = float(np.dot(embs[(arm, uid)], slt_cent))
                s_clb.append(sc)
                s_slt.append(ss)
                per_sent.append(
                    {"id": uid, "edits": int(ed), "ref_words": int(len(rw)), "asr": hyp, "sim_clb": round(sc, 4), "sim_slt": round(ss, 4)}
                )
            mc, ms = float(np.mean(s_clb)), float(np.mean(s_slt))
            margin = (mc - ms) if sp == "clb" else (ms - mc)
            asr_summary[arm] = {
                "corpus_wer": round(float(tot_ed / max(1, tot_ref)), 4),
                "total_edits": int(tot_ed),
                "total_ref_words": int(tot_ref),
                "per_sentence": per_sent,
            }
            ecapa_summary[arm] = {
                "sim_clb": round(mc, 4),
                "sim_slt": round(ms, 4),
                "target_vs_foil_margin": round(margin, 4),
            }

    payload = {
        "schema": f"en-nat-p5-blind-{sp}-objective-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "speaker": sp,
        "xling_mode": "male_parity",
        "runtime_neural_weights_mb": 0.0,
        "n_sentences": len(rows),
        "all_wav_sanity_ok": all(all(r["wav_sanity_ok"].values()) for r in rows),
        "cepstral_dynamics_mean": dyn_mean,
        "whisper_intelligibility": asr_summary,
        "ecapa_speaker": ecapa_summary,
        "rows": rows,
    }
    write_json(out / "objective_report.json", payload)

    md_lines = [
        f"# Stage P5 {sp.upper()} RULER-R1 Objective Pre-Flight (`male_parity`)",
        "",
        f"- Runtime ML weights: `0.0 MB` | WAV sanity: `{payload['all_wav_sanity_ok']}`",
        "",
        "| Arm | q8 | c1..7 std/flux | c8..23 std/flux | WER (ed/words) | sim_clb | sim_slt | margin |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in (STUDIO_ARM, F5_ARM):
        dm = dyn_mean[arm]
        w_str = f"{asr_summary[arm]['corpus_wer']} ({asr_summary[arm]['total_edits']}/{asr_summary[arm]['total_ref_words']})" if asr_summary else "-"
        sc = ecapa_summary[arm]["sim_clb"] if ecapa_summary else "-"
        ss = ecapa_summary[arm]["sim_slt"] if ecapa_summary else "-"
        mg = ecapa_summary[arm]["target_vs_foil_margin"] if ecapa_summary else "-"
        md_lines.append(
            f"| `{arm}` | {dm['q8_24']} | {dm['c1_7']['temporal_std_db']} / {dm['c1_7']['frame_flux_db']} | "
            f"{dm['c8_23']['temporal_std_db']} / {dm['c8_23']['frame_flux_db']} | {w_str} | {sc} | {ss} | {mg} |"
        )
    (out / "summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return payload


def build_p5_listen_spec(
    speaker: str,
    out_dir: Path,
    *,
    stimuli_path: Path = RULER_R1_STIMULI,
    manifest_path: Path = RULER_MANIFEST,
    seed: int | None = None,
) -> dict[str, Any]:
    """Build deterministic 24-pair fingerprint-locked spec for `clb` or `slt`."""
    sp = _norm_speaker(speaker)
    eff_seed = BLIND_SEEDS[sp] if seed is None else int(seed)
    short_c, long_c = load_ruler_r1_cases(speaker="bdl", stimuli_path=stimuli_path, manifest_path=manifest_path)
    pairs, meta = build_gate20_pairs(
        [c["id"] for c in short_c],
        [c["id"] for c in long_c],
        target_mode=F5_ARM,
        base_mode=STUDIO_ARM,
        seed=eff_seed,
    )
    meta["speaker"] = sp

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
    rng = np.random.default_rng(eff_seed + 1)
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
        "schema": f"en-nat-p5-blind-{sp}-listen-v1",
        "seed": eff_seed,
        "meta": meta,
        "pairs": presented,
        "audio": audio_map,
    }
    payload["fingerprint"] = v1.file_fingerprint(payload)
    return payload


def build_p5_listen_page(
    speaker: str,
    *,
    out_dir: Path | None = None,
    html_path: Path | None = None,
    stimuli_path: Path = RULER_R1_STIMULI,
    manifest_path: Path = RULER_MANIFEST,
    log=print,
) -> dict[str, Any]:
    """Emit self-contained blinded HTML listening test for `clb` or `slt`."""
    sp = _norm_speaker(speaker)
    out = out_dir or default_out_dir(sp)
    dst_html = html_path or default_html_path(sp)
    payload = build_p5_listen_spec(sp, out, stimuli_path=stimuli_path, manifest_path=manifest_path)
    write_json(out / "listen_spec.json", payload)

    audio: dict[str, str] = {}
    for aid, rel in payload["audio"].items():
        p = Path(rel)
        wp = p if p.is_absolute() else (EXP_DIR / p)
        audio[aid] = "data:audio/wav;base64," + base64.b64encode(wp.read_bytes()).decode("ascii")

    pairs = [[p["id"], p["left_audio"], p["right_audio"]] for p in payload["pairs"]]
    html = (
        _page_template(sp)
        .replace("__N__", str(len(pairs)))
        .replace("__FP__", payload["fingerprint"])
        .replace("__PAIRS__", json.dumps(pairs))
        .replace("__AUDIO__", json.dumps(audio))
    )
    dst_html.parent.mkdir(parents=True, exist_ok=True)
    dst_html.write_text(html, encoding="utf-8")
    log(
        f"[P5-Listen-{sp.upper()}] Wrote {dst_html} ({dst_html.stat().st_size / 1e6:.2f} MB, "
        f"{len(pairs)} pairs, {len(audio)} clips, fingerprint {payload['fingerprint']})",
        flush=True,
    )
    return payload


def import_p5_answers(speaker: str, out_dir: Path, answers_path: Path) -> dict[str, Any]:
    """Validate and decode listener answers against `listen_spec.json`."""
    sp = _norm_speaker(speaker)
    return _parse_answers_rows(out_dir, answers_path, _answer_schema(sp), f"en-nat-p5-blind-{sp}-human-v1")


def report_p5_gate20(speaker: str, out_dir: Path, *, log=print) -> dict[str, Any]:
    """Compute formal binomial & repeat-consistency RULER-R1 verdict for `clb` or `slt`."""
    sp = _norm_speaker(speaker)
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
        "schema": f"en-nat-p5-blind-{sp}-report-v1",
        "created": datetime.now(timezone.utc).isoformat(),
        "speaker": sp,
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
        f"Listener ({sp.upper()} P5): {cons_rep}/{len(repeats)} repeats consistent; median {payload['listener']['median_ms'] / 1000:.1f} s/pair.",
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
    ap.add_argument("--speaker", choices=("clb", "slt", "both"), default="both")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--p5-root", type=Path, default=P5_OUT_ROOT)
    ap.add_argument("--html", type=Path, default=None)
    ap.add_argument("--skip-judge", action="store_true")
    args = ap.parse_args()

    speakers = SPEAKERS if args.speaker == "both" else (args.speaker,)
    if args.action in ("import", "report") and len(speakers) != 1:
        ap.error(f"{args.action} requires --speaker clb or --speaker slt")
    if (args.out is not None or args.html is not None) and len(speakers) != 1:
        ap.error("--out / --html require a single --speaker")

    for sp in speakers:
        out_dir = args.out or default_out_dir(sp, p5_root=args.p5_root)
        html_path = args.html or default_html_path(sp, p5_root=args.p5_root)
        if args.action == "run":
            run_p5_gate20(sp, out_dir=out_dir, p5_root=args.p5_root, skip_judge=args.skip_judge)
        elif args.action == "listen":
            build_p5_listen_page(sp, out_dir=out_dir, html_path=html_path)
        elif args.action == "import":
            if args.answers is None:
                ap.error("import requires ANSWERS.json path")
            import_p5_answers(sp, out_dir, args.answers)
        else:
            report_p5_gate20(sp, out_dir)


if __name__ == "__main__":
    main()
