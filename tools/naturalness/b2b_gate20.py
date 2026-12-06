"""B2b Formal RULER-R1 20-Pair Blind Gate on 20 Unseen Frozen Held-Out LJSpeech Sentences.

Compares ``b2b_ridge10_high_resid`` (pure-DSP 10-bin full-speech coupled log_env predictor)
against Stage 10 text-only ``baseline`` with zero oracle timing on the 20 unseen ``m15_lj_prosody``
held-out utterances (formal gate: >= 15/20 wins and >= 3/4 consistent repeats).

Commands:
    run                    render 40 WAVs (20 heldout x 2 modes) and score UTMOS22 + Mel-LSD
    listen --html PATH     build a 24-pair (20 main + 4 swapped repeats) blind A/B HTML page
    import ANSWERS.json    import exported b2b_gate20_answers.json into human.json
    report                 compute wins, Wilson 95% CI, binomial p-value, and formal verdict
"""

from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import pickle

import numpy as np

from exp_20_pybot_larynx import EXP_DIR, REPO_ROOT, SR
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames
from exp_20_pybot_larynx.clone.probe_paired_timbre import visible_wave
from exp_20_pybot_larynx.crossling.knowledge_en_stage10 import get_en_stage10_knowledge

from . import b2b_env10 as b2b
from .m14_probe import seed_for
from .m14_ruler import decode
from .m15_lj import save_wave, speech_file
from .m15_lj_data import read_json, write_json
from .m15_lj_model import base_control, render
from .m16_study import pcm_distance
from .ruler_r1_data import SAMPLES, file_sha
from .ruler_r1_stats import wilson
from .ruler_r2_diag import _factor_cases, one_sided_binomial_p
from . import v1_vocoder_audit as v1

OUT = SAMPLES / "b2b_gate20"
SEED = 202612068
GATE_THRESHOLD = 15
MIN_CONSISTENT_REPEATS = 3
CACHE = REPO_ROOT.parent / ".cache"
SPLIT_PATH = SAMPLES / "m15_lj_prosody/split.json"

B2B_GATE_PAGE = (
    v1.PAGE.replace("PyBotTTS V1 声码器与 C0 上限盲听", "PyBotTTS B2b 正式 20 句留出集盲听门禁")
    .replace('"v1-vocoder-"', '"b2b-gate20-"')
    .replace('"v1-vocoder-answers-v1"', '"b2b-gate20-answers-v1"')
    .replace('"v1_vocoder_answers.json"', '"b2b_gate20_answers.json"')
)


def _heldout_cases(split_path: Path = SPLIT_PATH) -> tuple[list[dict], list[dict]]:
    split = read_json(split_path)
    heldout = list(split["heldout"])
    if len(heldout) != 20:
        raise ValueError(f"Expected 20 heldout cases in {split_path}, got {len(heldout)}")
    short_p, long_p = _factor_cases()
    probe_ids = set(short_p + long_p)
    held_ids = {c["id"] for c in heldout}
    if held_ids & probe_ids:
        raise AssertionError(f"Heldout IDs overlap B2b probe cases: {sorted(held_ids & probe_ids)}")
    return heldout[:10], heldout[10:]


def _wav_path(out: Path, uid: str, mode: str) -> Path:
    return out / "wavs" / uid / f"{mode}.wav"


def run(out: Path = OUT, split_path: Path = SPLIT_PATH, log=print):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TORCH_HOME", str(CACHE / "ruler_r1/torch"))

    from .ruler_r1_judges import UTMOS22

    short_cases, long_cases = _heldout_cases(split_path)
    all_cases = short_cases + long_cases
    held_ids = {c["id"] for c in all_cases}

    if not b2b.TRAIN_CEP10_PATH.is_file():
        raise FileNotFoundError(f"Missing {b2b.TRAIN_CEP10_PATH}; run b2b_env10 extract first")

    with open(b2b.TRAIN_TOKENS_PATH, "rb") as f:
        tok_data = pickle.load(f)
    train_ids = set(tok_data.get("train_ids") or [])
    if train_ids & held_ids:
        raise AssertionError(f"Leakage between train_ids and heldout: {sorted(train_ids & held_ids)}")

    with np.load(b2b.TRAIN_CEP10_PATH, allow_pickle=False) as z:
        cep10_all = z["cep_10"]
        purity = z["purity_ok"]
        ref_log_amp = float(z["ref_log_amp"][0])

    bundle = b2b.fit_b2b_models(
        tok_data["tokens"],
        cep10_all,
        purity,
        ref_log_amp,
        np.asarray(tok_data.get("sil_cep64", np.zeros(b2b.N_CEP)), dtype=np.float64),
    )

    kb10 = get_en_stage10_knowledge()
    assert kb10 is not None
    ref_f0 = max(50.0, float(kb10.speaker_f0_med_hz))
    judge = UTMOS22()

    rows = []
    short_set = {c["id"] for c in short_cases}
    for case in all_cases:
        uid = case["id"]
        text = case["text"]
        seed = seed_for(uid)
        phones, spans, base, subharm = base_control(text, seed)

        base_wav = render(base, seed, subharm)
        b2b_env = b2b.predict_utterance_log_envs(
            phones, spans, base.f0_hz, base.voiced, bundle, ref_f0=ref_f0
        )["b2b_ridge10_high_resid"]
        b2b_ctrl = base.copy()
        b2b_ctrl.log_env = b2b_env
        b2b_wav = render(b2b_ctrl, seed, subharm)

        mel_ref = mel_frames(visible_wave(decode(speech_file(uid))), SR)
        scores_u = {}
        scores_m = {}
        shas = {}
        for mode, wav in (("baseline", base_wav), ("b2b_high_resid", b2b_wav)):
            dst = _wav_path(out, uid, mode)
            save_wave(dst, wav)
            shas[mode] = file_sha(dst)
            val = float(judge(dst, {"ref": None, "group": "b2b_gate20"}))
            lsd = float(pcm_distance(mel_ref, dst))
            if not (np.isfinite(val) and np.isfinite(lsd)):
                raise ValueError(f"Non-finite metric for {uid}/{mode}")
            scores_u[mode] = val
            scores_m[mode] = lsd

        rows.append({
            "id": uid,
            "stratum": "short" if uid in short_set else "long",
            "text": text,
            "utmos22": scores_u,
            "mel_lsd_db": scores_m,
            "wav_sha256": shas,
        })
        log(
            f"{uid} ({'S' if uid in short_set else 'L'}): "
            f"base={scores_u['baseline']:.3f} b2b={scores_u['b2b_high_resid']:.3f} "
            f"(Δ={scores_u['b2b_high_resid'] - scores_u['baseline']:+.3f})"
        )

    b_u = np.array([r["utmos22"]["baseline"] for r in rows])
    t_u = np.array([r["utmos22"]["b2b_high_resid"] for r in rows])
    b_m = np.array([r["mel_lsd_db"]["baseline"] for r in rows])
    t_m = np.array([r["mel_lsd_db"]["b2b_high_resid"] for r in rows])
    u_wins = int(np.sum(t_u > b_u))

    summary = {
        "n_cases": len(rows),
        "baseline_utmos22_mean": float(np.mean(b_u)),
        "baseline_utmos22_sd": float(np.std(b_u, ddof=1)),
        "b2b_high_resid_utmos22_mean": float(np.mean(t_u)),
        "b2b_high_resid_utmos22_sd": float(np.std(t_u, ddof=1)),
        "utmos22_delta_mean": float(np.mean(t_u - b_u)),
        "utmos22_wins": u_wins,
        "baseline_mel_lsd_mean": float(np.mean(b_m)),
        "b2b_high_resid_mel_lsd_mean": float(np.mean(t_m)),
    }

    payload = {
        "schema": "b2b-gate20-run-v1",
        "created": datetime.now(timezone.utc).isoformat(),
        "summary": summary,
        "rows": rows,
    }
    write_json(out / "result.json", payload)

    lines = [
        "| Mode (20 Unseen Held-Out) | UTMOS22 Mean (SD) | Δ vs Baseline | UTMOS22 Sentence Wins | Mel-LSD ↓ |",
        "|---|---:|---:|---:|---:|",
        f"| b2b_high_resid | {summary['b2b_high_resid_utmos22_mean']:.3f} ({summary['b2b_high_resid_utmos22_sd']:.3f}) | "
        f"{summary['utmos22_delta_mean']:+.3f} | {u_wins}/{len(rows)} | {summary['b2b_high_resid_mel_lsd_mean']:.3f} |",
        f"| baseline | {summary['baseline_utmos22_mean']:.3f} ({summary['baseline_utmos22_sd']:.3f}) | "
        f"+0.000 | — | {summary['baseline_mel_lsd_mean']:.3f} |",
    ]
    text_md = "\n".join(lines)
    (out / "result.md").write_text(text_md + "\n", encoding="utf-8")
    log("\n" + text_md)
    return payload


def build_pairs_from_cases(
    short_ids: list[str], long_ids: list[str], seed: int = SEED
) -> tuple[list[dict], dict]:
    """Build 20 main pairs (10 short + 10 long) + 4 swapped repeats strictly after originals."""
    if len(short_ids) != 10 or len(long_ids) != 10:
        raise ValueError("Formal gate expects 10 short and 10 long IDs")
    rng = np.random.default_rng(seed)

    pairs: list[dict] = []
    for stratum, uids in (("short", short_ids), ("long", long_ids)):
        sides = np.array([True] * 5 + [False] * 5, dtype=bool)
        rng.shuffle(sides)
        for uid, left_is_a in zip(uids, sides):
            t_key, b_key = f"{uid}/b2b_high_resid", f"{uid}/baseline"
            pairs.append({
                "group": "gate_b2b_high_resid",
                "case": uid,
                "a": t_key,
                "b": b_key,
                "target": t_key,
                "target_mode": "b2b_high_resid",
                "base_mode": "baseline",
                "stratum": stratum,
                "left_is_a": bool(left_is_a),
            })

    for i, p in enumerate(pairs):
        p["id"] = f"p{i:02d}"

    main = [pairs[i] for i in rng.permutation(len(pairs))]

    chosen_ids: set[str] = set()
    repeats: list[dict] = []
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


def spec(out: Path = OUT, split_path: Path = SPLIT_PATH) -> dict:
    short_cases, long_cases = _heldout_cases(split_path)
    short_ids = [c["id"] for c in short_cases]
    long_ids = [c["id"] for c in long_cases]
    pairs, meta = build_pairs_from_cases(short_ids, long_ids, seed=SEED)

    audio_paths: dict[str, Path] = {}
    for p in pairs:
        for key in (p["a"], p["b"]):
            if key in audio_paths:
                continue
            uid, mode = key.split("/", 1)
            wav = _wav_path(out, uid, mode)
            if not wav.is_file():
                raise FileNotFoundError(f"Missing audio for {key}: {wav}")
            audio_paths[key] = wav

    keys = sorted(audio_paths)
    rng = np.random.default_rng(SEED + 1)
    audio_ids = {k: f"a{i:03d}" for i, k in zip(rng.permutation(len(keys)), keys)}

    presented = []
    for p in pairs:
        left, right = (p["a"], p["b"]) if p["left_is_a"] else (p["b"], p["a"])
        presented.append({
            **p,
            "left": left,
            "right": right,
            "left_audio": audio_ids[left],
            "right_audio": audio_ids[right],
        })

    audio_map = {
        aid: (audio_paths[k].relative_to(EXP_DIR).as_posix() if audio_paths[k].is_relative_to(EXP_DIR) else audio_paths[k].as_posix())
        for k, aid in audio_ids.items()
    }
    payload = {
        "schema": "b2b-gate20-listen-v1",
        "seed": SEED,
        "meta": meta,
        "pairs": presented,
        "audio": audio_map,
    }
    payload["fingerprint"] = v1.file_fingerprint(payload)
    return payload


def page(out: Path, html_path: Path, split_path: Path = SPLIT_PATH):
    payload = spec(out, split_path=split_path)
    write_json(out / "listen_spec.json", payload)
    audio = {}
    for aid, rel in payload["audio"].items():
        p = Path(rel)
        wav_path = p if p.is_absolute() else (EXP_DIR / p)
        audio[aid] = "data:audio/wav;base64," + base64.b64encode(wav_path.read_bytes()).decode("ascii")
    pairs = [[p["id"], p["left_audio"], p["right_audio"]] for p in payload["pairs"]]
    html = (
        B2B_GATE_PAGE.replace("__N__", str(len(pairs)))
        .replace("__FP__", payload["fingerprint"])
        .replace("__PAIRS__", json.dumps(pairs))
        .replace("__AUDIO__", json.dumps(audio))
    )
    html_path = Path(html_path)
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(html, encoding="utf-8")
    print(
        f"Wrote {html_path} ({html_path.stat().st_size / 1e6:.1f} MB, {len(pairs)} pairs, "
        f"{len(audio)} clips, fingerprint {payload['fingerprint']})",
        flush=True,
    )


def import_answers(out: Path, answers_path: Path):
    payload = read_json(out / "listen_spec.json")
    if payload["fingerprint"] != v1.file_fingerprint(payload):
        raise ValueError("Listening spec fingerprint is invalid")
    answers = json.loads(Path(answers_path).read_text(encoding="utf-8"))
    if answers.get("schema") != "b2b-gate20-answers-v1" or answers.get("fingerprint") != payload["fingerprint"]:
        raise ValueError("Answer file belongs to a different listening page")
    rows = []
    for p in payload["pairs"]:
        a = answers["answers"].get(p["id"])
        if a is None:
            raise ValueError(f"Unanswered pair {p['id']}")
        preferred = p["left"] if a["choice"] == "left" else p["right"]
        rows.append({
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
        })
    result = {
        "schema": "b2b-gate20-human-v1",
        "fingerprint": payload["fingerprint"],
        "answers_sha256": file_sha(answers_path),
        "started": answers["started"],
        "finished": answers["finished"],
        "imported": datetime.now(timezone.utc).isoformat(),
        "rows": rows,
    }
    write_json(out / "human.json", result)
    print(f"Imported {len(rows)} answers", flush=True)
    return result


def report(out: Path = OUT):
    human = read_json(out / "human.json")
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

    strata = {}
    for st in ("short", "long"):
        st_rows = [r for r in orig_list if r["stratum"] == st]
        sw = sum(r["preferred"] == r["target"] for r in st_rows)
        strata[st] = {"wins": sw, "n": len(st_rows), "rate": sw / len(st_rows) if st_rows else None}

    run_path = out / "result.json"
    utmos_delta = None
    if run_path.is_file():
        run_data = read_json(run_path)
        utmos_delta = float(run_data["summary"]["utmos22_delta_mean"])

    payload = {
        "schema": "b2b-gate20-report-v1",
        "created": datetime.now(timezone.utc).isoformat(),
        "listener": {
            "pairs": n,
            "repeats": len(repeats),
            "consistent_repeats": consistent_repeats,
            "inconsistent": inconsistent,
            "median_ms": float(np.median([r["ms"] for r in rows])),
        },
        "gate": {
            "target_mode": "b2b_high_resid",
            "base_mode": "baseline",
            "wins": wins,
            "n": n,
            "rate": wins / n if n else None,
            "wilson95": [lo, hi],
            "p_one_sided": p_val,
            "threshold": GATE_THRESHOLD,
            "min_consistent_repeats": MIN_CONSISTENT_REPEATS,
            "verdict": verdict,
            "utmos22_mean_delta": utmos_delta,
            "strata": strata,
        },
    }
    write_json(out / "report.json", payload)

    u_str = f"{utmos_delta:+.3f}" if utmos_delta is not None else "—"
    lines = [
        f"Listener: {consistent_repeats}/{len(repeats)} repeats consistent; median {payload['listener']['median_ms'] / 1000:.1f} s/pair.",
        f"Verdict: **{verdict}** (`{wins}/{n}` = {wins / n:.0%} [{lo:.0%}, {hi:.0%}], p = {p_val:.4f}, UTMOS22 Δ = {u_str})",
        f"- Short: `{strata['short']['wins']}/{strata['short']['n']}`, Long: `{strata['long']['wins']}/{strata['long']['n']}`",
    ]
    text = "\n".join(lines)
    (out / "report.md").write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("run", "listen", "import", "report"))
    parser.add_argument("answers", nargs="?", type=Path)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--split", type=Path, default=SPLIT_PATH)
    parser.add_argument("--html", type=Path)
    args = parser.parse_args()
    if args.action == "run":
        run(args.out, split_path=args.split)
    elif args.action == "listen":
        if args.html is None:
            parser.error("listen requires --html")
        page(args.out, args.html, split_path=args.split)
    elif args.action == "import":
        if args.answers is None:
            parser.error("import requires the exported answers path")
        import_answers(args.out, args.answers)
    else:
        report(args.out)


if __name__ == "__main__":
    main()
