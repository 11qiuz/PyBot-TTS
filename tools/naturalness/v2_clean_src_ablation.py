"""V2 Clean-Source Synthesis Ablation: isolate the 4 switches bundled inside
``pybot_c0_clean_src`` on PyBot C0 and test clean-source synthesis on Stage 10 ``baseline``.

Commands:
    run                    render 5 new modes x 8 probe sentences (40 WAVs) and score UTMOS22 + Mel-LSD
    listen --html PATH     build a 45-pair (40 main + 5 strictly-after-original repeats) blind A/B HTML page
    import ANSWERS.json    import exported v2_clean_src_answers.json into human.json
    report                 summarize blind A/B wins, Wilson CIs, binomial p-values, and UTMOS22 deltas
"""

from __future__ import annotations

import argparse
import base64
from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path

import numpy as np

from exp_20_pybot_larynx import EXP_DIR, REPO_ROOT, SR
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames
from exp_20_pybot_larynx.clone.probe_paired_timbre import visible_wave
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2

from .m14_probe import seed_for
from .m14_ruler import decode
from .m15_lj import analyze, save_wave, speech_file
from .m15_lj_data import read_json, write_json
from .m15_lj_model import base_control
from .m16_study import pcm_distance
from .ruler_r1_data import SAMPLES, file_sha
from .ruler_r1_stats import wilson
from .ruler_r2_diag import _factor_cases, _factor_wav_path, one_sided_binomial_p
from . import v1_vocoder_audit as v1

V1_OUT = v1.OUT
OUT = SAMPLES / "v2_clean_src_ablation"
SEED = 202612066
CACHE = REPO_ROOT.parent / ".cache"

NEW_MODES = (
    "c0_no_lf",
    "c0_no_disp",
    "c0_no_apmod",
    "c0_no_jitshim",
    "stage10_clean_src",
)
ANCHOR_MODES = ("pybot_c0_clean_src", "pybot_c0", "baseline")

CONTRASTS = (
    ("c0_no_lf_vs_c0", "c0_no_lf", "pybot_c0"),
    ("c0_no_disp_vs_c0", "c0_no_disp", "pybot_c0"),
    ("c0_no_apmod_vs_c0", "c0_no_apmod", "pybot_c0"),
    ("c0_no_jitshim_vs_c0", "c0_no_jitshim", "pybot_c0"),
    ("stage10_clean_vs_base", "stage10_clean_src", "baseline"),
)
REPEAT_GROUPS = tuple(c[0] for c in CONTRASTS)

V2_PAGE = (
    v1.PAGE.replace("PyBotTTS V1 声码器与 C0 上限盲听", "PyBotTTS V2 清洁声源消融盲听")
    .replace('"v1-vocoder-"', '"v2-clean-src-"')
    .replace('"v1-vocoder-answers-v1"', '"v2-clean-src-answers-v1"')
    .replace('"v1_vocoder_answers.json"', '"v2_clean_src_answers.json"')
)


def _wav_path(out: Path, uid: str, mode: str, v1_out: Path = V1_OUT) -> Path:
    if mode in ANCHOR_MODES:
        return v1._wav_path(v1_out, uid, mode)
    return out / "wavs" / uid / f"{mode}.wav"


def run(out: Path = OUT, v1_out: Path = V1_OUT, log=print):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("TORCH_HOME", str(CACHE / "ruler_r1/torch"))

    from .ruler_r1_judges import UTMOS22

    v1_rows = {r["id"]: r for r in read_json(v1_out / "result.json")["rows"]}
    ref_rows = {
        r["id"]: r
        for r in read_json(SAMPLES / "m17_vowel_trajectory/reference_control/result.json")["rows"]
    }
    short, long = _factor_cases()
    cases = short + long

    judge = UTMOS22()
    rows = []
    for uid in cases:
        text = ref_rows[uid]["text"]
        seed = seed_for(uid)
        original = decode(speech_file(uid))
        ref = analyze(original)

        ref_no_js = ref.copy()
        ref_no_js.jitter_frac = np.zeros(len(ref.voiced), dtype=np.float64)
        ref_no_js.shimmer_frac = np.zeros(len(ref.voiced), dtype=np.float64)

        _, _, base_ctrl, _ = base_control(text, seed)
        base_clean = base_ctrl.copy()
        base_clean.jitter_frac = np.zeros(len(base_ctrl.voiced), dtype=np.float64)
        base_clean.shimmer_frac = np.zeros(len(base_ctrl.voiced), dtype=np.float64)

        waves = {
            "c0_no_lf": synthesize_larynx_v2(ref, seed=seed, glottal_mode="zero_phase"),
            "c0_no_disp": synthesize_larynx_v2(ref, seed=seed, phase_dispersion=False),
            "c0_no_apmod": synthesize_larynx_v2(ref, seed=seed, ap_glottal_mod=0.0),
            "c0_no_jitshim": synthesize_larynx_v2(ref_no_js, seed=seed),
            "stage10_clean_src": synthesize_larynx_v2(
                base_clean,
                seed=seed,
                glottal_mode="zero_phase",
                phase_dispersion=False,
                ap_glottal_mod=0.0,
                subharm_strength=0.0,
            ),
        }

        mel_ref = mel_frames(visible_wave(decode(_factor_wav_path(uid, "human"))), SR)
        utmos_scores = {m: float(v1_rows[uid]["utmos22"][m]) for m in ANCHOR_MODES}
        mel_scores = {m: float(v1_rows[uid]["mel_lsd_db"][m]) for m in ANCHOR_MODES}

        folder = out / "wavs" / uid
        wav_shas = {}
        for mode, w in waves.items():
            dst = folder / f"{mode}.wav"
            save_wave(dst, w)
            wav_shas[mode] = file_sha(dst)
            val = float(judge(dst, {"ref": None, "group": "v2_clean_src"}))
            if not np.isfinite(val):
                raise ValueError(f"Non-finite UTMOS22 score for {uid}/{mode}")
            lsd = float(pcm_distance(mel_ref, dst))
            if not np.isfinite(lsd):
                raise ValueError(f"Non-finite Mel-LSD for {uid}/{mode}")
            utmos_scores[mode] = val
            mel_scores[mode] = lsd

        rows.append({
            "id": uid,
            "stratum": "short" if uid in short else "long",
            "utmos22": utmos_scores,
            "mel_lsd_db": mel_scores,
            "wav_sha256": wav_shas,
        })
        log(
            f"{uid}: pb_c0={utmos_scores['pybot_c0']:.3f} clean={utmos_scores['pybot_c0_clean_src']:.3f} | "
            f"no_lf={utmos_scores['c0_no_lf']:.3f} no_disp={utmos_scores['c0_no_disp']:.3f} "
            f"no_apmod={utmos_scores['c0_no_apmod']:.3f} no_js={utmos_scores['c0_no_jitshim']:.3f} | "
            f"s10_base={utmos_scores['baseline']:.3f} s10_clean={utmos_scores['stage10_clean_src']:.3f}"
        )

    pb_c0_mean = float(np.mean([r["utmos22"]["pybot_c0"] for r in rows]))
    summary = []
    for mode in (*ANCHOR_MODES, *NEW_MODES):
        u_vals = [r["utmos22"][mode] for r in rows]
        m_vals = [r["mel_lsd_db"][mode] for r in rows]
        u_mean = float(np.mean(u_vals))
        summary.append({
            "mode": mode,
            "utmos22_mean": u_mean,
            "utmos22_sd": float(np.std(u_vals, ddof=1)),
            "delta_vs_pybot_c0": u_mean - pb_c0_mean,
            "mel_lsd_mean": float(np.mean(m_vals)),
        })
    summary.sort(key=lambda s: s["utmos22_mean"], reverse=True)

    by_m = {s["mode"]: s for s in summary}
    stage10_delta = by_m["stage10_clean_src"]["utmos22_mean"] - by_m["baseline"]["utmos22_mean"]
    meta_summary = {
        "pybot_c0_mean": pb_c0_mean,
        "stage10_clean_minus_baseline": stage10_delta,
    }

    payload = {
        "schema": "v2-clean-src-audit-v1",
        "created": datetime.now(timezone.utc).isoformat(),
        "meta_summary": meta_summary,
        "summary": summary,
        "rows": rows,
    }
    write_json(out / "result.json", payload)

    lines = [
        "| Mode | UTMOS22 Mean (SD) | Δ vs PyBot C0 | Mel-LSD ↓ |",
        "|---|---:|---:|---:|",
    ]
    for s in summary:
        lines.append(
            f"| {s['mode']} | {s['utmos22_mean']:.3f} ({s['utmos22_sd']:.3f}) | "
            f"{s['delta_vs_pybot_c0']:+.3f} | {s['mel_lsd_mean']:.3f} |"
        )
    lines.append("")
    lines.append(f"- Text-only Stage 10 clean source (`stage10_clean_src - baseline`): **{stage10_delta:+.3f}**")
    text_md = "\n".join(lines)
    (out / "result.md").write_text(text_md + "\n", encoding="utf-8")
    log("\n" + text_md)
    return payload


def build_pairs_from_cases(
    factor_short: list[str], factor_long: list[str], seed: int = SEED
) -> tuple[list[dict], dict]:
    """Build 40 main pairs (8 x 5 contrasts) + 5 swapped repeats strictly after their originals."""
    if len(factor_short) != 4 or len(factor_long) != 4:
        raise ValueError("V2 Clean-Source Ablation expects 4 short and 4 long IDs")
    rng = np.random.default_rng(seed)
    cases = list(factor_short) + list(factor_long)
    short_set = set(factor_short)

    pairs: list[dict] = []
    for group, target_mode, base_mode in CONTRASTS:
        sides = np.array([True] * 4 + [False] * 4, dtype=bool)
        rng.shuffle(sides)
        for uid, left_is_a in zip(cases, sides):
            t_key, b_key = f"{uid}/{target_mode}", f"{uid}/{base_mode}"
            pairs.append({
                "group": group,
                "case": uid,
                "a": t_key,
                "b": b_key,
                "target": t_key,
                "target_mode": target_mode,
                "base_mode": base_mode,
                "stratum": "short" if uid in short_set else "long",
                "left_is_a": bool(left_is_a),
            })

    if len(pairs) != 40:
        raise ValueError(f"Expected 40 main pairs, got {len(pairs)}")
    for i, p in enumerate(pairs):
        p["id"] = f"p{i:02d}"

    main = [pairs[i] for i in rng.permutation(len(pairs))]

    chosen_ids: set[str] = set()
    repeats: list[dict] = []
    for i, group in enumerate(REPEAT_GROUPS):
        front_pool = [p for p in main[:20] if p["group"] == group and p["id"] not in chosen_ids]
        if front_pool:
            src = front_pool[int(rng.integers(len(front_pool)))]
        else:
            fallback = [p for p in main if p["group"] == group and p["id"] not in chosen_ids]
            if not fallback:
                raise ValueError(f"No available repeat candidate for group {group}")
            src = fallback[0]
        chosen_ids.add(src["id"])
        r = dict(src)
        r["id"] = f"r{i}"
        r["repeat_of"] = src["id"]
        r["left_is_a"] = not src["left_is_a"]
        repeats.append(r)

    combined = list(main)
    pos_by_id = {p["id"]: idx for idx, p in enumerate(combined)}
    for r in repeats:
        orig_idx = pos_by_id[r["repeat_of"]]
        min_ins = min(len(combined), max(24, orig_idx + 6))
        ins_idx = int(rng.integers(min_ins, len(combined) + 1))
        combined.insert(ins_idx, r)
        pos_by_id = {p["id"]: idx for idx, p in enumerate(combined)}

    for r in repeats:
        idx_r = pos_by_id[r["id"]]
        idx_orig = pos_by_id[r["repeat_of"]]
        assert idx_r >= idx_orig + 6, f"Repeat {r['id']} at {idx_r} must follow {r['repeat_of']} at {idx_orig} by >= 6"

    return combined, {"short": list(factor_short), "long": list(factor_long)}


def spec(out: Path = OUT, v1_out: Path = V1_OUT) -> dict:
    short, long = _factor_cases()
    pairs, meta = build_pairs_from_cases(short, long, seed=SEED)
    audio_paths: dict[str, Path] = {}
    for p in pairs:
        for key in (p["a"], p["b"]):
            if key in audio_paths:
                continue
            uid, mode = key.split("/", 1)
            wav = _wav_path(out, uid, mode, v1_out=v1_out)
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

    audio_map = {}
    for k, aid in audio_ids.items():
        wav = audio_paths[k]
        audio_map[aid] = wav.relative_to(EXP_DIR).as_posix() if wav.is_relative_to(EXP_DIR) else wav.as_posix()

    payload = {
        "schema": "v2-clean-src-listen-v1",
        "seed": SEED,
        "meta": meta,
        "pairs": presented,
        "audio": audio_map,
    }
    payload["fingerprint"] = v1.file_fingerprint(payload)
    return payload


def page(out: Path, html_path: Path, v1_out: Path = V1_OUT):
    payload = spec(out, v1_out=v1_out)
    write_json(out / "listen_spec.json", payload)
    audio = {}
    for aid, rel in payload["audio"].items():
        p = Path(rel)
        wav_path = p if p.is_absolute() else (EXP_DIR / p)
        audio[aid] = "data:audio/wav;base64," + base64.b64encode(wav_path.read_bytes()).decode("ascii")
    pairs = [[p["id"], p["left_audio"], p["right_audio"]] for p in payload["pairs"]]
    html = (
        V2_PAGE.replace("__N__", str(len(pairs)))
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
    if answers.get("schema") != "v2-clean-src-answers-v1" or answers.get("fingerprint") != payload["fingerprint"]:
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
        "schema": "v2-clean-src-human-v1",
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
        {"repeat_id": r["id"], "original_id": r["repeat_of"], "group": r["group"], "case": r["case"]}
        for r in repeats
        if originals[r["repeat_of"]]["preferred"] != r["preferred"]
    ]

    audit_path = out / "result.json"
    audit = read_json(audit_path) if audit_path.is_file() else None
    utmos_by_case = {r["id"]: r["utmos22"] for r in audit["rows"]} if audit else {}

    by_group = defaultdict(list)
    for r in originals.values():
        by_group[r["group"]].append(r)

    groups = {}
    for group, target_mode, base_mode in CONTRASTS:
        g_rows = by_group.get(group, [])
        n = len(g_rows)
        wins = sum(r["preferred"] == r["target"] for r in g_rows)
        lo, hi = wilson(wins, n)
        entry = {
            "target_mode": target_mode,
            "base_mode": base_mode,
            "wins": wins,
            "n": n,
            "rate": wins / n if n else None,
            "wilson95": [lo, hi],
            "p_one_sided": one_sided_binomial_p(wins, n),
        }
        if utmos_by_case and g_rows:
            deltas = [utmos_by_case[r["case"]][target_mode] - utmos_by_case[r["case"]][base_mode] for r in g_rows]
            entry["utmos22_mean_delta"] = float(np.mean(deltas))
        groups[group] = entry

    payload = {
        "schema": "v2-clean-src-report-v1",
        "created": datetime.now(timezone.utc).isoformat(),
        "listener": {
            "pairs": len(originals),
            "repeats": len(repeats),
            "consistent_repeats": len(repeats) - len(inconsistent),
            "inconsistent": inconsistent,
            "median_ms": float(np.median([r["ms"] for r in rows])),
        },
        "groups": groups,
    }
    write_json(out / "report.json", payload)

    lines = [
        f"Listener: {payload['listener']['consistent_repeats']}/{payload['listener']['repeats']} repeats consistent; "
        f"median {payload['listener']['median_ms'] / 1000:.1f} s/pair.",
        "",
        "| Contrast (Target vs Base) | Wins / N | Rate [Wilson 95%] | One-sided p | UTMOS22 Δ |",
        "|---|---:|---:|---:|---:|",
    ]
    for group, s in groups.items():
        lo, hi = s["wilson95"]
        u = f"{s['utmos22_mean_delta']:+.3f}" if "utmos22_mean_delta" in s else "—"
        lines.append(
            f"| {group} (`{s['target_mode']}` vs `{s['base_mode']}`) | {s['wins']}/{s['n']} | "
            f"{s['rate']:.0%} [{lo:.0%}, {hi:.0%}] | {s['p_one_sided']:.4f} | {u} |"
        )
    text = "\n".join(lines)
    (out / "report.md").write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("run", "listen", "import", "report"))
    parser.add_argument("answers", nargs="?", type=Path)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--v1-out", type=Path, default=V1_OUT)
    parser.add_argument("--html", type=Path)
    args = parser.parse_args()
    if args.action == "run":
        run(args.out, v1_out=args.v1_out)
    elif args.action == "listen":
        if args.html is None:
            parser.error("listen requires --html")
        page(args.out, args.html, v1_out=args.v1_out)
    elif args.action == "import":
        if args.answers is None:
            parser.error("import requires the exported answers path")
        import_answers(args.out, args.answers)
    else:
        report(args.out)


if __name__ == "__main__":
    main()
