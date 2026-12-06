"""B2a Source-Factor 28-Pair Blind Listening Test: decompose R2's 4/4 ``full_source`` win
into F0-only, voicing-only, and BAP6-only across all 8 probe sentences (reusing B1 & R2 WAVs).

Commands:
    listen --html PATH     build a 28-pair (24 main + 4 strictly-after-original swapped repeats) HTML page
    import ANSWERS.json    import exported b2a_source_answers.json into human.json
    report                 summarize blind A/B wins, Wilson CIs, binomial p-values, and UTMOS22 deltas
"""

from __future__ import annotations

import argparse
import base64
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np

from exp_20_pybot_larynx import EXP_DIR

from . import b1_control_localize as b1
from .m15_lj_data import read_json, write_json
from .ruler_r1_data import SAMPLES, file_sha
from .ruler_r1_stats import wilson
from .ruler_r2_diag import _factor_cases, _factor_wav_path, one_sided_binomial_p
from . import v1_vocoder_audit as v1

B1_OUT = b1.OUT
OUT = SAMPLES / "b2a_source_listen"
SEED = 202612067

CONTRASTS = (
    ("src_f0_vs_clock", "src_f0_only", "clock"),
    ("src_voicing_vs_clock", "src_voicing_only", "clock"),
    ("src_bap_vs_clock", "full_bap", "clock"),
)
REPEAT_GROUPS = (
    "src_f0_vs_clock",
    "src_voicing_vs_clock",
    "src_bap_vs_clock",
    "src_f0_vs_clock",
)

B2A_PAGE = (
    v1.PAGE.replace("PyBotTTS V1 声码器与 C0 上限盲听", "PyBotTTS B2a 声源三因子拆解盲听")
    .replace('"v1-vocoder-"', '"b2a-source-"')
    .replace('"v1-vocoder-answers-v1"', '"b2a-source-answers-v1"')
    .replace('"v1_vocoder_answers.json"', '"b2a_source_answers.json"')
)


def _wav_path(b1_out: Path, uid: str, mode: str) -> Path:
    if mode in ("clock", "full_bap"):
        return _factor_wav_path(uid, mode)
    return b1_out / "wavs" / uid / f"{mode}.wav"


def build_pairs_from_cases(
    factor_short: list[str], factor_long: list[str], seed: int = SEED
) -> tuple[list[dict], dict]:
    """Build 24 main pairs (8 x 3 contrasts) + 4 swapped repeats strictly after their originals."""
    if len(factor_short) != 4 or len(factor_long) != 4:
        raise ValueError("B2a Source Listen expects 4 short and 4 long IDs")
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

    if len(pairs) != 24:
        raise ValueError(f"Expected 24 main pairs, got {len(pairs)}")
    for i, p in enumerate(pairs):
        p["id"] = f"p{i:02d}"

    main = [pairs[i] for i in rng.permutation(len(pairs))]

    chosen_ids: set[str] = set()
    repeats: list[dict] = []
    for i, group in enumerate(REPEAT_GROUPS):
        front_pool = [p for p in main[:12] if p["group"] == group and p["id"] not in chosen_ids]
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
        min_ins = min(len(combined), max(16, orig_idx + 4))
        ins_idx = int(rng.integers(min_ins, len(combined) + 1))
        combined.insert(ins_idx, r)
        pos_by_id = {p["id"]: idx for idx, p in enumerate(combined)}

    for r in repeats:
        idx_r = pos_by_id[r["id"]]
        idx_orig = pos_by_id[r["repeat_of"]]
        assert idx_r >= idx_orig + 4, f"Repeat {r['id']} at {idx_r} must follow {r['repeat_of']} at {idx_orig} by >= 4"

    return combined, {"short": list(factor_short), "long": list(factor_long)}


def spec(out: Path = OUT, b1_out: Path = B1_OUT) -> dict:
    short, long = _factor_cases()
    pairs, meta = build_pairs_from_cases(short, long, seed=SEED)
    audio_paths: dict[str, Path] = {}
    for p in pairs:
        for key in (p["a"], p["b"]):
            if key in audio_paths:
                continue
            uid, mode = key.split("/", 1)
            wav = _wav_path(b1_out, uid, mode)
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
        "schema": "b2a-source-listen-v1",
        "seed": SEED,
        "meta": meta,
        "pairs": presented,
        "audio": audio_map,
    }
    payload["fingerprint"] = v1.file_fingerprint(payload)
    return payload


def page(out: Path, html_path: Path, b1_out: Path = B1_OUT):
    payload = spec(out, b1_out=b1_out)
    write_json(out / "listen_spec.json", payload)
    audio = {}
    for aid, rel in payload["audio"].items():
        p = Path(rel)
        wav_path = p if p.is_absolute() else (EXP_DIR / p)
        audio[aid] = "data:audio/wav;base64," + base64.b64encode(wav_path.read_bytes()).decode("ascii")
    pairs = [[p["id"], p["left_audio"], p["right_audio"]] for p in payload["pairs"]]
    html = (
        B2A_PAGE.replace("__N__", str(len(pairs)))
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
    if answers.get("schema") != "b2a-source-answers-v1" or answers.get("fingerprint") != payload["fingerprint"]:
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
        "schema": "b2a-source-human-v1",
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


def report(out: Path = OUT, b1_out: Path = B1_OUT):
    human = read_json(out / "human.json")
    rows = human["rows"]
    originals = {r["id"]: r for r in rows if not r["repeat_of"]}
    repeats = [r for r in rows if r["repeat_of"]]
    inconsistent = [
        {"repeat_id": r["id"], "original_id": r["repeat_of"], "group": r["group"], "case": r["case"]}
        for r in repeats
        if originals[r["repeat_of"]]["preferred"] != r["preferred"]
    ]

    audit_path = b1_out / "result.json"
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
        "schema": "b2a-source-report-v1",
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
    parser.add_argument("action", choices=("listen", "import", "report"))
    parser.add_argument("answers", nargs="?", type=Path)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--b1-out", type=Path, default=B1_OUT)
    parser.add_argument("--html", type=Path)
    args = parser.parse_args()
    if args.action == "listen":
        if args.html is None:
            parser.error("listen requires --html")
        page(args.out, args.html, b1_out=args.b1_out)
    elif args.action == "import":
        if args.answers is None:
            parser.error("import requires the exported answers path")
        import_answers(args.out, args.answers)
    else:
        report(args.out, b1_out=args.b1_out)


if __name__ == "__main__":
    main()
