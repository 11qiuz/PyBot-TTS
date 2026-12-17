"""Development diagnostics for the optional Mandarin Clone planner.

The human annotations are scored after planning. They are never passed into
the planner. The independent voice check synthesizes text with four DEV-only
enrollments. There is no neural scoring or access to held-out recordings.
"""

from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np
from ..zh_p9_trajectory import _neighbors, controls
from ..zh_p9_trajectory_audit import dev_texts
from ..zh_p9_trajectory_cadence import Cadence
from ..zh_p9_trajectory_index import ROOT
from ..zh_p9_trajectory_voice import _DEFAULT
from .voice import Planner, Clone
from .motion import relieve
from .phrasing import characters

DEVELOPMENT = ("welt", "ssb0073", "ssb0005", "sparkle")
DIR = ROOT / "phrasing" / "checks"


def boundary_summary(totals):
    return {
        key: dict(
            **{field: int(v[field]) for field in ("predicted", "observed", "matched")},
            f1=round(2 * v["matched"] / max(v["predicted"] + v["observed"], 1), 5),
        )
        for key, v in totals.items()
    }


def compare(totals, units, ref):
    for i, (u, r) in enumerate(zip(units[:-1], ref[:-1], strict=True)):
        if u["punct_after"]:
            continue
        for name, p, q in (
            ("word", u["prosodic_break"] >= 1, r.prosodic_break >= 1),
            ("phrase", u["prosodic_break"] >= 2, r.prosodic_break >= 2),
            ("pause", u["pause_after_ms"] >= 35, r.pause_after_ms >= 35),
        ):
            totals[name].update(predicted=int(p), observed=int(q), matched=int(p and q))


def transitions(voice, utt, details):
    spans = utt.spans
    t = voice.tokens
    for i, w in enumerate(utt.units):
        details["units"] += 1
        join = w.get("join")
        if "onset_from" in w:
            details["rare_phone_fallback"] += 1
        if join and join.head != join.tail:
            assert t["final"][join.head] == t["final"][join.tail] == w["final"]
            details["inside_rime"] += 1
        if i + 1 == len(spans) or w["pause_after_ms"] >= 35:
            continue
        details["boundaries"] += 1
        left = t[join.tail if join else utt.path[i]]
        right = t[utt.path[i + 1]]
        ok = bool(_neighbors(left, right) and left["pause"] < 35 and "onset_from" not in utt.units[i + 1])
        details["contiguous"] += int(ok)
        if join and ok:
            ahead = utt.units[i + 1]
            if (
                left["final"] == w["final"]
                and right["onset"] == ahead["onset"]
                and right["final"] == ahead["final"]
            ):
                details["continuous_rime_onset_rime"] += 1
        if join and (join.kind == "cont") != ok:
            raise AssertionError("Incorrect link attribution")


def describe(values):
    x = np.asarray(values, dtype=float)
    return dict(n=len(x), mean=round(float(x.mean()), 4), sd=round(float(x.std()), 4))


def audit(planner):
    from exp_20_pybot_larynx.acoustics.knowledge import load_v15_index_cached

    index = load_v15_index_cached()
    totals = {k: defaultdict(Counter) for k in ("phase4", "candidate")}
    paths = {k: Counter() for k in totals}
    values = {k: defaultdict(list) for k in (*totals, "reference")}
    excluded = []
    rows = dev_texts()
    for i, (uid, text) in enumerate(rows):
        a = controls(planner.voice, text, _DEFAULT, cadence=Cadence(1.0, 1.0))
        b = planner.prepare(text)
        relieve(b.control, b, planner.arcs)
        out = dict(phase4=a, candidate=b)
        for name, u in out.items():
            transitions(planner.voice, u, paths[name])
        n = index["train_utt_metas"][uid]["n_syllables"]
        labels = [
            index["tokens"][index["by_utt_syl"][(uid, j)]]
            for j in range(n)
            if (uid, j) in index["by_utt_syl"]
        ]
        if len(labels) != n or any(
            characters(u.units) != "".join(x.hanzi for x in labels) for u in out.values()
        ):
            excluded.append(uid)
            continue
        for name, u in out.items():
            compare(totals[name], u.units, labels)
            lengths = [5 * (end - start) for start, _, end in u.spans]
            values[name]["duration_ms"].extend(lengths)
            values[name]["absolute_duration_error_ms"].extend(
                abs(x - 5 * (r.end_fr - r.start_fr)) for x, r in zip(lengths, labels)
            )
            values[name]["tone_disagreement"].extend(w["tone"] != r.tone for w, r in zip(u.units, labels))
            values[name]["rime_voiced_fraction"].extend(
                u.control.voiced[split:end].mean() for _, split, end in u.spans
            )
        values["reference"]["duration_ms"].extend(5 * (r.end_fr - r.start_fr) for r in labels)
        if i % 10 == 0:
            print(uid, flush=True)
    return dict(
        dev=len(rows),
        matched=len(rows) - len(excluded),
        unaligned=excluded,
        train=planner.provenance,
        paths=paths,
        boundaries={k: boundary_summary(v) for k, v in totals.items()},
        units={name: {key: describe(vals) for key, vals in data.items()} for name, data in values.items()},
    )


def voice_check(planner, outdir, *, factory=Clone):
    from ..zh_p9_trajectory_eval import corpus, profile, _speakers, STUDIO_SEED, _write_pcm24
    from exp_20_pybot_larynx import SR

    refs = _speakers("dev")
    result = {}
    for sp in DEVELOPMENT:
        enroll = profile(sp, refs[sp])
        voice = factory(planner, enroll)
        items = {}
        for kind in ("conversation", "dev10"):
            (outdir / kind / sp).mkdir(exist_ok=True, parents=True)
            for i, (uid, text) in enumerate(corpus(kind)):
                y = voice.synthesize(text, seed=STUDIO_SEED + i)
                if not np.isfinite(y).all() or not len(y) or np.max(np.abs(y)) < 1.0e-5:
                    raise ValueError(f"Invalid audio for {sp}/{kind}/{uid}")
                dest = outdir / kind / sp / (uid + ".wav")
                if dest.exists():
                    raise FileExistsError(dest)
                _write_pcm24(dest, y)
                items[kind + "/" + uid] = dict(
                    duration=round(len(y) / SR, 4), sha256=hashlib.sha256(dest.read_bytes()).hexdigest()
                )
        result[sp] = dict(enrollment=enroll.digest, items=items)
        print(sp, len(items), flush=True)
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--render", action="store_true", help="Also synthesize 104 DEV clips")
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a new output directory")
    planner = Planner.load()
    args.output.mkdir(parents=True)
    result = audit(planner)
    print(json.dumps(result, ensure_ascii=False), flush=True)
    with (args.output / "audit.json").open("x", encoding="utf8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    if args.render:
        clips = voice_check(planner, args.output)
        with (args.output / "clips.json").open("x", encoding="utf8") as f:
            json.dump(clips, f, ensure_ascii=False, indent=2)
