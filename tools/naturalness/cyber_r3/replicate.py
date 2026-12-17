"""Repeat the paired tests on the two other development corpora, with the same real reference."""

from __future__ import annotations

import argparse
from pathlib import Path

from .common import DEFAULT_OUT, SPEAKERS, SR, VERSIONS, check_prompts, load_manifest, read, save, sha

SIZES = {"dev10": 10, "fresh12": 12, "conversation16": 16}


def prompts():
    # Importing the package registers the local trajectory scripts.
    import pybot_cyber_larynx  # noqa: F401
    import exp17_fresh
    from tools.naturalness.zh_p9_trajectory_eval import corpus

    return dict(
        dev10=corpus("dev10"),
        fresh12=[(f"f_{100 + i}", s) for i, s in enumerate(exp17_fresh.fresh())],
        conversation16=corpus("conversation"),
    )


def freeze(scratch, out):
    from .anchors import record_audio
    import soundfile as sf

    mf = {}
    for name, items in prompts().items():
        if name == "dev10":
            continue
        for version in VERSIONS:
            group = f"{name}_{version}"
            folder = (
                scratch / "swarm_verify" / "baselines" / f"cyber_larynx_v{version[-1]}" / "speech" / name
            )
            mf[group] = []
            for sp in SPEAKERS:
                for uid, text in items:
                    path = folder / sp / f"{uid}.wav"
                    y, sr = sf.read(path, dtype="float64")
                    if sr != SR or y.ndim != 1:
                        raise ValueError(f"Unexpected input format {path}")
                    record_audio(out, mf, group, sp, uid, y, text, input_sha256=sha(path))
            check_prompts(mf[group], SIZES[name])
            print(group, len(mf[group]), flush=True)
    save(out / "replication.json", mf)


def groups_for(out, manifests):
    mf = {}
    for file in manifests:
        batch = read(out / file)
        for group, rows in batch.items():
            name, _, arm = group.partition("_")
            if group in mf or name not in SIZES or not arm.isalnum():
                raise ValueError(group)
            check_prompts(rows, SIZES[name])
            for row in rows:
                if not row["uid"].replace("_", "").isalnum():
                    raise ValueError(f"Invalid utterance ID in {group}")
                path = Path("wavs") / group / f"{row['sp']}_{row['uid']}.wav"
                if (
                    len(path.parts) != 3
                    or path.as_posix() != row["wav"]
                    or sha(out / path) != row["sha256"]
                ):
                    raise ValueError(f"Invalid recording {path}")
            mf[group] = rows
    return mf


def score(out, action, manifests, threads):
    mf = groups_for(out, manifests)
    if action == "checks":
        from .checks import run

        run(out, mf, list(mf))
    elif action == "distances":
        from .distribution import build

        refs = load_manifest(out)
        for name in SIZES:
            matched = {
                g.removeprefix(name + "_"): rows for g, rows in mf.items() if g.startswith(name + "_")
            }
            if not matched:
                continue
            base = {g: refs[g] for g in ("Real_Ref", "Real_Eval")}
            if name == "dev10":
                base.update({g: refs[g] for g in ("F5_Direct", *VERSIONS)})
                base["Source"] = refs["u_src_NatV4"]
            else:
                archive = groups_for(out, ["replication.json"])
                base.update({g: archive[name + "_" + g] for g in VERSIONS})
            if any(rows != base[g] for g, rows in matched.items() if g in base):
                raise ValueError("Cannot replace an archived group")
            target = out / "replication" / name
            build(out, layers=("W2V_L2",), mf={**base, **matched}, output=target)
            print(
                name, {k: round(v["FAD"], 4) for k, v in read(target / "W2V_L2_d1.json")["values"].items()}
            )
    else:
        from .collect import collect

        collect(out, action, groups=list(mf), threads=threads, manifest=mf)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "w2v", "checks", "distances", "physics", "mos", "quality"))
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--scratch", type=Path)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--manifests", nargs="+", default=["replication.json"])
    args = p.parse_args()
    if args.action == "freeze":
        if not args.scratch:
            p.error("Specify the original scratch directory via --scratch")
        freeze(args.scratch, args.out)
    else:
        score(args.out, args.action, args.manifests, args.threads)
