"""W73c. Rebuild the ten pre-level takes using the script interface."""

from __future__ import annotations

import argparse
from ..c0_dynamics.control import stream
from ..c0_dynamics.corpus import read, fingerprint
from ..c0_dynamics.public import pcm_hash
from . import study as st, instructions as ins, cards, proof, recital

NAME = "solos"
INDEX = st.DOCS / "solos.json"
DEPS = (*proof.DEPS, NAME, "recital")


def tag(record=False):
    if proof.tag() != read(proof.INDEX)["version"]:
        raise ValueError("Panel drift")
    return st.lock(NAME, DEPS, record, (proof.INDEX, ins.INDEX, cards.INDEX))


def recipes(sp):
    for _, u in proof.PANELS:
        yield u, sp, ins.SCENES[u], [
            "--motion",
            "follow",
            "--release",
            "1",
            "--word-clock",
            "onset",
            "--seed",
            str(st.SEED),
            "--strict",
        ]
    if sp == "welt":
        cut = cards.CASES[proof.CUT]
        for key in proof.ORDER:
            token = dict(base="", lexical="[读音 qie1]", pitch="[字调 1]", joint="[读音 qie1]")[
                key
            ]
            line = cut["text"].replace("切", token + "切")
            flags = ["--seed", str(cut["seed"]), "--strict"]
            if key == "joint":
                flags.append("--reading-tone")
            yield proof.CUT, key, line, flags


def singles(sp):
    for uid, key, line, flags in recipes(sp):
        yield f"{sp}-{uid}-{key if uid==proof.CUT else 'edit'}", uid, key, line, flags


def paths(stem):
    f = st.DEST / "renders" / (stem + ".wav")
    return f, f.with_suffix(".json")


def batch(args):
    sp, check = args
    who = ins.enroll(sp)
    panels = read(proof.INDEX)["files"]
    info = {}
    for stem, uid, key, line, flags in singles(sp):
        panel = next(row for row in panels if row["uid"] == uid)
        clip = next(v for v in panel["takes"] if v["label"] == key)
        args = recital.arguments().parse_args([line, *flags])
        y = recital.take(who, args.text, **recital.options(args))
        doc = y.receipt
        if pcm_hash(y.audio) != clip["input_sha256"] or doc["sha256"] != clip["input_sha256"]:
            raise ValueError("New synthesis did not match " + stem)
        if uid == proof.CUT and key == "joint":
            prev = read(proof.INDEX)["records"][sp][uid]["joint"]
        else:
            prev = read(ins.file(sp, uid))["receipts"][key if uid == proof.CUT else "edit"]
        if (
            ins.timing(prev) != ins.timing(doc)
            or prev["edits"] != doc["edits"]
            or prev["lengths"] != doc["lengths"]
        ):
            raise ValueError("Changed script realization")
        wav, receipt = paths(stem)
        if not check:
            y.save(wav, receipt)
        if not wav.is_file() or fingerprint(wav) != doc["sha256"] or read(receipt) != doc:
            raise ValueError("Export mismatch")
        info[stem] = dict(
            sp=sp,
            uid=uid,
            key=key,
            line=line,
            flags=flags,
            sha256=doc["sha256"],
            receipt=fingerprint(receipt),
        )
        print(stem, doc["sha256"][:12], flush=True)
    return info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("run", "report", "record", "verify"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    token = tag(a.task == "record")
    print(token, flush=True)
    if a.task in ("run", "report"):
        if a.task == "report" and not INDEX.exists():
            raise FileNotFoundError(INDEX)
        if a.task == "run":
            (st.DEST / "renders").mkdir(parents=True, exist_ok=True)
        groups = stream(batch, [(s, a.task == "report") for s in proof.VOICES], a.workers)
        info = {k: v for g in groups for k, v in g.items()}
        if len(info) != 10:
            raise ValueError("Missing reading")
        st.preserve(INDEX, dict(version=token, files=info))


if __name__ == "__main__":
    main()
