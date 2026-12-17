"""Same inputs, two losses. Only the last take of each C0 file gets 37 measured values."""

from __future__ import annotations

import argparse
from ..c0_dynamics.control import clean, load, select, stream
from ..c0_dynamics.corpus import read, save
from ..c0_dynamics.feedback import normalize
from ..c0_dynamics.listen import GAP, PILOT, TEXT, publish
from ..c0_dynamics.public import examples, load_public, pcm_hash
from ..c0_dynamics.pulse_listen import LINES
from ..c0_prediction import audit_audio, labels, ordering
from ..c0_prediction.corpus import DEST as PARENT
from ..c0_prediction.synth import Renderer
from . import solver
from .corpus import DEST, verify

FILES = ("01-Voice", "02-Counting", "03-Reader", "04-Question", "05-Try")
ORDER = ("anchor", "pred_diag66", "pred_rank66")
PATH = DEST / "manifest.json"


def reference_hashes():
    prev = read(PARENT / "manifest.json")["items"]
    return {
        (item["sp"], item["uid"]): item["takes"][2]["input_sha256"]
        for item in prev
        if len(item["takes"]) >= 4
    }


def inference(engine, pi, t, m, mode):
    path, _ = solver.invert(engine.q, t, m, pi, mode)
    return normalize(solver.raw(engine.q, path[solver.LONG]))


def one(job):
    j, check = job
    if j < 2:
        uid = PILOT[j]
        r = next(i for i in select(["pilot"]) if i["uid"] == uid)
        label = LINES[j]
        sp = r["sp"]
        e = Renderer(load(r), r["seed"], sp)
    else:
        _, sp, uid, label = TEXT[j - 2]
        item = next(w for w in examples() if (w.sp, w.uid) == (sp, uid))
        e = Renderer(
            load_public(item), item.seed, "BZ" if sp == "studio" else "transfer", text=True
        )
        if pcm_hash(e.render("base").signal) != item.digest:
            raise ValueError("Modified R5.2 command")
    tracks, pi, _ = ordering.make(e)
    pred = ordering.constrain(e, pi, tracks["p"])
    anchor = e.render("anchor").signal
    if pcm_hash(anchor) != reference_hashes()[sp, uid]:
        raise ValueError("Changed P3 anchor")
    takes = [anchor] + [inference(e, pi, pred, e.m, mode) for mode in ("diag", "rank")]
    names = list(ORDER)
    if j < 2:
        t, m = labels.fetch(r)
        takes.append(inference(e, pi, t, m, "rank"))
        names.append("full_rank66")
    result = publish(
        DEST,
        FILES[j],
        names,
        takes,
        uid=uid,
        sp=sp,
        text=label,
        kind="C0" if j < 2 else "R52",
        check=check,
    )
    clean()
    return result


def audit(tag):
    data = read(PATH)
    if data["version"] != tag or data["gap"] != GAP or len(data["items"]) != 5:
        raise ValueError("Wrong S1 listening pack")
    hashes = reference_hashes()
    files = [PATH]
    for j, item in enumerate(data["items"]):
        if j < 2:
            expected = PILOT[j], LINES[j], "C0"
        else:
            _, sp, uid, text = TEXT[j - 2]
            expected = uid, text, "R52"
            if sp != item["sp"]:
                raise ValueError("Different speaker")
        if (item["uid"], item["text"], item["kind"]) != expected or item["file"] != FILES[
            j
        ] + ".wav":
            raise ValueError("Unexpected text or order")
        if [t["label"] for t in item["takes"]] != list(ORDER) + (["full_rank66"] if j < 2 else []):
            raise ValueError("Unexpected controls")
        if item["takes"][0]["input_sha256"] != hashes[item["sp"], item["uid"]]:
            raise ValueError("Inconsistent baseline checksum")
        files.append(audit_audio.check(DEST, item))
    return files


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    tag = verify()
    if not args.check:
        DEST.mkdir(parents=True, exist_ok=True)
    items = []
    for row in stream(one, [(i, args.check) for i in range(5)], args.workers):
        print(row["file"], row["sha256"][:16], flush=True)
        items.append(row)
    data = dict(version=tag, gap=GAP, items=items)
    if not args.check and not PATH.exists():
        save(PATH, data)
    if data != read(PATH):
        raise ValueError("Wrong saved metadata")
    audit(tag)
