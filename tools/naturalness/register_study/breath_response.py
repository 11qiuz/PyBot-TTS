"""Length-preserving alternatives for the pause example. Always keep both prior readings."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.control import clean
from ..c0_dynamics.corpus import read, save
from ..c0_dynamics.public import pcm_hash
from . import corpus, lingual, breath_time, release, source, body, heard, playlist, cadence, oracle

NAME = "breath-response"
INDEX = corpus.DOCS / (NAME + ".json")


def measure(r, mode):
    c = corpus.load(r, True)
    w, b = lingual.load(r)
    p = release.load()
    take = {}
    scores = {}
    for k in breath_time.MODES:
        u, z, info = breath_time.place(c, w, b, k)
        g = release.envelope(w, z, len(u.voiced), p)
        a = release.adjust(body.excitation(u, r["seed"], "welt"), g, p, mode)
        y = source.render(a).normalized
        take[k] = y
        scores[k] = dict(
            info=info,
            duration=(5 * (z[:, 2] - z[:, 0])).tolist(),
            rimes=(5 * (z[:, 2] - z[:, 1])).tolist(),
            pauses=cadence.measures(y),
            triplets=(5 * (z[2:, 2] - z[:-2, 0])).tolist(),
            frames=len(y),
            sha256=pcm_hash(y),
        )
    if len(set(len(y) for y in take.values())) != 1:
        raise ValueError("Duration changed")
    if scores["old"]["sha256"] != pcm_hash(release.infer(c, r["seed"], w, b, mode)):
        raise ValueError("Prior mismatch")
    if set([z["sha256"] for z in scores.values()]) == {scores["old"]["sha256"]}:
        raise ValueError("No edits")
    return take, scores


def run(check=False):
    old = heard.heard(17)[0]
    known = {z["label"]: z["input_sha256"] for z in old["takes"]}
    records = {}
    items = []
    for r in oracle.selected():
        c = corpus.load(r, True)
        w, b = lingual.load(r)
        scale, info = breath_time.plan(c, w, b)
        if not info:
            if not np.array_equal(scale, lingual.base_clock(c)):
                raise ValueError("Ineligible sentence changed")
            continue
        out = {}
        for mode, i in (("joint", 22), ("w3", 23)):
            waves, scores = measure(r, mode)
            out[mode] = scores
            if r["uid"] == old["uid"]:
                if known[mode] != scores["old"]["sha256"]:
                    raise ValueError("Prior changed")
                item = playlist.publish(
                    corpus.DEST,
                    f"{i}-Break",
                    tuple(waves),
                    list(waves.values()),
                    sp=r["sp"],
                    uid=r["uid"],
                    text=r["text"],
                    only_check=check,
                )
                item["model"] = mode
                items.append(item)
                print(item["file"], item["sha256"])
        records[r["uid"]] = out
    if len(items) != 2:
        raise ValueError("Missing response")
    data = dict(items=items, active=records, total=len(oracle.selected()))
    clean()
    if not check and not INDEX.exists():
        save(INDEX, data)
    if read(INDEX) != data:
        raise ValueError("Different comparison")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
