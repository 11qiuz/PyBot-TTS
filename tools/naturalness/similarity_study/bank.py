"""SV2. Same-text Welt diagnostics on the complete pre-existing F5 development bank."""

from __future__ import annotations
import argparse
from collections import defaultdict
from pathlib import Path
import re
import time

import numpy as np
from ..c0_dynamics import corpus as train
from ..c0_dynamics.control import clean, stream
from . import study as st, synthesis as syn

NAME = "bank"
INDEX = st.DOCS / (NAME + ".json")
DEST = st.CACHE / NAME
TARGETS = ("welt", "one")
ARMS = ("r52", "read")


def tag(record=False):
    if syn.tag() != st.read(st.DOCS / "synthesis-lock.json")["sha256"]:
        raise ValueError("Candidate drift")
    return st.lock(
        NAME,
        [
            Path(__file__).resolve(),
            st.DOCS / "synthesis-lock.json",
            st.F5 / "manifest.json",
            train.BANK / "bz" / "units.npz",
            train.BANK / "male" / "units.npz",
            train.BCAST / "manifest_broadcast.json",
            st.CODE / "c0_dynamics/corpus.py",
        ],
        record,
    )


def inventory():
    eligible = {train.normalized(t[-1]) for t in train.registry().values()}
    with np.load(train.BANK / "bz" / "units.npz", allow_pickle=False) as f:
        ids = set(f["train_ids"].tolist())
        chars = defaultdict(list)
        for word in f["tokens"]:
            chars[int(word["uid"])].append(str(word["hanzi"]))
        complete = {train.normalized("".join(s)) for s in chars.values()}
    records = []
    panel = st.read(st.F5 / "manifest.json")
    if (
        panel["model"] != "F5TTS_v1_Base"
        or panel["targets"]["welt"]["ref_id"] != syn.add_prompt("one")[0]["id"]
    ):
        raise ValueError("F5 input drift")
    for r in panel["records"]:
        if r["target"] != "welt" or r["split_kind"] != "bank500":
            continue
        uid = r["id"]
        if not re.fullmatch("bznsyp_[0-9]{6}", uid) or r["split"] != "dev" or not r["sanity_ok"]:
            raise ValueError("Unexpected development record")
        if r["wav"] != "welt/bank500/" + uid + ".flac":
            raise ValueError("Unexpected audio")
        path = st.checked(st.F5, r["wav"])
        p, overrides = syn.speak.compile_line(r["text"])
        text = p.speech.text
        t = train.normalized(text)
        if overrides or not t or t != train.normalized(r["text"]):
            raise ValueError("Nonpunctuation change")
        records.append(
            dict(
                uid=uid,
                text=text,
                manifest_text=r["text"],
                seed=850000 + int(uid[7:]),
                train_id=uid[7:] in ids,
                train_text=t in complete,
                registry=t in eligible,
                f5=st.rel(path),
                f5_sha=st.sha(path),
            )
        )
    names = {r["uid"] for r in records}
    texts = {train.normalized(r["text"]) for r in records}
    if (
        len(names) != len(records)
        or len(names) != 500
        or len(texts) != 500
        or texts & {train.normalized(r["text"]) for r in syn.prompts()}
    ):
        raise ValueError("Unexpected development split")
    return records


def media(target, uid, arm):
    if target not in TARGETS or not re.fullmatch("bznsyp_[0-9]{6}", uid) or arm not in ARMS:
        raise ValueError("Unexpected file key")
    return DEST / target / uid / (arm + ".wav")


def render(who, target, row):
    plan, base = syn.compile_once(who, target, row["text"], row["seed"])
    result, _ = syn.plain(who, plan)
    measures = {}
    for name, y in (("r52", base), ("read", result.audio)):
        p = media(target, row["uid"], name)
        measures[name] = dict(sha256=syn.note(p, y), frames=len(y))
        if name == "read":
            rec = p.with_suffix(".json")
            st.save(rec, result.receipt)
            measures[name]["receipt"] = st.sha(rec)
    clean()
    return measures


def batch(job):
    target, rows, h, task, slot = job
    start = time.perf_counter()
    who = None
    output = []
    for j, r in enumerate(rows, 1):
        path = media(target, r["uid"], "read").with_name("record.json")
        if (not path.exists() and task == "run") or task == "repeat":
            if who is None:
                who = (
                    syn.enroll("welt")
                    if target == "welt"
                    else syn.speak.Actor((Path(syn.add_prompt(target)[0]["wav"]),))
                )
            measurements = render(who, target, r)
            st.save(path, dict(version=h, target=target, row=r, arms=measurements))
        d = st.read(path)
        if (
            d["version"] != h
            or d["row"] != r
            or d["target"] != target
            or set(d["arms"]) != set(ARMS)
        ):
            raise ValueError("Record changed")
        for m in ARMS:
            p = media(target, r["uid"], m)
            if st.sha(p) != d["arms"][m]["sha256"] or (
                m == "read" and st.sha(p.with_suffix(".json")) != d["arms"][m]["receipt"]
            ):
                raise ValueError("Media changed")
        output.append((target + "_" + r["uid"], st.sha(path)))
        if j == 1 or j % 30 == 0 or j == len(rows):
            print(target, slot, j, len(rows), round(time.perf_counter() - start, 1), flush=True)
    return output


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "run", "repeat", "verify"))
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    clean()
    h = tag(args.task == "record")
    rows = inventory()
    source = st.DOCS / "bank-input.json"
    if args.task == "record":
        st.save(source, dict(version=h, rows=rows))
        print(
            h,
            len(rows),
            *[sum(r[key] for r in rows) for key in ("train_id", "train_text", "registry")],
        )
        return
    if st.read(source) != dict(version=h, rows=rows):
        raise ValueError("Input drift")
    if args.task != "run" and not INDEX.exists():
        raise FileNotFoundError(INDEX)
    n = max(1, args.workers // 2)
    jobs = [(target, rows[j::n], h, args.task, j) for j in range(n) for target in TARGETS]
    entries = {k: v for items in stream(batch, jobs, args.workers) for k, v in items}
    if len(entries) != len(rows) * 2 or tag() != h:
        raise ValueError("Incomplete or changed bank")
    st.save(INDEX, dict(version=h, cases=entries, inputs=st.sha(source)))
    print("Verified", len(entries), "speaker-input blocks", flush=True)


if __name__ == "__main__":
    main()
