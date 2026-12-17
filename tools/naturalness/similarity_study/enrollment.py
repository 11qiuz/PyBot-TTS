"""SV7. Measure the same Welt references through the general text-only path."""

from __future__ import annotations

import argparse
from pathlib import Path
from ..c0_dynamics.control import stream, clean
from ..source_study import ear
from . import study as st, synthesis as syn, registry as reg, acoustic

NAME = "enrollment"
INDEX = st.DOCS / (NAME + ".json")
DEST = st.CACHE / NAME
CLIPS = tuple(f"clip{j:02d}" for j in range(12))
SOURCES = ("native12", "one", *CLIPS)
ARMS = ("r52", "read")


def tag(record=False):
    if syn.tag() != st.read(st.DOCS / "synthesis.json")["version"]:
        raise ValueError("Changed parent")
    return st.lock(
        NAME,
        [st.HERE / (k + ".py") for k in (NAME, "synthesis", "registry", "acoustic")]
        + [
            reg.path("main"),
            st.DOCS / "synthesis.json",
            st.DOCS / "synthesis-lock.json",
            st.DOCS / "judge-lock.json",
            reg.REFS,
            ear.LIB,
        ],
        record,
    )


def sources():
    native = syn.add_prompt("native12")
    refs = {
        r["uid"]: r["sha256"]
        for r in st.read(reg.REFS)
        if r["arm"] == "prompt" and r["sp"] == "welt"
    }
    if [a["sha256"] for a in native] != [refs[k] for k in CLIPS] or len(set(refs.values())) != 12:
        raise ValueError("Changed reference order")
    return {
        "one": syn.add_prompt("one"),
        "native12": native,
        **{k: [r] for k, r in zip(CLIPS, native, strict=True)},
    }


def work():
    texts = syn.prompts()
    focus = [r for r in texts if r["corpus"] in reg.FOCUS]
    if len(focus) != 22 or len(texts) != 162:
        raise ValueError("Changed texts")
    return {s: (focus if s in CLIPS else texts) for s in SOURCES}


def location(name, row):
    if name not in SOURCES or not row["uid"].isidentifier():
        raise ValueError("Invalid job")
    return DEST / name / row["uid"]


def measure(who, name, row):
    plan, old = syn.compile_once(
        who, "native12" if name in CLIPS else name, row["text"], row["seed"]
    )
    out, _ = syn.plain(who, plan)
    doc = {}
    root = location(name, row)
    for k, signal in zip(ARMS, (old, out.audio), strict=True):
        h = syn.note(root / (k + ".wav"), signal)
        doc[k] = dict(sha256=h, frames=len(signal))
    q = out.receipt
    if q["sha256"] != doc["read"]["sha256"] or q["seed"] != row["seed"] or q["source"] != "text":
        raise ValueError("Receipt mismatch")
    st.save(root / "read.json", q)
    clean()
    return dict(arms=doc, center=float(plan.center), receipt=st.sha(root / "read.json"))


def worker(job):
    name, part, h = job
    refs = sources()[name]
    who = None
    for i, row in enumerate(part, 1):
        p = location(name, row) / "record.json"
        if not p.exists():
            if who is None:
                who = syn.speak.Actor(tuple(Path(r["wav"]) for r in refs))
            d = measure(who, name, row)
            st.save(p, dict(version=h, name=name, row=row, record=d))
        if i % 10 == 0 or i == len(part):
            print(name, i, len(part), flush=True)
    return len(part)


def finalize(h):
    ref = sources()
    known = {
        (r["target"], r["uid"], r["arm"]): r
        for r in st.read(reg.path("main"))["rows"]
        if r["target"] in ("welt", "native12", "one")
        and r["arm"] in ARMS
        and r["panel"] == "main"
    }
    panel = []
    cases = {}
    matches = 0
    for name, rows in work().items():
        for row in rows:
            uid = row["uid"]
            path = location(name, row)
            p = path / "record.json"
            rec = st.read(p)
            if (rec["version"], rec["name"], rec["row"]) != (h, name, row):
                raise ValueError("Record mismatch")
            doc = rec["record"]
            if st.sha(path / "read.json") != doc["receipt"] or set(doc["arms"]) != set(ARMS):
                raise ValueError("Changed receipt")
            cases[name + "_" + uid] = st.sha(p)
            for arm, point in doc["arms"].items():
                master = known["welt", uid, arm]
                if (row["text"], row["seed"], row["corpus"]) != (
                    master["text"],
                    master["seed"],
                    master["corpus"],
                ):
                    raise ValueError("Unmatched master")
                q = reg.take(
                    NAME,
                    "welt",
                    row["corpus"],
                    uid,
                    name + "_" + arm,
                    row["text"],
                    path / (arm + ".wav"),
                    point["sha256"],
                    seed=row["seed"],
                    source_id=name,
                    method=arm,
                    center=doc["center"],
                )
                if q["frames"] != point["frames"]:
                    raise ValueError("Unexpected length")
                if (name, uid, arm) in known:
                    base = known[name, uid, arm]
                    if q["sha256"] != base["sha256"] or q["frames"] != base["frames"]:
                        raise ValueError("SV1 reproduction mismatch")
                    matches += 1
                panel.append(q)
    ids = {r["id"] for r in panel}
    hashes = {r["sha256"] for r in panel}
    if len(panel) != 1176 or len(ids) != len(panel) or matches != 40 or len(cases) != 588:
        raise ValueError("Incomplete panel")
    if hashes & {r["sha256"] for r in st.read(reg.REFS)} or tag() != h:
        raise ValueError("Replay or drift")
    st.save(
        INDEX,
        dict(
            version=h,
            records=cases,
            rows=panel,
            anchors=st.sha(reg.REFS),
            reference={s: [x["sha256"] for x in refs] for s, refs in ref.items()},
        ),
    )
    print("Complete", len(panel), "unique", len(hashes), "reproduced", matches, flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "run", "verify", "acoustics"))
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    clean()
    h = tag(args.task == "record")
    sources()
    if args.task == "record":
        print(h)
        return
    if args.task == "run":
        jobs = []
        for name, seq in work().items():
            n = 1 if name in CLIPS else max(1, args.workers // 2)
            jobs.extend((name, seq[j::n], h) for j in range(n))
        if sum(stream(worker, jobs, args.workers)) != 588:
            raise ValueError("Unfinished")
    elif not INDEX.exists():
        raise FileNotFoundError(INDEX)
    finalize(h)
    if args.task == "acoustics":
        scores = dict(
            stream(acoustic.point, acoustic.samples(st.read(INDEX)["rows"]), args.workers)
        )
        st.save(
            st.DOCS / "enrollment-acoustics.json",
            dict(source=st.sha(INDEX), code=st.sha(st.HERE / "acoustic.py"), signals=scores),
        )
        print("Acoustic checks", len(scores), flush=True)


if __name__ == "__main__":
    main()
