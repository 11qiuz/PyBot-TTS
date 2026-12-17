"""W83b. Check the exact stimuli and the authorized human dictation separately."""

from __future__ import annotations
import argparse
from ..c0_dynamics.corpus import read, fingerprint
from ..segment_study import solos, transcribe as ts, studio, study as before
from . import study as st

NAME = "responses"
INDEX = st.DOCS / (NAME + ".json")
DEPS = ("listener",)
ANSWERS = {
    127: ("天", "爹", "天", "滴", "边", "田", "颠"),
    128: ("边", "田", "爹或颠", "爹", "贴", "滴", "天"),
}
HEARD = {
    "天": "tian1",
    "爹": "die1",
    "颠": "dian1",
    "贴": "tie1",
    "滴": "di1",
    "边": "bian1",
    "田": "tian2",
}
NUM = (*ANSWERS, 132, 133, 134)


def sources():
    return {
        int(q["file"][:3]): (d, q)
        for d in (ts.INDEX, studio.INDEX)
        for q in read(d)["files"]
        if int(q["file"][:3]) in NUM
    }


def tag(record=False):
    if solos.tag() != read(solos.INDEX)["version"]:
        raise ValueError("Changed W79")
    return st.lock(
        NAME, DEPS, record, (ts.INDEX, studio.INDEX, solos.INDEX, st.DOCS / "feedback.md")
    )


def check():
    master = read(solos.INDEX)["files"]
    files = {}
    scores = {}
    table = {}
    for i, (_, info) in sources().items():
        if fingerprint(before.DEST / info["file"]) != info["sha256"]:
            raise ValueError("Changed listening composite")
        rows = []
        for j, slot in enumerate(info["takes"]):
            stem = f"{i}-{j+1:02d}"
            r = master[stem]
            f = solos.DEST / (stem + ".json")
            if (
                fingerprint(f) != r["receipt"]
                or fingerprint(f.with_suffix(".wav")) != slot["input_sha256"]
            ):
                raise ValueError("Changed solo")
            note = read(f)
            if note["sha256"] != slot["input_sha256"] or note["seed"] != r["seed"]:
                raise ValueError("Changed input")
            if i in ANSWERS:
                w = note["units"][-1]
                a = read(ts.INDEX)["answers"][info["uid"]][j]
                if (w["char"], w["pronunciation"]) != (a["letter"], a["answer"]):
                    raise ValueError("Unknown target")
                text = ANSWERS[i][j]
                choices = [HEARD[u] for u in text.split("或")]
                status = (
                    "clear"
                    if choices == [a["answer"]]
                    else ("possible" if a["answer"] in choices else "different")
                )
                rows.append(
                    dict(
                        id=stem,
                        target=a["letter"],
                        answer=a["answer"],
                        heard=text,
                        arm=a["arm"],
                        status=status,
                        duration=(w["end"] - w["start"]) // 24,
                        rime=(w["end"] - w["rime"]) // 24,
                    )
                )
            else:
                w = note["units"][:2]
                rows.append(
                    dict(
                        id=stem,
                        script=note["original_script"],
                        first=w,
                        durations=[(int(a["end"]) - int(a["start"])) // 24 for a in w],
                        rimes=[(int(a["end"]) - int(a["rime"])) // 24 for a in w],
                        actions=note["gesture_lengths"],
                        rests=[a["milliseconds"] for a in note["rests"]],
                    )
                )
            files[stem] = r["sha256"]
        if i in ANSWERS:
            scores[str(i)] = {
                k: sum(r["status"] == k for r in rows) for k in ("clear", "possible", "different")
            }
        table[str(i)] = rows
    if len(files) != 20 or set(table) != set(map(str, NUM)):
        raise ValueError("Incomplete listening set")
    return dict(files=files, table=table, scores=scores)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "run", "verify", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    h = tag(a.task == "record")
    if a.task in ("run", "report"):
        if a.task == "report" and not INDEX.is_file():
            raise FileNotFoundError(INDEX)
        d = check()
        st.preserve(INDEX, dict(version=h, **d))
        print(d["scores"])


if __name__ == "__main__":
    main()
