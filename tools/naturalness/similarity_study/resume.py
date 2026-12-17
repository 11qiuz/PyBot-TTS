"""SV2b. Resume unaffected records after an unhandled legacy dictionary exception."""

from __future__ import annotations
import argparse
from pathlib import Path
import traceback
from . import study as st, bank, synthesis as syn, registry as reg
from ..c0_dynamics.control import stream

NAME = "resume"
REF = st.DOCS / "bank-input.json"
INDEX = st.DOCS / "bank-complete.json"


def tag(record=False):
    h = bank.tag()
    if st.read(REF) != dict(version=h, rows=bank.inventory()):
        raise ValueError("Bank definition changed")
    files = [
        st.DOCS / "bank-lock.json",
        Path(__file__).resolve(),
        REF,
        st.HERE / "registry.py",
        st.REPO / "legacy/pybot_tts_v2_recorded/engine.py",
        st.REPO / "legacy/exp_v5_arch/crossling_frontend.py",
        st.REPO / "legacy/exp_v10_g2p_and_align/g2p_audit_and_fix.py",
    ]
    return st.lock(NAME, files, record), h


def failure(target, r):
    return st.CACHE / NAME / target / (r["uid"] + ".json")


def work(job):
    target, rows, original, h, slot = job
    who = None
    seen = 0
    for r in rows:
        path = bank.media(target, r["uid"], "read").with_name("record.json")
        miss = failure(target, r)
        if not path.exists() and not miss.exists():
            if who is None:
                who = (
                    syn.enroll("welt")
                    if target == "welt"
                    else syn.speak.Actor((Path(syn.add_prompt(target)[0]["wav"]),))
                )
            try:
                measures = bank.render(who, target, r)
            except (KeyError, ValueError) as exc:
                frames = traceback.extract_tb(exc.__traceback__)
                if path.parent.exists() and any(path.parent.iterdir()):
                    raise
                if not any(
                    Path(x.filename).name
                    in (
                        "crossling_frontend.py",
                        "engine.py",
                        "g2p_audit_and_fix.py",
                        "phrasing.py",
                        "prosody_rules.py",
                    )
                    for x in frames
                ):
                    raise
                st.save(
                    miss,
                    dict(
                        version=h,
                        target=target,
                        row=r,
                        error=repr(exc),
                        stack=[(Path(x.filename).name, x.name, x.lineno) for x in frames],
                    ),
                )
                print("Unavailable", target, r["uid"], repr(exc), flush=True)
            else:
                st.save(path, dict(version=original, target=target, row=r, arms=measures))
                seen += 1
                if seen % 25 == 0:
                    print(target, slot, seen, r["uid"], flush=True)
        if miss.exists() == path.exists():
            raise ValueError("Ambiguous case")
    print(target, slot, "new", seen, flush=True)
    return seen


def finalize(rows, h, old):
    checks = {}
    data = []
    lost = []
    refs = st.read(reg.REFS)
    if refs != list(reg.ref_rows()):
        raise ValueError("Changed reference partition")
    for r in rows:
        extra = {k: r[k] for k in ("train_id", "train_text", "registry")}
        data.append(
            reg.take(
                "bank",
                "welt",
                "bank500",
                r["uid"],
                "f5",
                r["manifest_text"],
                st.checked(st.WORK, r["f5"]),
                r["f5_sha"],
                **extra,
            )
        )
        for target in bank.TARGETS:
            key = target + "_" + r["uid"]
            path = bank.media(target, r["uid"], "read").with_name("record.json")
            miss = failure(target, r)
            if miss.exists() == path.exists():
                raise ValueError("Ambiguous or unfinished " + key)
            if miss.exists():
                d = st.read(miss)
                if d["row"] != r or d["version"] != h or target != d["target"]:
                    raise ValueError("Changed failed sample")
                checks[key] = dict(failure=st.sha(miss))
                lost.extend(
                    dict(
                        corpus="bank500",
                        panel="bank",
                        target=target,
                        uid=r["uid"],
                        arm=arm,
                        text=r["text"],
                        seed=r["seed"],
                        error=d["error"],
                    )
                    for arm in bank.ARMS
                )
            else:
                if st.read(path)["version"] != old:
                    raise ValueError("Different renderer")
                checks[key] = dict(success=st.sha(path))
                data.extend(reg.case(target, r, "bank"))
    if (
        len(checks) != 1000
        or len(data) + len(lost) != 2500
        or len({r["id"] for r in data}) != len(data)
    ):
        raise ValueError("Incomplete recovery")
    if {r["sha256"] for r in refs} & {r["sha256"] for r in data}:
        raise ValueError("Anchor overlap")
    unique = {}
    for d in data:
        label = d["uid"]
        if unique.setdefault(d["sha256"], label) != label:
            raise ValueError("Duplicate audio across different sentences")
    st.save(INDEX, dict(version=h, original=old, cases=checks, inputs=st.sha(REF)))
    st.save(reg.path("bank"), dict(anchors=st.sha(reg.REFS), rows=data, failures=lost))
    print("Available", len(data), "unavailable", len(lost), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "even", "finish", "verify"))
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    h, old = tag(a.task == "record")
    rows = st.read(REF)["rows"]
    if a.task == "record":
        print(h)
        return
    if a.task == "verify" and not INDEX.exists():
        raise FileNotFoundError(INDEX)
    if a.task in ("even", "finish"):
        source = rows[::2] if a.task == "even" else rows
        n = max(1, a.workers // 2)
        jobs = [(s, source[i::n], old, h, i) for i in range(n) for s in bank.TARGETS]
        list(stream(work, jobs, a.workers))
    if a.task != "even":
        finalize(rows, h, old)


if __name__ == "__main__":
    main()
