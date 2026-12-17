"""W79d. Lossless pre-leveling exports for the 32 text and stage performances."""

from __future__ import annotations
import argparse
from ..c0_dynamics.corpus import read, fingerprint
from ..c0_dynamics.control import stream, clean
from ..c0_dynamics.public import pcm_hash
from ..cyber_r4.say import write_wave
from ..source_study import local
from . import study as st, studio, direct, transcribe as ts

NAME = "solos"
INDEX = st.DOCS / (NAME + ".json")
DEPS = (*studio.DEPS, NAME)
DEST = st.DEST / "renders"


def tag(record=False):
    if read(studio.INDEX)["version"] != studio.tag():
        raise ValueError("Studio drift")
    return st.lock(NAME, DEPS, record, (ts.INDEX, studio.INDEX, local.SOURCE))


def receipt(sp, uid, idx, bank):
    p = studio.path(sp, uid)
    if fingerprint(p) != bank["cases"][st.key(sp, uid)]:
        raise ValueError("Receipt drift")
    return read(p)["receipts"][idx]


def save(stem, row, take, doc, audio, check):
    path = DEST / (stem + ".wav")
    ref = path.with_suffix(".json")
    h = take["input_sha256"]
    if audio is not None and pcm_hash(audio) != h:
        raise ValueError("Changed synthesis " + stem)
    if not check and not path.exists():
        write_wave(path, audio, 24000)
    if not check:
        st.preserve(ref, doc)
    if (
        path.resolve() != path
        or ref.resolve() != ref
        or fingerprint(path) != h
        or read(ref) != doc
        or doc["frames"] != take["frames"]
        or doc["sha256"] != h
        or doc["source"] != "text"
        or any(u["end"] > doc["frames"] for u in doc["units"])
    ):
        raise ValueError("Mismatch " + stem)
    return dict(
        sha256=h,
        receipt=fingerprint(ref),
        uid=row["uid"],
        key=take["label"],
        parent=row["file"],
        line=doc["original_script"],
        seed=doc["seed"],
    )


def batch(job):
    sp, action = job
    check = action != "run"
    bank = read(studio.INDEX)
    if action != "report" and sp != "welt" and read(local.SOURCE) != local.metadata(local.ROOT):
        raise ValueError("Local references changed")
    person = None
    files = {}
    for src in (read(ts.INDEX), bank):
        for row in src["files"]:
            if row["sp"] != sp:
                continue
            panel = row["file"][:-4]
            for j, take in enumerate(row["takes"]):
                u = take["label"]
                stem = panel.split("-")[0] + "-" + str(j + 1).zfill(2)
                if src is bank:
                    doc = receipt(sp, u, 1, bank)
                    y = None
                    if action != "report":
                        if person is None:
                            person = direct.Actor(() if sp == "welt" else (local.source(sp),))
                        data, y = studio.scene(person, u)
                        if data["pcm"][2] != doc["sha256"]:
                            raise ValueError("Stage mismatch")
                else:
                    doc = receipt(sp, "rec_" + panel.replace("-", "_"), j, bank)
                    arm = src["answers"][panel][j]["arm"]
                    y = None if action == "report" else ts.render(sp, u, arm)[0]
                files[stem] = save(stem, row, take, doc, y, check)
                print(stem, flush=True)
                clean()
    return files


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "verify", "run", "report", "live"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    h = tag(a.task == "record")
    print(h, flush=True)
    if a.task in ("run", "report", "live"):
        if a.task != "run" and not INDEX.exists():
            raise FileNotFoundError(INDEX)
        if a.task == "run":
            DEST.mkdir(parents=True, exist_ok=True)
        jobs = [(s, a.task) for s in st.SP]
        files = {k: v for d in stream(batch, jobs, a.workers) for k, v in d.items()}
        if len(files) != 32:
            raise ValueError("Incomplete exports")
        st.preserve(INDEX, dict(version=h, files=files))


if __name__ == "__main__":
    main()
