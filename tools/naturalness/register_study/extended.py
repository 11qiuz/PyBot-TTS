"""Optional long-form Welt material from the local studio enrollment partition only."""

from __future__ import annotations
from difflib import SequenceMatcher
from pathlib import Path
import argparse
import numpy as np
from ..c0_dynamics.control import pack, KEYS, ANALYSIS, clean, analyse, validate, stream
from ..c0_dynamics.corpus import read, save, digest, fingerprint, normalized, REPO
from . import corpus, lingual, open_controls

STUDIO = REPO / "exp_20_pybot_larynx/crossling_data/zh_welt_studio"
MANIFEST = STUDIO / "manifest_welt_studio.json"
INDEX = corpus.DOCS / "longer.json"
ROOT = corpus.CACHE / "extended"


def build():
    public = read(MANIFEST)["enroll"]
    old = corpus.rows(sp="welt")
    reserved = [normalized(r["text"]) for r in old] + [normalized("这世上还有什么不可能呢。")]
    entries = []
    skipped = []
    used = {r["source"] for r in corpus.rows()}
    texts = set(reserved)
    for rec in public:
        text = rec["punct_text"].strip()
        txt = normalized(text)
        if any(r["content"] == digest(txt) or Path(r["file"]).stem == rec["id"] for r in old):
            continue
        p = STUDIO / "wav24k" / (rec["id"] + ".wav")
        if p.resolve() != p or p.parent != STUDIO / "wav24k":
            raise ValueError("Unrecognized studio path")
        h = fingerprint(p)
        if not txt or txt in texts or h in used or len(txt) != rec["n_hanzi"]:
            raise ValueError("Duplicate enrollment")
        used.add(h)
        texts.add(txt)
        match = max(
            SequenceMatcher(None, t, txt, autojunk=False).find_longest_match().size
            for t in reserved
        )
        if match >= 6:
            skipped.append(dict(source=h, longest=match))
            continue
        entries.append(
            dict(
                sp="welt",
                file=p.relative_to(REPO).as_posix(),
                source=h,
                text=text,
                content=digest(txt),
                n=rec["samples"],
                overlap=match,
                chars=len(txt),
                seed=2026 + int(digest(h)[:6], 16) % 8000,
            )
        )
    if len(entries) != 32 or len(skipped) != 1 or len(public) != 52:
        raise ValueError("Unexpected optional material")
    entries.sort(key=lambda r: (r["chars"], r["source"]))
    # One line, chosen by a fixed hash, in each consecutive block of four ordered by length.
    for start in range(0, len(entries), 4):
        sub = entries[start : start + 4]
        reserve = min(sub, key=lambda t: digest("long-v1/" + t["source"]))
        for j, r in enumerate(sub):
            r["part"] = "longcheck" if r is reserve else "more"
            r["uid"] = "welt_" + r["part"] + "_" + format(start + j, "02d")
    return dict(
        version=corpus.VERSION,
        studio=fingerprint(MANIFEST),
        base=fingerprint(corpus.INDEX),
        skipped=skipped,
        items=entries,
    )


def rows(part=None):
    if part not in (None, "more", "longcheck"):
        raise ValueError("Unknown additional group")
    z = read(INDEX)
    if (
        z["version"] != corpus.VERSION
        or z["base"] != fingerprint(corpus.INDEX)
        or len(z["items"]) != 32
    ):
        raise ValueError("Changed corpus")
    return [r for r in z["items"] if part is None or r["part"] == part]


def path(r, kind):
    if r not in rows() or kind not in ("plan", "analysis"):
        raise ValueError("Unexpected extension")
    if kind == "analysis" and r["part"] != "more":
        raise ValueError("No labels for the reserve")
    return ROOT / (r["uid"] + (".npz" if kind == "analysis" else ".json"))


def labels(r):
    from exp_20_pybot_larynx.larynx.synth import LarynxControl

    if r in corpus.rows("enroll", "welt"):
        return open_controls.load(r)
    with np.load(path(r, "analysis"), allow_pickle=False) as f:
        if set(f.files) != set(KEYS) | {"analysis", "source", "n"} or (
            str(f["analysis"]),
            str(f["source"]),
            int(f["n"]),
        ) != (ANALYSIS, r["source"], r["n"]):
            raise ValueError("Invalid additional labels")
        return validate(LarynxControl(**{k: f[k] for k in KEYS}, n_samples=int(f["n"])))


def prepare(r):
    p = path(r, "analysis")
    if not p.exists():
        c = analyse(corpus.reference(r))
        pack(
            p,
            source=r["source"],
            analysis=ANALYSIS,
            n=c.n_samples,
            **{k: getattr(c, k) for k in KEYS},
        )
    return r["uid"], len(labels(r).voiced)


def plan(r):
    if r in corpus.rows(sp="welt"):
        return lingual.load(r)
    d = read(path(r, "plan"))
    if (d["version"], d["uid"], d["content"]) != (corpus.VERSION, r["uid"], digest(r["text"])):
        raise ValueError("Wrong plan")
    return d["words"], np.asarray(d["base"], int)


def make(r):
    from ..cyber_r52.render import MandarinCloner

    p = path(r, "plan")
    corpus.extract(r)
    if not p.exists():
        c = corpus.load(r, True)
        engine = corpus.voices().engines.get(MandarinCloner)
        w, b = lingual.landmarks(r["text"], c, planner=engine._planner if engine else None)
        save(
            p,
            dict(
                uid=r["uid"],
                content=digest(r["text"]),
                version=corpus.VERSION,
                words=w,
                base=b.tolist(),
            ),
        )
    w, b = plan(r)
    clean()
    return r["uid"], len(w), r["chars"], int(np.sum(b[:, 2] - b[:, 1] < 4))


def verify():
    if read(INDEX) != build():
        raise ValueError("Changed long corpus")
    return fingerprint(INDEX)


if __name__ == "__main__":
    par = argparse.ArgumentParser(description=__doc__)
    par.add_argument("task", choices=("index", "verify", "prepare", "plan"))
    par.add_argument("--workers", type=int, default=1)
    a = par.parse_args()
    corpus.verify()
    if a.task == "index" and not INDEX.exists():
        save(INDEX, build())
    print(verify(), flush=True)
    for part in ("more", "longcheck"):
        print(
            part,
            len(rows(part)),
            sum(r["chars"] for r in rows(part)),
            sum(r["n"] for r in rows(part)) / 24000,
            flush=True,
        )
    if a.task == "prepare":
        for item in stream(prepare, rows("more"), a.workers):
            print(*item, flush=True)
    if a.task == "plan":
        for r in rows():
            print(*make(r), flush=True)
