"""Dev speaker partitions and transcript-only R5.2 controls for matched comparisons."""

from __future__ import annotations
import argparse
from functools import lru_cache
from pathlib import Path
import numpy as np
import soundfile as sf

from ..c0_dynamics.control import clean, pack, validate, SR
from ..c0_dynamics.corpus import REPO, WORKSPACE, read, save, digest, fingerprint, normalized
from ..c0_dynamics.public import FIELDS, VERSION, pcm_hash
from ..c0_dynamics.render import speech

HERE = REPO / "tools/naturalness/register_study"
DOCS = REPO / "docs/register_study"
CACHE = WORKSPACE / ".cache/register_study"
DEST = WORKSPACE / "Downloads/PyBotTTS-Welt"
INDEX = DOCS / "speakers.json"
VOICES = ("welt", "ssb0073", "ssb0005", "sparkle")
PARTS = ("enroll", "probe", "eval")
EXPECTED = {"welt": (12, 7, 12), "ssb0073": (9, 8, 12), "ssb0005": (6, 6, 8), "sparkle": (12, 0, 0)}


def build():
    from ..zh_p9_trajectory_eval import _speakers, _independent, _references

    meta = _speakers("dev")
    if set(meta) != set(VOICES):
        raise ValueError("Unexpected dev list")
    independent = _independent(meta)
    entries = []
    seen = set()
    for s in VOICES:
        info = meta[s]
        refs = info["ref_tiers"]["30s"]["clips"]
        if [Path(x["wav"]) for x in refs] != list(_references(info)):
            raise ValueError("Reference order changed")
        test = [x for x in info["eval_real"] if Path(x["wav"]) in independent[s]]
        avoid = {x["sha256"] for x in refs + test}
        probe = [x for x in info["ref_tiers"]["60s"]["clips"] if x["sha256"] not in avoid]
        for part, items, n in zip(PARTS, (refs, probe, test), EXPECTED[s], strict=True):
            if len(items) != n:
                raise ValueError("Incomplete split")
            for i, r in enumerate(items):
                src = Path(r["wav"]).resolve()
                u = r["sha256"]
                if u in seen or not src.is_relative_to(REPO) or fingerprint(src) != u:
                    raise ValueError("Duplicate or changed recording")
                seen.add(u)
                txt = r.get("text", "").strip()
                if s != "sparkle" and not normalized(txt):
                    raise ValueError((s, part, "Missing text"))
                key = f"{s}_{part}_{i:02d}"
                entries.append(
                    dict(
                        sp=s,
                        uid=key,
                        part=part,
                        file=src.relative_to(REPO).as_posix(),
                        source=u,
                        text=txt,
                        content=digest(normalized(txt)),
                        seed=2026 + int(digest(key)[:6], 16) % 8000,
                    )
                )
    for s in VOICES[:-1]:
        texts = [x["content"] for x in entries if x["sp"] == s]
        if len(texts) != len(set(texts)):
            raise ValueError("Repeated text within one source")
    clean()
    return dict(version=VERSION, items=entries)


def rows(part=None, sp=None):
    if (part is not None and part not in PARTS) or (sp is not None and sp not in VOICES):
        raise ValueError("Unregistered subset")
    data = read(INDEX)
    if data["version"] != VERSION or len(data["items"]) != 92:
        raise ValueError("Wrong manifest")
    return [
        r for r in data["items"] if (not part or r["part"] == part) and (not sp or r["sp"] == sp)
    ]


def reference(r):
    p = REPO / r["file"]
    if not p.resolve().is_relative_to(REPO) or fingerprint(p) != r["source"]:
        raise ValueError("Unregistered observation")
    x, sr = sf.read(p, dtype="float64")
    if sr != SR or x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Bad reference")
    return x


def path(r):
    return CACHE / "commands" / (r["uid"] + ".npz")


def load(r, check=False):
    from exp_20_pybot_larynx.larynx.synth import LarynxControl

    with np.load(path(r), allow_pickle=False) as f:
        if set(f.files) != set(FIELDS) | {"version", "seed", "digest", "n", "content"} or (
            str(f["version"]),
            int(f["seed"]),
            str(f["content"]),
        ) != (VERSION, r["seed"], r["content"]):
            raise ValueError("Stale command")
        c = LarynxControl(**{k: f[k] for k in FIELDS}, n_samples=int(f["n"]))
        h = str(f["digest"])
    validate(c)
    if check and pcm_hash(speech(c, r["seed"])) != h:
        raise ValueError("Raw R5.2 differs from control")
    return c


@lru_cache(maxsize=1)
def voices():
    from ..cyber_r52.render import Voices

    return Voices()


def extract(r):
    # Only plain text, speaker key and a reproducible seed enter the public planner.
    dest = path(r)
    if not dest.exists():
        item = voices().speak("Calibrated", {k: r[k] for k in ("text", "sp", "seed", "uid")})
        pack(
            dest,
            version=VERSION,
            seed=r["seed"],
            content=r["content"],
            n=len(item.wav),
            digest=pcm_hash(item.wav),
            **{k: getattr(item.ctrl, k) for k in FIELDS},
        )
    c = load(r, True)
    clean()
    return r["uid"], c.n_samples


def verify():
    from ..cyber_r52.freeze import verify as frozen

    if frozen() != VERSION or read(INDEX) != build():
        raise ValueError("Source version mismatch")
    return fingerprint(INDEX)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("index", "extract", "verify"))
    p.add_argument("--sp", choices=VOICES[:-1])
    args = p.parse_args()
    if args.task == "index" and not INDEX.exists():
        save(INDEX, build())
    print(verify(), len(rows()), flush=True)
    if args.task == "extract":
        for r in rows(sp=args.sp):
            if r["text"]:
                print(*extract(r), flush=True)
