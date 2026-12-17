"""Control experiment starting before voice conversion, using R5.2's non-target reader."""

from __future__ import annotations
from functools import lru_cache
import numpy as np
from ..c0_dynamics.control import validate, pack, clean
from ..c0_dynamics.public import FIELDS, pcm_hash, VERSION
from ..c0_dynamics.render import speech
from . import corpus


@lru_cache(maxsize=1)
def reader():
    from pybot_cyber_larynx.mandarin import MandarinReader

    return MandarinReader()


def command(text, seed):
    out = reader().speak(text, style="narration", seed=seed)
    c = out.ctrl.copy()
    c.n_samples = len(out.wav)
    validate(c)
    if pcm_hash(out.wav) != pcm_hash(speech(c, seed)):
        raise ValueError("Unexpected native reader")
    clean()
    return c


def path(r):
    if r["sp"] != "welt" or r["part"] not in corpus.PARTS:
        raise ValueError("Not a Welt transcript")
    return corpus.CACHE / "reader" / (r["uid"] + ".npz")


def load(r, check=False):
    from exp_20_pybot_larynx.larynx.synth import LarynxControl

    with np.load(path(r), allow_pickle=False) as f:
        if set(f.files) != set(FIELDS) | {"n", "digest", "seed", "version", "content"} or (
            str(f["version"]),
            str(f["content"]),
            int(f["seed"]),
        ) != (VERSION, r["content"], r["seed"]):
            raise ValueError("Stale reader command")
        c = LarynxControl(**{k: f[k] for k in FIELDS}, n_samples=int(f["n"]))
        digest = str(f["digest"])
    if check and pcm_hash(speech(c, r["seed"])) != digest:
        raise ValueError("Invalid reader checksum")
    return validate(c)


def extract(r):
    dest = path(r)
    if not dest.exists():
        c = command(r["text"], r["seed"])
        pack(
            dest,
            **{k: getattr(c, k) for k in FIELDS},
            version=VERSION,
            seed=r["seed"],
            n=c.n_samples,
            content=r["content"],
            digest=pcm_hash(speech(c, r["seed"])),
        )
    return load(r, True)


if __name__ == "__main__":
    corpus.verify()
    for r in corpus.rows(sp="welt"):
        c = extract(r)
        print(r["uid"], c.n_samples, float(np.median(c.f0_hz[c.voiced])), flush=True)
