"""Cache numeric controls of the two searches without any waveform or oscillator data."""

from __future__ import annotations
from dataclasses import fields
from types import SimpleNamespace
from functools import lru_cache
import json
import numpy as np
from ..c0_dynamics.public import FIELDS
from ..c0_dynamics.control import pack, HOP, clean
from . import corpus, tracer

ROOT = corpus.CACHE / "decisions"
REFERENCE = ROOT / "profile.npz"
VERSION = corpus.VERSION


def path(r):
    if r["sp"] != "welt" or r not in corpus.rows(sp="welt"):
        raise ValueError("Unknown case")
    return ROOT / (r["uid"] + ".npz")


def refdata(ref):
    args = {}
    for k, v in vars(ref).items():
        if k == "motion":
            args.update({"m" + str(i): x for i, x in enumerate(v)})
        elif k == "context":
            args.update({"ctx_" + a: x for a, x in vars(v).items()})
        else:
            args[k] = v
    return args


@lru_cache(maxsize=1)
def shared():
    from pybot_cyber_larynx._connected import Context, Reference

    with np.load(REFERENCE, allow_pickle=False) as z:
        if str(z["version"]) != VERSION:
            raise ValueError("Changed enrollment")
        ref = {k: z[k] for k in ("shape", "level", "pitch", "frames", "noise")}
        ctx = Context(**{f.name: z["ctx_" + f.name] for f in fields(Context)})
        return Reference(
            context=ctx,
            **ref,
            motion=tuple(z["m" + str(i)] for i in range(3)),
            pitch_range=float(z["pitch_range"]),
            breath=float(z["breath"]),
        )


def write(t, r):
    if not REFERENCE.exists():
        pack(REFERENCE, version=VERSION, **refdata(t.ref))
    pooled = refdata(shared())
    if any(not np.array_equal(pooled[k], x) for k, x in refdata(t.ref).items()):
        raise ValueError("Voice model changed")
    args = {
        k: getattr(t, k)
        for k in ("hz", "rate", "seed", "full", "vowel", "accent", "stress", "steps")
    }
    args.update({"a_" + k: v for k, v in vars(t.aligned).items() if k != "control"})
    args.update({"t_" + k: v for k, v in vars(t.track).items()})
    c = t.aligned.control
    args.update({"c_" + k: getattr(c, k) for k in FIELDS})
    args["n"] = c.n_samples if c.n_samples is not None else len(c.voiced) * HOP
    units = [
        dict(
            hanzi=str(u["hanzi"]),
            tone=int(u["tone"]),
            onset=str(u["onset"]),
            final=str(u["final"]),
            is_func_word=bool(u["is_func_word"]),
            is_word_final=bool(u["is_word_final"]),
        )
        for u in t.reading.units
    ]
    pack(
        path(r),
        version=VERSION,
        content=r["content"],
        units=json.dumps(units),
        spans=np.array(t.reading.spans, int),
        clock=t.reading.control.voiced,
        **args,
    )


def load(r):
    from pybot_cyber_larynx._connected import Track, Aligned
    from exp_20_pybot_larynx.larynx.synth import LarynxControl

    with np.load(path(r), allow_pickle=False) as z:
        if (
            str(z["version"]) != VERSION
            or str(z["content"]) != r["content"]
            or int(z["seed"]) != r["seed"]
        ):
            raise ValueError("Unrecognized text clock")
        c = LarynxControl(**{k: z["c_" + k] for k in FIELDS}, n_samples=int(z["n"]))
        a = Aligned(
            control=c, **{q.name: z["a_" + q.name] for q in fields(Aligned) if q.name != "control"}
        )
        b = Track(**{q.name: z["t_" + q.name] for q in fields(Track)})
        reading = SimpleNamespace(
            units=json.loads(str(z["units"])),
            spans=z["spans"].tolist(),
            control=SimpleNamespace(voiced=z["clock"]),
        )
        return tracer.Trace(
            int(z["seed"]),
            reading,
            a,
            b,
            shared(),
            float(z["hz"]),
            float(z["rate"]),
            z["steps"],
            z["accent"],
            z["stress"],
            z["vowel"],
            z["full"],
        )


def extract(r):
    if not path(r).exists():
        t, orig = tracer.capture(r)
        tracer.verify(t, orig)
        write(t, r)
    q = load(r)
    tracer.verify(q, corpus.load(r, True))
    clean()
    return tracer.events(q)


if __name__ == "__main__":
    for s in ("probe", "enroll", "eval"):
        for r in corpus.rows(s, "welt"):
            m = extract(r)
            print(r["uid"], m["n"], round(m["same"], 3), flush=True)
