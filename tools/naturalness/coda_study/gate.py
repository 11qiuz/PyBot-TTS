"""W81a. Isolate the binary release gate from continuous breath, depth and voice color."""

from __future__ import annotations
import argparse
from contextlib import contextmanager
from functools import lru_cache
import sys
from unittest.mock import patch

import numpy as np
from ..c0_dynamics.corpus import read, fingerprint
from ..c0_dynamics.control import stream, clean
from ..segment_study import material as ma, low
from ..articulation_study import instructions
from . import study as st, trail

NAME = "gate"
INDEX = st.DOCS / (NAME + ".json")
DEPS = (*trail.DEPS, NAME)
ROWS = {**ma.CASES, **low.ROWS}
CONDITIONS = ("base", "middle", "shallow", "both", "up")


def tag(record=False):
    if trail.tag() != read(trail.INDEX)["version"]:
        raise ValueError("Trail drift")
    return st.lock(NAME, DEPS, record, (ma.INDEX, low.INDEX, trail.INDEX))


@contextmanager
def tracing(on, record):
    if not on:
        yield
        return
    names = set()

    def trace(frame, event, value):
        if event == "call":
            name = frame.f_globals.get("__name__", "")
            if name.startswith(
                (
                    "exp_20_pybot_larynx.rules.nasals",
                    "exp_20_pybot_larynx.multilingual.native_rules",
                    "pybot_cyber_larynx._release",
                )
            ):
                names.add(name + "." + frame.f_code.co_name)

    old = sys.getprofile()
    try:
        sys.setprofile(trace)
        yield
    finally:
        sys.setprofile(old)
        record["calls"] = sorted(names)


def scale(b, d):
    return 0.22 + 0.74 * b + 0.18 * d


def observe(person, s, u):
    from pybot_cyber_larynx import _release as rel, _connected as core

    release, soften = core.release, rel._soften
    row = ROWS[u]
    k = row["index"]
    notes = {}
    loc = {}

    def wrap(c, r, dt, hz, rate, breath, spread, seed):
        if notes or row["seed"] != seed:
            raise ValueError("Unexpected release")
        loc.update(span=tuple(map(int, r.spans[k])))
        notes.update(
            breath=float(breath),
            depth=float(np.clip(np.log2(210.0 / hz) / 0.98, 0.0, 1.0)),
            center=float(hz),
        )
        return release(c, r, dt, hz, rate, breath, spread, seed)

    def hook(c, w, reduced, end, level):
        _, a, b = loc["span"]
        v = c.voiced[a:b].copy()
        q = c.copy()
        soften(q, w, reduced, end, np.zeros_like(level))
        if not np.array_equal(q.voiced, c.voiced):
            raise ValueError("Continuous arm should preserve voicing")
        breath, depth = notes["breath"], notes["depth"]
        factors = dict(
            base=(breath, depth),
            middle=(0.50, depth),
            shallow=(breath, 0.0),
            both=(0.50, 0.0),
            up=(1.0, 1.0),
        )
        losses = {}
        for key, p in factors.items():
            g = c.copy()
            amp = scale(*p) / scale(breath, depth)
            soften(g, w * amp, reduced, end, level)
            losses[key] = int(np.sum(v & ~g.voiced[a:b])) * 5
        soften(c, w, reduced, end, level)
        survived = c.voiced[a:b]
        cut = np.flatnonzero(v & ~survived) + a
        if losses["base"] != len(cut) * 5:
            raise ValueError("Binary gate mismatch")
        keep = np.flatnonzero(c.voiced)
        if not np.array_equal(q.bap[keep], c.bap[keep]):
            raise ValueError("Continuous arm changed other frames")
        notes.update(
            losses=losses, cut=cut.tolist(), pitch=q.f0_hz[cut].tolist(), air=q.bap[cut].tolist()
        )

    with tracing(u == "t_0_0", notes), patch.object(core, "release", wrap), patch.object(
        rel, "_soften", hook
    ):
        z = ma.observe(person, s, u)
    expected = low.samples() if u in low.ROWS else ma.info()
    ref = expected[st.key(s, u)]
    d = ma.describe(z, s, u)
    if any(d[n] != ref[n] for n in ("pcm", "r52", "head", "tail", "actual")):
        raise ValueError("Changed synthesis")
    if not np.array_equal(loc["span"], z.data["grid"][k]):
        raise ValueError("Clock drift")
    orig, _ = trail.data(s, u)
    for stage in ("blend", "pre", "r52"):
        for n in ("voiced", "bap", "f0_hz", "log_env"):
            if not np.array_equal(getattr(z.fields[stage], n), getattr(orig.fields[stage], n)):
                raise ValueError("Changed controls")
    return dict(**notes, pcm=d["pcm"], r52=d["r52"])


def path(sp, u):
    return st.CACHE / NAME / (st.key(sp, u) + ".json")


@lru_cache(maxsize=1)
def manifest():
    return read(INDEX)["cases"]


def fetch(sp, u):
    p = path(sp, u)
    if fingerprint(p) != manifest()[st.key(sp, u)]:
        raise ValueError("Changed release")
    return read(p)


def batch(job):
    sp, task, h = job
    person = None
    result = []
    with patch.object(ma, "CASES", ROWS):
        for u in ROWS:
            p = path(sp, u)
            if task != "run" and not p.is_file():
                raise FileNotFoundError(p)
            if task == "live" or not p.is_file():
                if person is None:
                    person = instructions.enroll(sp)
                d = observe(person, sp, u)
                st.preserve(p, dict(version=h, sp=sp, uid=u, **d))
                clean()
            q = read(p)
            if (q["version"], q["sp"], q["uid"]) != (h, sp, u):
                raise ValueError("Gate data drift")
            result.append(q)
            if len(result) % 12 == 0:
                print(sp, len(result), flush=True)
    return result


def analyze(rows):
    groups = {}
    for person in st.SP:
        rr = [q for q in rows if q["sp"] == person]
        features = {k: list(sorted(set(q[k] for q in rr))) for k in ("depth", "breath", "center")}
        d = {key: np.asarray([q["losses"][key] for q in rr], float) for key in CONDITIONS}
        b, m, s, t = [d[k] for k in CONDITIONS[:4]]
        groups[person] = dict(
            **features,
            mean={k: float(v.mean()) for k, v in d.items()},
            affected={k: int(np.sum(v > 0)) for k, v in d.items()},
            breath_term=float(0.5 * np.mean(b - m + s - t)),
            depth_term=float(0.5 * np.mean(b - s + m - t)),
            interaction=float(np.mean(b - m - s + t)),
            trace=next(q["calls"] for q in rr if "calls" in q),
        )
    return groups


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "verify", "run", "live", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    h = tag(a.task == "record")
    print(h, flush=True)
    if a.task in ("run", "report", "live"):
        if a.task != "run" and not INDEX.is_file():
            raise FileNotFoundError(INDEX)
        rows = [q for g in stream(batch, [(s, a.task, h) for s in st.SP], a.workers) for q in g]
        groups = analyze(rows)
        cases = {st.key(q["sp"], q["uid"]): fingerprint(path(q["sp"], q["uid"])) for q in rows}
        st.preserve(INDEX, dict(version=h, cases=cases, groups=groups))
        for k, v in groups.items():
            print(k, v["affected"], v["mean"])


if __name__ == "__main__":
    main()
