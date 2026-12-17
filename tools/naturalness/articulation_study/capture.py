"""W70c. A reusable offline split before the speaker clock changes.

The cached arrays are planned controls, never audio, residuals or phase.
Frames have already been computed by the text engine. An inline observer
only exists in an isolated research process and is restored on exceptions.
"""

from __future__ import annotations
import argparse
import io
from unittest.mock import patch
import numpy as np
from ..c0_dynamics.public import FIELDS, pcm_hash
from ..c0_dynamics.control import stream, HOP, clean, validate
from ..c0_dynamics import excitation
from ..c0_dynamics.corpus import read, fingerprint
from ..harmonic_study import examples as ex
from ..phrase_study import lines
from ..source_study import local
from . import study as st, taps, clocks, mapping

NAME = "capture"
INDEX = st.DOCS / (NAME + ".json")
DEPS = (*mapping.DEPS, NAME)
NAMES = ("native", "aligned", "blend", "pre")
BEFORE = ("voiced", "f0_hz", "bap")


def file(sp, uid):
    return st.CACHE / NAME / (st.key(sp, uid) + ".npz")


def tag(record=False):
    return st.lock(NAME, DEPS, record, (*mapping.inputs(), local.SOURCE))


def live(sp, uid, voice):
    from pybot_cyber_larynx import _release

    old = _release._soften
    out = {}

    def softened(c, *args):
        if out:
            raise ValueError("Multiple releases")
        for k in BEFORE:
            out["before_" + k] = getattr(c, k).copy()
        return old(c, *args)

    with patch.object(_release, "_soften", softened):
        a, c, s, g, tr, _, dt, _ = taps.observe(sp, uid, voice)
    if not out or not np.array_equal(out["before_voiced"], c["blend"].voiced):
        raise ValueError("Release mask")
    if not np.array_equal(tr, mapping.alignment(sp, uid)[0]):
        raise ValueError("Actual clock changed")
    out.update(seed=s, grid=g, exact=tr, dt=dt)
    for name in NAMES:
        for k in FIELDS:
            out[name + "_" + k] = getattr(c[name], k)
    data = io.BytesIO()
    np.savez_compressed(data, **out)
    return data.getvalue()


def decode(path):
    from exp_20_pybot_larynx.larynx.synth import LarynxControl

    with np.load(path, allow_pickle=False) as f:
        a = {k: f[k] for k in f.files}
    n = len(a["dt"]) * HOP
    c = {
        name: validate(LarynxControl(n_samples=n, **{k: a[name + "_" + k] for k in FIELDS}))
        for name in NAMES
    }
    return c, a


def wave(c, s):
    return ex.render(excitation.prepare(c, int(s)))


def batch(job):
    sp, h, action = job
    voice = None
    records = {}
    for s, u in clocks.CASES:
        if s != sp:
            continue
        p = file(s, u)
        if action == "live" or (not p.exists() and action == "run"):
            if s != "welt" and voice is None:
                voice = lines.enroll(s)
            y = live(s, u, voice)
            if action == "live" and not p.exists():
                raise FileNotFoundError(p)
            st.write(p, y)
        c, a = decode(p)
        key = st.key(s, u)
        if not np.array_equal(a["exact"], mapping.alignment(s, u)[0]):
            raise ValueError("Stale recording")
        pcm = mapping.prior()["pcm"][key]
        if pcm:
            for k, v in c.items():
                if pcm_hash(wave(v, a["seed"])) != pcm[k]:
                    raise ValueError("Tap changed " + key + " " + k)
        loss = a["before_voiced"] & ~c["pre"].voiced
        records[key] = dict(
            version=h, file=fingerprint(p), frames=len(loss), lost=int(loss.sum())
        )
        clean()
        print(s, u, records[key]["lost"], flush=True)
    return records


def load(sp, uid):
    p = file(sp, uid)
    if fingerprint(p) != read(INDEX)["cases"][st.key(sp, uid)]["file"]:
        raise ValueError("Unregistered branch")
    return decode(p)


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
        jobs = [(s, h, a.task) for s in st.SP]
        rows = {k: v for q in stream(batch, jobs, a.workers) for k, v in q.items()}
        st.preserve(INDEX, dict(version=h, cases=rows))
        print(len(rows), sum(r["lost"] for r in rows.values()))


if __name__ == "__main__":
    main()
