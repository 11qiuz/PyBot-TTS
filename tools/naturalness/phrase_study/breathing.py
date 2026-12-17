"""W68a. Untied transient flow with fresh text-only calibration for each speaker."""

from __future__ import annotations
from dataclasses import fields
import io
import numpy as np
from ..c0_dynamics.control import HOP
from ..c0_dynamics.corpus import fingerprint, read
from ..c0_dynamics.public import pcm_hash
from ..c0_prediction.pitch_readout import alternate
from ..source_study import ear, local
from . import study as st, panel, player, breath, respire, strong_check

NAME = "breathing"
INDEX = st.DOCS / (NAME + ".json")
MODULES = (*strong_check.MODULES, "breath", "respire", NAME)
CASES = tuple((sp, "events") for sp in st.SP)
RMS = 0.135
FOLDER = st.REPO / "exp_20_pybot_larynx/expressive/acting"


def tag(record=False):
    strong_check.tag()
    return st.lock(
        NAME,
        MODULES,
        record,
        (ear.LIB, local.SOURCE, *(FOLDER / k for k in ("events.py", "phonation.py", "laugh.py"))),
    )


def file(sp):
    return st.CACHE / NAME / (st.key(sp, "voice") + ".npz")


def load(sp):
    from exp_20_pybot_larynx.expressive.acting.events import Resonances

    p = file(sp)
    h = read(INDEX)["calibration"][sp]["sha256"]
    if fingerprint(p) != h:
        raise ValueError("Changed resonance profile")
    with np.load(p, allow_pickle=False) as c:
        if set(c.files) != {f.name for f in fields(Resonances)}:
            raise ValueError("Unexpected profile")
        return Resonances(**{k: c[k] if k != "f0" else float(c[k]) for k in c.files})


def synth(sp):
    engine = player.Actor(() if sp == "welt" else local.source(sp))
    return breath.calibration(engine.base(breath.CARRIER, st.SEED))


def profile(sp, v):
    raw = io.BytesIO()
    np.savez_compressed(raw, **vars(v))
    st.write(file(sp), raw.getvalue())
    return dict(sha256=fingerprint(file(sp)), pitch=v.f0, bytes=file(sp).stat().st_size)


def check(y, cue):
    a = y.reshape(-1, HOP)
    if (
        y[0]
        or y[-1]
        or len(y) != cue.ms * 24
        or not np.isfinite(y).all()
        or np.max(abs(y)) >= 1.0
    ):
        raise ValueError("Sample integrity")
    p = np.convolve((a * a).mean(1), np.ones(8) / 8.0, mode="valid")
    peak = float(10 * np.log10(p.max() / RMS**2))
    want = breath.SPEC[cue.kind][-1] + 20.0 * np.log10(cue.strength)
    if abs(peak - want) > 1.0e-6:
        raise ValueError("Unintended event loudness")
    db, s, b = ear.spectrum(y, len(a))
    x = alternate(y, np.arange(len(a)) * HOP + HOP // 2)
    hot = db > -10.0
    return dict(
        peak=peak,
        above=float(np.max(abs(y))),
        strong=float(x.strength[hot].mean()),
        periodic=float(np.mean(x.pitch[hot] > 0)),
        hiss=float(np.mean(b[hot])),
        width=int(hot.sum()) * 5,
    )


def compare(sp, uid):
    v = synth(sp)
    calibration = profile(sp, v)
    pcm, scores = {}, {}
    for k, (ms, lo, hi, _) in breath.SPEC.items():
        for j, length in enumerate((lo, ms, hi)):
            seed = breath.address(st.SEED, 5, j, k)
            cue = breath.Cue(k, length)
            key = f"{k}_{length}"
            pcm[key] = {}
            scores[key] = {}
            for mode in respire.MODES:
                y = respire.emit(v, cue, seed, RMS, mode=mode)
                scores[key][mode] = check(y, cue)
                pcm[key][mode] = pcm_hash(y)
                if mode == "old" and not np.array_equal(y, breath.emit(v, cue, seed, RMS)):
                    raise ValueError("E25 reference varied")
            if np.any(respire.emit(v, breath.Cue(k, length, 0.0), seed, RMS)):
                raise ValueError("Silent event is audible")
    return dict(pcm=pcm, calibration=calibration, scores=scores)


def stats(data):
    return {
        k: {a: float(np.mean([v[k][a] for v in data])) for a in data[0][k]} for k in respire.MODES
    }


def summary(rows):
    summary = {}
    for sp in ("all", *st.SP):
        tab = [r for r in rows if sp == "all" or r["sp"] == sp]
        summary[sp] = {
            k: stats([v for r in tab for u, v in r["scores"].items() if u.startswith(k + "_")])
            for k in breath.SPEC
        }
    return dict(calibration={r["sp"]: r["calibration"] for r in rows}, stats=summary)


def show(q):
    for k, r in q["stats"]["all"].items():
        print(k, *[round(r[m]["strong"], 3) for m in respire.MODES])


if __name__ == "__main__":
    panel.main(NAME, tag, CASES, compare, summary, show)
