"""W74b. Reproduce earlier text stimuli, then independently regenerate all four cells."""

from __future__ import annotations
import argparse
import io
import numpy as np
import soundfile as sf
from ..c0_dynamics.control import HOP
from ..c0_dynamics.corpus import WORKSPACE, read, fingerprint
from ..c0_dynamics.public import pcm_hash
from ..register_study import playlist
from ..source_study import ear
from ..articulation_study import hear, contrast, cards
from . import study as st, material as ma, exchange as ex

NAME = "cross"
INDEX = st.DOCS / (NAME + "-audio.json")
DEPS = (*ma.DEPS, NAME, "exchange")
SIDE = WORKSPACE / "Downloads/121-Original"
OLD = WORKSPACE / "Downloads/PyBotTTS-Articulation/121-Cards.wav"
PATHS = (SIDE / "02-R52.wav", SIDE / "01-before.wav", OLD, SIDE / "03-tian.wav")
ORDER = (ex.OLD, ex.CLEAR, ex.FAST, ex.NEW)
U = "t_0_0"


def tag(record=False):
    if (
        ma.tag() != read(st.DOCS / "material-lock.json")["sha256"]
        or hear.tag() != read(hear.INDEX)["version"]
    ):
        raise ValueError("Changed test set")
    return st.lock(
        NAME,
        DEPS,
        record,
        (
            *PATHS,
            hear.INDEX,
            contrast.INDEX,
            cards.INDEX,
            st.DOCS / "material-lock.json",
            *(ma.file("welt", f"t_0_{i}") for i in range(4)),
        ),
    )


def readback(path, y):
    """Each y is synthesized again. Here x is an earlier generated stimulus, for verification only."""
    x, sr = sf.read(io.BytesIO(path.read_bytes()), dtype="float64")
    if sr != 24000 or x.ndim != 1 or sf.info(path).subtype != "PCM_24":
        raise ValueError("Comparison format")
    offset = 0
    rows = []
    cuts = []
    for i, v in enumerate(y):
        if i:
            if np.any(x[offset : offset + playlist.GAP]):
                raise ValueError("Audible separator")
            offset += playlist.GAP
        clip = x[offset : offset + len(v)]
        a = v.astype(float)
        g = float((a @ clip) / (a @ a))
        error = float(np.max(abs(a * g - clip)))
        if not 0 < g < 2 or error > 2.0**-21:
            raise ValueError(f"Changed reading {path}/{i} {error}")
        rows.append(
            dict(
                gain=g,
                max_abs=error,
                start=offset,
                frames=len(v),
                input=pcm_hash(v),
                clip=pcm_hash(clip),
            )
        )
        cuts.append(clip)
        offset += len(v)
    if offset != len(x):
        raise ValueError("Trailing speech")
    return cuts, dict(file=path.name, sha256=fingerprint(path), takes=rows)


def generate(z, arm, hold):
    if arm == "joint":
        t, _, _ = contrast.edit(z.current, [5], "joint")
        return t, ex.render(t.src, 1)
    clock = int(arm[0])
    if clock not in hold:
        hold[clock] = ex.pair(z, "welt", clock)
    item = hold[clock].item(arm)
    return item, ex.render(item.src, int(arm[-1]))


def features(t, y, k, hz):
    a, m, b = map(int, t.spans[k])
    c = t.src.control
    v = c.voiced
    f = ear.pitch(y, len(v), hz)
    ix = np.flatnonzero(v[m:b]) + m
    unit = y[a * HOP : b * HOP].astype(float)
    weight = unit**2
    lev = playlist.active(y)

    def db(p, q):
        return float(10 * np.log10(np.mean(y[p * HOP : q * HOP].astype(float) ** 2) / lev**2))

    return dict(
        onset_ms=5 * (m - a),
        rime_ms=5 * (b - m),
        voiced_ms=len(ix) * 5,
        detected_ms=int(5 * (f[m:b] > 0).sum()),
        pitch_hz=float(np.median(c.f0_hz[ix])),
        initial_db=db(a, m),
        rime_db=db(m, b),
        centroid_ms=float(np.average(np.arange(len(weight)) + 0.5, weights=weight) / 24.0),
    )


def build(check):
    waves = {k: [] for k in (ex.OLD, ex.NEW, "joint")}
    focus = {}
    report = {}
    for i in hear.ORDER:
        u = "t_0_" + str(i)
        z = ma.decode(ma.file("welt", u))
        holder = {}
        actual = ma.describe(z, "welt", u)
        for arm in (*ORDER, "joint") if u == U else waves:
            t, y = generate(z, arm, holder)
            if arm != "joint":
                ex.check(y, arm, actual)
            elif pcm_hash(y) != read(contrast.INDEX)["pcm"][st.key("welt", u)]["joint"]:
                raise ValueError("Changed articulation")
            if arm in waves:
                waves[arm].append(y)
            if u == U:
                focus[arm] = (t, y)
                report[arm] = features(t, y, 5, float(z.data["center"]))
    b, j = focus[ex.NEW][0], focus["joint"][0]
    if not np.array_equal(b.spans, j.spans) or not np.array_equal(
        b.src.control.f0_hz, j.src.control.f0_hz
    ):
        raise ValueError("Not the same articulation clock")
    cuts = []
    results = []
    for p, w in zip(PATHS, (*waves.values(), [v[1] for v in waves.values()]), strict=True):
        x, d = readback(p, w)
        results.append(d)
        cuts.append(x)
    if not all(np.array_equal(cuts[i][1], q) for i, q in enumerate(cuts[-1])):
        raise ValueError("Not exact side stimuli")
    file = playlist.publish(
        st.DEST,
        "125-Cross",
        ORDER,
        [focus[k][1] for k in ORDER],
        sp="welt",
        uid=U,
        text=ma.CASES[U]["text"],
        only_check=check,
    )
    return dict(files=[file], side=results, report=report)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    h = tag(a.task == "record")
    print(h, flush=True)
    if a.task in ("run", "report"):
        if a.task == "report" and not INDEX.exists():
            raise FileNotFoundError(INDEX)
        if a.task == "run":
            st.DEST.mkdir(parents=True, exist_ok=True)
        data = build(a.task == "report")
        st.preserve(INDEX, dict(version=h, **data))
        print(data["files"][0]["sha256"])
        print(data["report"])


if __name__ == "__main__":
    main()
