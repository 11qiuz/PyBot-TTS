"""W68d. Factor amplitude normalization out of the boundary detector.

No input WAVs. Cross the old/new synthetic utterance with the two scalar
gains. Off-diagonal cells are floating-point measurements only: they can
exceed full scale, and are never published, limited or used for synthesis.
"""

from __future__ import annotations
import math
import numpy as np
from scipy.signal import lfilter
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.corpus import read
from ..c0_dynamics.render import configuration
from ..source_study import event_noise, local_engine, rests, room
from . import actor, corpus, cues, drama, panel, player, study as st, timing as t

NAME = "gain"
MODULES = (*t.MODULES, NAME)
RECORD = st.DOCS / "timing.json"


def tag(record=False):
    t.tag()
    return st.lock(NAME, MODULES, record, (RECORD,))


def raw(s, q):
    item = q.item
    src = item.src
    base = s.original
    z = local_engine.build(base, item, "both")
    y = room.before_room(room.poles(base, z, q.grid))
    cfg = src.cfg
    if len(y) > 64 and cfg.room_air_dbfs is not None:
        cells = event_noise.Cells.make(base, item)
        w = cells.white(src.seed + 991, 4)[: len(y)]
        pink = lfilter(
            [0.049922035, -0.095993537, 0.050612699, -0.004408786],
            [1.0, -2.494956002, 2.017265875, -0.522189400],
            w,
        )
        pink /= math.sqrt(float(np.mean(pink * pink)) + 1.0e-18)
        rms = math.sqrt(float(np.mean(y * y)) + 1.0e-18)
        y = y + (rms * (10.0 ** (cfg.room_air_dbfs / 20.0))) * pink
        if cfg.room_air_hpf_hz > 0:
            y = room.high(y, cfg.room_air_hpf_hz, 2)
    rms = float(np.sqrt(np.mean(y * y))) + 1.0e-9
    peak = float(np.max(abs(y)))
    level = configuration()
    gain = min(level.target_rms / rms, level.peak_limit / peak)
    return y, gain, bool(gain == level.peak_limit / peak)


def measure(item, y, p, diagonal):
    cuts = rests._locate(item, y, p.speech.rests)
    lengths = [k.right - k.left for k in cuts]
    digest = pcm_hash(rests._write(y, cuts, True).y) if diagonal else None
    return lengths, digest


def compare(sp, uid):
    a = corpus.setup(sp, drama.ALIAS.get(uid, uid))
    p = cues.compile_line(t.marked(uid))
    b = player.build(a, p.speech, p.lengths, voice=t.VOICE, marks=p.tones)
    s = b.session
    ref = actor.stage(a, s, actor.Style())
    poses = (ref, b.passage)
    sound = [raw(s, item) for item in poses]
    widths = {}
    pcm = {}
    expected = read(RECORD)["pcm"][st.key(sp, uid)]
    for i, (y, _, _) in enumerate(sound):
        for j, (_, g, _) in enumerate(sound):
            k = "ab"[i] + "ab"[j]
            widths[k], h = measure(poses[i].item, (y * g).astype(np.float32), p, i == j)
            if i == j:
                if h != expected[("anchor", "natural")[i]]:
                    raise ValueError("W68b not reproduced")
                pcm[k] = h
    return dict(
        pcm=pcm,
        widths=widths,
        db=float(20.0 * np.log10(sound[1][1] / sound[0][1])),
        peak=[x[-1] for x in sound],
        unsafe=bool(np.max(abs(sound[1][0] * sound[0][1])) >= 1.0),
    )


def stats(rows):
    x = {
        k: np.array(sum([q["widths"][k] for q in rows], [])) / 24.0
        for k in ("aa", "ab", "ba", "bb")
    }

    def paired(a, b):
        d = x[a] - x[b]
        return dict(
            count=int(np.sum(d != 0)), mean=float(np.mean(abs(d))), peak=float(np.max(abs(d)))
        )

    return dict(
        lines=len(rows),
        pauses=len(x["aa"]),
        paired=paired("aa", "bb"),
        gain_only=paired("aa", "ab"),
        voice_only=paired("aa", "ba"),
        voice_at_new=paired("ab", "bb"),
        gain_at_new=paired("ba", "bb"),
        peak_limited=np.sum([r["peak"] for r in rows], axis=0).tolist(),
        unsafe=sum(r["unsafe"] for r in rows),
        max_gain_db=max(abs(r["db"]) for r in rows),
    )


def summary(rows):
    return dict(
        statistics={
            sp: stats([r for r in rows if sp == "all" or r["sp"] == sp]) for sp in ("all", *st.SP)
        }
    )


def show(q):
    print(q["statistics"]["all"])


if __name__ == "__main__":
    panel.main(NAME, tag, t.CASES, compare, summary, show)
