"""Make the four listening observations traceable to file hashes and time locations."""

from __future__ import annotations
import numpy as np
import soundfile as sf
from ..c0_dynamics.control import HOP, clean
from ..c0_dynamics.corpus import save, read, fingerprint
from ..c0_dynamics.public import pcm_hash, examples, load_public
from ..c0_dynamics.render import speech
from . import corpus, lingual, register, calibrate, accents, body, release, readout, shadows

INDEX = corpus.DOCS / "heard.json"


def heard(n):
    source = {1: "preview", 10: "oracle-audio", 16: "release-audio", 17: "release-audio"}[n]
    rows = read(corpus.DOCS / (source + ".json"))
    if n == 1:
        rows = rows["items"]
    info = next(z for z in rows if z["file"].startswith(f"{n:02}-"))
    path = corpus.DEST / info["file"]
    if fingerprint(path) != info["sha256"]:
        raise ValueError("Changed listening case")
    x, sr = sf.read(path, dtype="float64")
    if sr != 24000 or len(x) != info["frames"]:
        raise ValueError("Changed listening clock")
    signals = {}
    for take in info["takes"]:
        i = take["start"]
        y = x[i : i + take["frames"]].copy()
        if "output_sha256" in take and pcm_hash(y) != take["output_sha256"]:
            raise ValueError("Damaged take")
        signals[take["label"]] = y
    return info, signals


def question():
    text = heard(1)[0]["text"]
    ex = next(q for q in examples() if q.uid == "SSB02730124" and q.sp == "welt")
    c = load_public(ex, verify_pcm=True)
    w, b = lingual.landmarks(text, c)
    return ex, c, w, b


def summary(y, s, e, hz):
    a = readout.track(y, hz)
    mask = (a.t >= s * HOP) & (a.t < e * HOP)
    q = readout.Track(a.t[mask], a.f[mask], a.deep[mask], 1.0)
    p = readout.power(y, np.arange(s * HOP + 60, e * HOP, 120))

    def power(lo, hi):
        return 10 * np.log10(max(1e-18, float(np.sum(readout.band(p, lo, hi)))))

    mid = power(350, 2700)
    out = dict(
        start_ms=int(s * 5),
        end_ms=int(e * 5),
        measured=len(q.f),
        low=power(55, 190) - mid,
        presence=power(3000, 7300) - mid,
        dark=power(55, 400) - power(1200, 3800),
    )
    if len(q.f):
        out["hz"] = float(np.median(q.f))
        out.update(readout.locked(y, q))
    return out


def details(c, w, b, y):
    data = accents.peaks(c, y, b)
    out = []
    for i, (u, (a, m, k)) in enumerate(zip(w, b, strict=True)):
        v = c.voiced[m:k]
        z = data[i]
        d = {n: z[n] for n in ("level", "peak", "body", "bass", "tilt", "voice", "dip") if n in z}
        q = dict(
            char=u["hanzi"],
            tone=u["tone"],
            start_ms=int(5 * a),
            onset_ms=int(5 * (m - a)),
            duration_ms=int(5 * (k - a)),
            rime_ms=int(5 * (k - m)),
            **d,
        )
        if v.any():
            q.update(
                hz=float(np.median(c.f0_hz[m:k][v])),
                rd=float(np.median(c.rd[m:k][v])),
                ap=np.median(c.bap[m:k][v], 0).tolist(),
            )
        out.append(q)
    return out


def first():
    data, sounds = heard(1)
    ex, c, w, b = question()
    hz = calibrate.load("welt").hz
    checks = [speech(c, ex.seed), register.infer(c, ex.seed, calibrate.load("welt"))]
    assert [pcm_hash(y) for y in checks] == [z["input_sha256"] for z in data["takes"]]
    out = {}
    for k, y in sounds.items():
        d = details(c, w, b, y)
        groups = {}
        for a, j in [(0, 3), (3, 7), (0, 7), (7, 10), (10, 11)]:
            label = "".join(x["hanzi"] for x in w[a:j])
            groups[label] = summary(y, b[a, 0], b[j - 1, 2], hz)
        out[k] = dict(syllables=d, parts=groups)
    return out


def tempo():
    data, signals = heard(17)
    r = corpus.rows("probe", "welt")[0]
    s = r["seed"]
    c = corpus.load(r, True)
    w, b = lingual.load(r)
    check = [body.infer(c, s, "welt"), release.infer(c, s, w, b)]
    assert [pcm_hash(y) for y in check] == [z["input_sha256"] for z in data["takes"]]
    u = body.control(c, "welt")
    edges = lingual.project(b, c)
    out = dict(base=details(c, w, b, speech(c, s)))
    for k, y in signals.items():
        out[k] = details(u, w, edges, y)
    return out


def run():
    files = {str(i): heard(i)[0] for i in (1, 10, 16, 17)}
    _, sounds = heard(16)
    hz = calibrate.load("welt").hz
    reader = {k: readout.observe(y, hz)[0] for k, y in sounds.items()}
    z = shadows.pair(corpus.rows("probe", "welt")[2])
    jumps = np.diff(z.index)
    crossings = [
        dict(
            ms=int(5 * i),
            delta_ms=int(5 * jumps[i]),
            state=[bool(x) for x in z.mapped.voiced[i : i + 2]],
        )
        for i in np.flatnonzero((jumps > 3) | (jumps < 0))
    ]
    obj = dict(files=files, question=first(), timing=tempo(), reader=reader, motion=crossings)
    clean()
    if not INDEX.exists():
        save(INDEX, obj)
    if read(INDEX) != obj:
        raise ValueError("Changed feedback examples")
    print(len(crossings), list(reader))


if __name__ == "__main__":
    run()
