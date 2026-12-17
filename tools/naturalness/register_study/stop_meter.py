"""Use a frozen acoustic readout on previously generated examples and new plain-text pairs."""

from __future__ import annotations
from functools import lru_cache
import numpy as np
from ..c0_dynamics.corpus import read
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.render import speech
from ..c0_prediction.audit_audio import samples
from . import (
    stop_air as sa,
    dental_fit,
    dentals,
    source_test,
    open_controls,
    trace_cache,
    lingual,
    body,
    accents,
    corpus,
    upstream,
    pulse_text,
    playlist,
    interval_audio,
    motion_response,
    inflection as inf,
    budget_test,
)


@lru_cache(maxsize=1)
def models():
    return read(dental_fit.MODEL)["models"]


def marks(y, spans):
    out = {}
    for mode, items in models().items():
        table = sa.bands(y, mode == "check")
        vals, detail = sa.measure(table, spans)
        out[mode] = dict(
            values=vals, window=detail, score={k: sa.score(vals, v) for k, v in items.items()}
        )
    return out


def flatten(d):
    out = {}
    for key, record in d.items():
        pre = "alt_" if key == "check" else ""
        for vals in ("values", "score"):
            out.update({pre + k: x for k, x in record[vals].items()})
    return out


def versions(c, s, w, b):
    yield "r52", speech(c, s), b
    t = lingual.project(b, c)
    yield "w3", body.infer(c, s, "welt"), t
    a = inf.initialize(c, s, w, b)
    yield "plan", budget_test.render(inf.adjusted(a, w, inf.TRIALS["base"]), "bands"), a.t


def cuts(record):
    path = playlist.check(corpus.DEST, record)
    data = samples(path, record["frames"])
    return {x["label"]: data[x["start"] : x["start"] + x["frames"]] for x in record["takes"]}


def heard():
    r = corpus.rows("probe", "welt")[2]
    c = corpus.load(r, True)
    w, b = lingual.load(r)
    j = 17
    donor = read(dentals.INDEX)["donor"]
    spans = donor["spans"]
    y = source_test.audio(donor)
    inputs = source_test.commands(source_test.analyse(y), donor)
    s = r["seed"]
    output = {}

    def record(name, y, span, v=None):
        p = np.asarray(span, int)
        row = marks(y, p)
        row["timing"] = p.tolist()
        if v is not None:
            a, m, k = p[-1]
            row["voicing"] = "".join("+" if x else "-" for x in v[a:k])
        output[name] = row

    record("donor", y, spans)
    for k in ("store", "store105", "c0"):
        record("donor_" + k, speech(inputs[k], s), spans, inputs[k].voiced)
    for k, ctrl, t in upstream.stages(r, c, w, b, trace_cache.load(r)):
        record(k, speech(ctrl, s), t[j - 1 : j + 1], ctrl.voiced)
    ref = open_controls.load(r)
    ix = accents.align(ref, body.control(c, "welt"), lingual.project(b, c), "bands")[0]
    record("mic", corpus.reference(r), ix[j - 1 : j + 1], ref.voiced)
    record("c0", speech(ref, s), ix[j - 1 : j + 1], ref.voiced)
    for k, y in cuts(read(motion_response.INDEX)[0]).items():
        record("20_" + k, y, ix[j - 1 : j + 1], ref.voiced)
    a, q = pulse_text.build(c, s, w, b)
    pieces = read(interval_audio.INDEX)[0]
    for k, y, t in versions(c, s, w, b):
        if k == "plan" and pcm_hash(y) != pieces["takes"][0]["input_sha256"]:
            raise ValueError("Baseline changed")
        record(k, y, t[j - 1 : j + 1])
    waves = cuts(pieces)
    diffs = {}
    for k, y in waves.items():
        loc = a.t[j - 1 : j + 1]
        record("47_" + k, y, loc, q.src.control.voiced)
        start, stop = sa.support(loc)[:2]
        region = slice(start * 24, stop * 24)
        base = waves["base"][region]
        v = y[region]
        g = (v @ base) / (base @ base)
        relative = float(np.linalg.norm(v - g * base) / np.linalg.norm(base))
        diffs[k] = dict(relative=relative, gain=float(g))
    return dict(items=output, relative=diffs)
