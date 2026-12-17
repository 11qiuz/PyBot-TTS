"""W32a. Same TRAIN transition and timing, before and after storage and pitch changes."""

from __future__ import annotations
import argparse
import numpy as np
from ..c0_dynamics.control import analyse, stream, clean
from ..c0_dynamics.corpus import fingerprint
from ..c0_dynamics.render import speech
from ..c0_dynamics.public import pcm_hash
from ..zh_p9_trajectory import decode
from ..zh_p9_trajectory_index import VOICE, pack, unpack
from . import loops as lp, interband as ib, source_pairs as sp, corpus, stats, upstream, spoken_test
from .freeze import lock

NAME = "source_test"
ROOT = corpus.CACHE / NAME
STEPS = (
    ("c0", "mic"),
    ("store", "mic"),
    ("store", "c0"),
    ("c105", "c0"),
    ("store105", "c105"),
    ("store105", "store"),
    ("store105", "store210"),
    ("mel105", "c105"),
    ("store105", "mel105"),
)
KEYS = ("timing", "rate", "sweep", "rel", "cross", "low", "dip", "peak", "path")
PRIMARY = tuple((a, b, k) for a, b in STEPS for k in KEYS[:4])
EXTRA = tuple(
    (a, b, k)
    for a, b in (*STEPS, ("store105", "mic"), ("store150", "store210"), ("c105", "mic"))
    for k in (*KEYS, "err_rate", "err_multi", "err_wide", "err_sweep")
    if (a, b, k) not in PRIMARY
)


def verify(record=False):
    return lock(
        NAME,
        {"a": upstream.verify()},
        ("source_pairs", "source_test"),
        record=record,
        observed=ROOT.exists(),
        extras=(sp.INDEX, VOICE / "frames.npy", VOICE / "units.npz"),
    )


def audio(r):
    from exp_v15_bznsyp_tts.index_bznsyp_v15 import read_bznsyp_wav_24k

    p = sp.path(r["key"])
    if p.resolve() != p or fingerprint(p) != r["source"]:
        raise ValueError("Changed TRAIN recording")
    return read_bznsyp_wav_24k(p)


def commands(c, r):
    from exp_20_pybot_larynx.clone.profile import log_env_to_mel_dct

    n = c.n_samples
    bank = sp.voice().frames[r["start"] : r["end"]]
    if len(bank) != len(c.voiced):
        raise ValueError("Frame clock disagreement")
    dct = log_env_to_mel_dct(c.log_env, n_dim=80)
    db = 10 * np.log10(1.0e-15 + np.mean(np.exp(2 * c.log_env), 1))
    x = np.column_stack((c.f0_hz, db, c.bap, dct)).astype(np.float16)
    stored = pack(x)
    if not np.array_equal(stored, bank):
        raise ValueError("Source-to-bank mismatch " + r["key"])
    m = decode(x[:, :72].astype(float))
    p = decode(unpack(bank).astype(float))
    m.n_samples = p.n_samples = n
    out = dict(
        c0=c, store=p, c105=upstream.fixed(c), store105=upstream.fixed(p), mel105=upstream.fixed(m)
    )
    for hz in (150, 210):
        q = p.copy()
        q.f0_hz[q.voiced] = float(hz)
        out["store" + str(hz)] = q
    return out


def observe(y, n, items, real=False):
    z = lp.observe(y, n, real)
    data = []
    for q in items:
        w = [dict(punctuation="", onset=""), dict(punctuation="", onset=q["onset"])]
        t = np.array(q["span"], int)
        e = ib.observations(w, lp.Reading(z, t))
        e.values["rate"] = ib.precise(y, t, w, real)
        data.append(e)
    return ib.Events(
        {k: np.concatenate([d.values[k] for d in data], 0) for k in data[0].values},
        np.concatenate([e.length for e in data]),
        np.array([q["right"] for q in items]),
    )


def measure(r, tag):
    y = audio(r)
    c = analyse(y)
    inputs = commands(c, r)
    ref = observe(y, len(c.voiced), r["items"], True)
    scores = {"mic": ib.scores(ref, ref)}
    hashes = {}
    traces = {"mic": {k: ref.values[k].tolist() for k in KEYS}}
    for k, x in inputs.items():
        z = speech(x, r["seed"])
        hashes[k] = pcm_hash(z)
        measured = observe(z, len(c.voiced), r["items"])
        scores[k] = ib.scores(ref, measured)
        traces[k] = {j: measured.values[j].tolist() for j in KEYS}
    clean()
    return dict(
        uid=r["uid"],
        source=r["source"],
        sp=r["sp"],
        part=r["part"],
        version=tag,
        scores=scores,
        hashes=hashes,
        traces=traces,
    )


def run(tag, workers, report):
    rows = sp.rows()
    records = []
    for obs in stream(spoken_test.one, [(r, tag, report, ROOT, measure) for r in rows], workers):
        records.append(obs)
        if len(records) % 10 == 0 or len(records) == len(rows):
            print(len(records), len(rows), flush=True)
    summary = stats.describe(records, PRIMARY, EXTRA)
    by_event = {}
    for k in records[0]["traces"]:
        mapping = {}
        for r, item in zip(rows, records, strict=True):
            if r["uid"] != item["uid"]:
                raise ValueError("Row order changed")
            for i, p in enumerate(r["items"]):
                key = str(p["right"])
                if key in mapping:
                    raise ValueError("Repeated transition")
                mapping[key] = [item["traces"][k][m][i] for m in KEYS]
        by_event[k] = mapping
        print(k, *[round(summary["means"][k][m], 3) for m in KEYS[:5]])
    summary.update(
        version=tag, events=by_event, columns=KEYS, pcm={r["uid"]: r["hashes"] for r in records}
    )
    stats.export(NAME, records, summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("record", "verify", "run", "report"))
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    tag = verify(a.task == "record")
    print(tag, flush=True)
    if a.task in ("run", "report"):
        run(tag, a.workers, a.task == "report")
