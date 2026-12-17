"""W70d. Exact 2^4 decomposition of the first change of speaker."""

from __future__ import annotations
from math import comb
import numpy as np
from ..c0_dynamics.control import split, validate
from ..c0_dynamics.public import FIELDS, pcm_hash
from ..c0_dynamics.corpus import read
from . import study as st, clocks, panel, mapping, capture, meter, trace

NAME = "factor"
DIMS = ("pitch", "shape", "energy", "source")
MASKS = tuple(range(16))
INDEX = st.DOCS / (NAME + ".json")


def tag(record=False):
    if capture.tag() != read(capture.INDEX)["version"]:
        raise ValueError("Bad branch")
    return st.lock(NAME, (*capture.DEPS, NAME), record, (*mapping.inputs(), capture.INDEX))


def cross(a, b, mask):
    if not np.array_equal(a.voiced, b.voiced) or mask not in MASKS or a.n_samples != b.n_samples:
        raise ValueError("Different clocks")
    c = (b if mask & 8 else a).copy()
    c.f0_hz = (b if mask & 1 else a).f0_hz.copy()
    shape = b if mask & 2 else a
    energy = b if mask & 4 else a
    if shape is energy:
        c.log_env = shape.log_env.copy()
    else:
        amp, _ = split(energy.log_env)
        _, x = split(shape.log_env)
        c.log_env = amp[:, None] + x
    return validate(c)


def test(sp, uid):
    key = st.key(sp, uid)
    original = mapping.prior()["pcm"][key]
    if not original:
        return dict(pcm={}, items=[])
    ctrl, meta = capture.load(sp, uid)
    a, b = ctrl["native"], ctrl["aligned"]
    spans = meta["grid"]
    items = [
        dict(index=i, rime=w["rime"], name=w["hanzi"], scores=[])
        for i, w in enumerate(mapping.measurements(sp, uid))
        if w["rime"] in ("ian", "ie")
    ]
    pcm = {}
    for mask in MASKS:
        c = cross(a, b, mask)
        y = capture.wave(c, meta["seed"])
        sign = pcm_hash(y)
        pcm[f"{mask:04b}"] = sign
        if mask in (0, 15):
            z, n = (a, "native") if mask == 0 else (b, "aligned")
            if sign != original[n] or any(
                not np.array_equal(getattr(c, t), getattr(z, t)) for t in FIELDS
            ):
                raise ValueError("Changed endpoint")
        for item in items:
            x = meter.score(meter.observe(y, spans[item["index"]]), trace.data()["models"])
            item["scores"].append([x[k] for k in trace.MODES])
    return dict(pcm=pcm, items=items)


def shapley(x):
    if x.shape[-2] != 16:
        raise ValueError("Unbalanced comparison")
    out = []
    for d in range(4):
        val = sum(
            (x[..., i | (1 << d), :] - x[..., i, :]) / (4 * comb(3, i.bit_count()))
            for i in MASKS
            if not i & (1 << d)
        )
        out.append(val)
    z = np.stack(out, axis=-2)
    if not np.allclose(z.sum(axis=-2), x[..., -1, :] - x[..., 0, :], atol=1e-10, rtol=0):
        raise ValueError("Unaccounted interaction")
    return z


def estimates(q):
    # Resample complete texts. Tokens in one sentence may be correlated.
    code = [r for r in q if r["items"]]
    refs = [j for j, r in enumerate(code) for _ in r["items"]]
    group = np.array([w["rime"] == "ian" for r in code for w in r["items"]])
    x = np.array([w["scores"] for r in code for w in r["items"]])
    rng = np.random.default_rng(70361)
    counts = rng.multinomial(len(code), np.full(len(code), 1 / len(code)), 3000)[:, refs]
    counts = counts[(counts[:, group].sum(1) > 0) & (counts[:, ~group].sum(1) > 0)]

    def contrast(w):
        a = w * group[None, :]
        b = w * (~group)[None, :]
        v = a / a.sum(1, keepdims=True) - b / b.sum(1, keepdims=True)
        return np.einsum("rn,nsp->rsp", v, x)

    delta = contrast(np.ones((1, len(x))))[0]
    bootstrap = shapley(contrast(counts))
    d = shapley(delta)
    aucs = [[trace.auc(u[group], u[~group]) for u in x[:, i, :].T] for i in MASKS]
    return dict(
        n=int(len(group)),
        texts=len(code),
        contrast=delta.tolist(),
        auc=aucs,
        terms=d.tolist(),
        interval=np.percentile(bootstrap, [2.5, 97.5], axis=0).tolist(),
        draws=len(bootstrap),
    )


def summary(rows):
    groups = {
        s: estimates([r for r in rows if r["sp"] == s and r["uid"] != clocks.ORIG]) for s in st.SP
    }
    special = {}
    for r in rows:
        if (r["sp"], r["uid"]) in clocks.SKY:
            key = st.key(r["sp"], r["uid"])
            k = trace.prior()["tracked"][key]["k"]
            z = next(w["scores"] for w in r["items"] if w["index"] == k)
            special[key] = shapley(np.asarray(z)).tolist()
    return dict(groups=groups, terms=special, modes=trace.MODES, factors=DIMS)


def show(q):
    for sp, v in q["groups"].items():
        print(sp, np.round(v["terms"], 3))


if __name__ == "__main__":
    panel.main(NAME, tag, clocks.CASES, test, summary, show)
