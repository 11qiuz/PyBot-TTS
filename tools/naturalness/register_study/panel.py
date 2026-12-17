"""W1. Generate paired text-only controls first. Only then open the comparison recording."""

from __future__ import annotations
import numpy as np
from ..c0_dynamics.corpus import read
from ..c0_dynamics.control import clean
from ..c0_dynamics.public import pcm_hash
from ..c0_dynamics.render import speech
from ..c0_prediction.synth import infer as previous
from . import corpus, calibrate, inspection, register, source, readout

LABELS = (
    "ref",
    "base",
    "pitch",
    "shelf",
    "matched",
    "physical",
    "harmonic",
    "rotation",
    "static",
    "reverse",
    "swap",
    "joint",
    "anchor",
)


def fixed_shelf(sp):
    fit = read(calibrate.path(sp))
    return float(np.clip(fit["target"]["entire"] - fit["baseline"]["entire"], -4.0, 4.0))


def profile_swap(sp):
    other = next(s for s in calibrate.SPEAKERS if s != sp)
    return register.Profile(calibrate.load(sp).hz, calibrate.load(other).values)


def generate(c, seed, sp):
    profile = calibrate.load(sp)
    src = source.prepare(c, seed)
    out = {k: source.render(register.apply(src, profile, k)).normalized for k in register.MODES}
    if not np.array_equal(out["base"], speech(c, seed)):
        raise ValueError("Changed R5.2")
    out.update(
        pitch=speech(inspection.lower(c), seed),
        shelf=speech(inspection.bass(c), seed),
        matched=speech(inspection.bass(c, fixed_shelf(sp)), seed),
        swap=source.render(register.apply(src, profile_swap(sp))).normalized,
        anchor=previous(c, seed, studio=False, mode="anchor"),
    )
    if set(out) != set(LABELS[1:]) or any(
        len(v) != c.n_samples or not np.isfinite(v).all() or np.max(abs(v)) >= 1.0
        for v in out.values()
    ):
        raise ValueError("Unbalanced acoustic candidates")
    clean()
    return out


def measure(r, tag):
    if r["part"] not in ("probe", "eval") or r["sp"] not in calibrate.SPEAKERS:
        raise ValueError("Unregistered material")
    sp = r["sp"]
    hz = calibrate.load(sp).hz
    c = corpus.load(r, True)
    out = generate(c, r["seed"], sp)
    hashes = {k: pcm_hash(y) for k, y in out.items()}
    if len(set(hashes.values())) != len(out):
        raise ValueError("Coincident controls")
    track = readout.track(out["base"], hz)
    obs = {k: readout.observe(y, hz, None if k == "pitch" else track) for k, y in out.items()}
    obs["ref"] = readout.observe(corpus.reference(r), hz)
    scores = {k: readout.compare(obs["ref"], obs[k]) for k in LABELS}
    clean()
    return dict(
        sp=sp,
        uid=r["uid"],
        part=r["part"],
        version=tag,
        source=r["source"],
        hashes=hashes,
        scores=scores,
    )
