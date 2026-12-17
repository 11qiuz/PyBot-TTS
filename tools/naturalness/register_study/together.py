"""W16. Is the speech path at odds with the independently selected vowel path?"""

from __future__ import annotations
import numpy as np
from dataclasses import replace
from scipy.ndimage import gaussian_filter1d
from . import tracer, cadence

MODES = ("independent", "air", "shape", "level", "fields", "sync", "offset", "shared")


def full(t, path):
    # Reproduce the complete-path features on a supplied set of enrolment indices.
    # Slopes and penalties depend on when the selected sequence changes.
    clock = t.track
    d = t.ref.context
    step = np.diff(path)
    jump = (step < 0) | (step > 2)
    cut = ~(clock.active[1:] & clock.active[:-1])
    v = np.where(cut, 0.0, 1.0 + 7.0 * jump)
    a = np.where(cut[1:] | cut[:-1], 0.0, 1.0 + 6.0 * (jump[1:] | jump[:-1]))
    return replace(
        clock,
        shape=d.shape[path],
        pitch=d.pitch[path],
        level=d.level[path],
        noise=gaussian_filter1d(d.noise[path], 0.83, axis=0),
        confidence=gaussian_filter1d(d.voiced[path].astype(float), 1.38),
        velocity=v,
        acceleration=a,
    )


def path(t):
    z = t.full.copy()
    z[t.aligned.frames] = t.ref.frames[t.vowel]
    return z


def tracks(t):
    orig = t.track
    check = full(t, t.full)
    if any(not np.array_equal(a, getattr(check, k)) for k, a in vars(orig).items()):
        raise ValueError("Different context trace")
    same = full(t, path(t))
    # Keep the same noise vectors and the same voicing transition guard.
    # Rotate only the order within an uninterrupted voiced run.
    moved = same.noise.copy()
    for i, j in cadence.runs(t.aligned.control.voiced):
        moved[i:j] = np.roll(moved[i:j], (j - i) // 2, axis=0)
    if not np.array_equal(np.sort(moved, axis=0), np.sort(same.noise, axis=0)):
        raise ValueError("Noise values differ")
    return dict(
        independent=orig,
        air=replace(orig, noise=same.noise),
        shape=replace(orig, shape=same.shape),
        level=replace(orig, level=same.level),
        fields=replace(
            orig, noise=same.noise, shape=same.shape, pitch=same.pitch, level=same.level
        ),
        sync=replace(same, noise=orig.noise),
        offset=replace(same, noise=moved),
        shared=same,
    )


def readings(t):
    for name, track in tracks(t).items():
        pre = tracer.connect(t, track)
        yield name, pre, tracer.finish(t, pre)


def boundaries(t):
    # Positions are on the original pre-release clock.
    j = t.ref.frames[t.vowel]
    idx = t.aligned.frames
    base = np.diff(idx) == 1
    full = np.diff(t.full[idx])
    part = np.diff(j)
    a = ((full < 0) | (full > 2)) & base
    b = ((part < 0) | (part > 2)) & base
    return idx[:-1], base, a, b
