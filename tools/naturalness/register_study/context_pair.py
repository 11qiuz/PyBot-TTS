"""A causal listening test. Move quiet controls and the *generated* air draws together.
Use one scalar listening gain and room floor per pair. No recorded input.
"""

from __future__ import annotations
from dataclasses import replace
import argparse
import numpy as np
from scipy.signal import butter, sosfiltfilt
from ..c0_dynamics.control import HOP, SR, clean, validate
from ..c0_dynamics.corpus import read, save, fingerprint
from ..c0_dynamics.public import pcm_hash, FIELDS
from ..c0_dynamics.render import configuration
from ..cyber_r4.say import write_wave
from ..c0_prediction.audit_audio import samples
from . import corpus, release, source, heard, playlist, lingual, coherent

INDEX = corpus.DOCS / "context-pair.json"


def order(u, t, left, right, n):
    level = coherent.pressure_at(u)

    def center(j):
        return (t[j, 2] + t[j + 1, 0]) // 2

    choices = [
        j
        for j in range(t[right, 2], t[right + 1, 1] - n + 1)
        if np.max(level[j : j + n]) < -61.0 and not u.voiced[j : j + n].any()
    ]
    start = min(choices, key=lambda i: abs(i + n / 2 - center(right)))
    stop = start + n
    earlier = center(left)
    a = np.arange(len(level))
    p = np.r_[a[:earlier], a[start:stop], a[earlier:start], a[stop:]]
    if (
        not earlier < start
        or np.max(level[start:stop]) > -60
        or level[earlier] > -60
        or u.voiced[start:stop].any()
        or u.voiced[earlier]
        or not np.array_equal(np.sort(p), a)
    ):
        raise ValueError("Only quiet unvoiced controls may move")
    return p, (earlier, start, stop)


def permute(src, p):
    x = src.control.copy()
    for k in FIELDS:
        setattr(x, k, getattr(x, k)[p])
    validate(x)
    return replace(src, control=x, magnitude_h=src.magnitude_h[p], magnitude_n=src.magnitude_n[p])


class Air:
    def __init__(self, seed, order):
        self.seed = seed
        self.order = order

    def normal(self, *, size):
        if size != len(self.order) * HOP:
            raise ValueError("Mismatched noise clock")
        white = np.random.default_rng(self.seed + 41).normal(size=size)
        return white.reshape(-1, HOP)[self.order].ravel()


def render(a, p, scales=None):
    from pybot_cyber_larynx._cycles import _periodic, _aspiration
    from pybot_cyber_larynx.core import _add_room_air

    src = permute(a, p)
    c = src.control
    h, g = _periodic(
        c, np.random.default_rng(src.seed + 89), src.magnitude_h, phase_offset=0.81, dispersion=0.41
    )
    mod = g * np.sqrt(1 + 0.5 * 0.43**2) - 1.0
    g = np.where(g == 1.0, 1.0, (1.0 + 0.66 * mod) / np.sqrt(1.0 + 0.5 * (0.43 * 0.66) ** 2))
    n = _aspiration(src.magnitude_n, Air(src.seed, p), g)
    x = (h + n)[: c.n_samples]

    def hp(x, f, order):
        return sosfiltfilt(butter(order, f, btype="high", fs=SR, output="sos"), x)

    cfg = src.cfg
    y = hp(x, src.highpass, 4) if cfg.f0_adaptive_hpf and src.highpass > 0 else x
    lev = float(np.sqrt(np.mean(y * y) + 1e-18))
    if cfg.room_air_dbfs is not None:
        db = (
            cfg.room_air_dbfs
            if scales is None
            else cfg.room_air_dbfs + 20.0 * np.log10(scales[0] / lev)
        )
        y = _add_room_air(y, db, src.seed)
        if cfg.room_air_hpf_hz > 0:
            y = hp(y, cfg.room_air_hpf_hz, 2)
    target = configuration()
    gain = (
        min(
            target.peak_limit / np.max(abs(y)),
            target.target_rms / (float(np.sqrt(np.mean(y * y))) + 1e-9),
        )
        if scales is None
        else scales[1]
    )
    return (y * gain).astype(np.float32), x, (lev, gain)


def create(r, mode):
    w, b = lingual.load(r)
    c = corpus.load(r, True)
    u, raw, t, q = release.parts(c, w, b, r["seed"])
    src = release.adjust(raw, release.envelope(w, t, len(u.voiced), q), q, mode)
    pos = {d["hanzi"]: i for i, d in enumerate(w)}
    if "".join(d["hanzi"] for d in w[-8:]) != "东西暂时安静下来":
        raise ValueError("Wrong text")
    p, (early, start, stop) = order(u, t, pos["唔"], pos["西"], 20)
    y, x, scales = render(src, np.arange(len(p)))
    if not np.array_equal(y, source.render(src).normalized):
        raise ValueError("Anchor verification failed")
    z, v, _ = render(src, p, scales)
    cut = int(t[pos["安"], 0] * HOP)
    if not np.array_equal(x[stop * HOP + 1024 :], v[stop * HOP + 1024 :]):
        raise ValueError("Different source tail")
    if not np.array_equal(y[cut:], z[cut:]) or pcm_hash(y) == pcm_hash(z):
        raise ValueError("Different listening tail or no intervention")
    origin = int(t[pos["暂"], 0] * HOP)
    info = dict(
        earlier=int(early),
        start=int(start),
        stop=int(stop),
        moved_ms=int(5 * (stop - start)),
        compare_from=cut,
        unchanged_frames=len(y) - cut,
        previous=origin,
        common_gain=float(scales[1]),
        target_hash=pcm_hash(y[cut:]),
        active_delta_db=20.0 * np.log10(playlist.active(z) / playlist.active(y)),
    )
    return y, z, info


def check(folder, item):
    p = folder / item["file"]
    if p.parent != folder or p.resolve() != p or fingerprint(p) != item["sha256"]:
        raise ValueError("File mismatch")
    x = samples(p, item["frames"])
    n = item["takes"][0]["frames"]
    y, z = x[:n], x[n + playlist.GAP :]
    k = item["info"]["compare_from"]
    if (
        len(z) != n
        or x[n : n + playlist.GAP].any()
        or max(abs(x)) >= 0.99
        or not np.array_equal(y[k:], z[k:])
        or pcm_hash(y[k:]) != item["info"]["target_hash"]
        or abs(item["info"]["active_delta_db"]) > 0.04
        or any(pcm_hash(s) != d["input_sha256"] for s, d in zip((y, z), item["takes"], strict=True))
    ):
        raise ValueError("Different emitted suffixes")


def run(report=False):
    old = heard.heard(17)[0]
    r = next(r for r in corpus.rows("probe", "welt") if r["uid"] == old["uid"])
    records = []
    for i, mode in enumerate(("w3", "joint")):
        y, z, info = create(r, mode)
        if pcm_hash(y) != old["takes"][i]["input_sha256"]:
            raise ValueError("Anchor not identical")
        x = np.r_[y, np.zeros(playlist.GAP), z]
        file = f"{34+i}-Context.wav"
        p = corpus.DEST / file
        if not report and not p.exists():
            write_wave(p, x, SR)
        item = dict(
            file=file,
            frames=len(x),
            sr=SR,
            kind="fixed_pair",
            sp="welt",
            model=mode,
            text=r["text"],
            uid=r["uid"],
            info=info,
            sha256=pcm_hash(x),
            takes=[
                dict(
                    label=k,
                    frames=len(sig),
                    input_sha256=pcm_hash(sig),
                    output_sha256=pcm_hash(sig),
                    gain=1.0,
                    start=j * (len(sig) + playlist.GAP),
                )
                for j, (k, sig) in enumerate(zip(("old", "moved"), (y, z)))
            ],
        )
        check(corpus.DEST, item)
        records.append(item)
        print(file, info)
    clean()
    if not report and not INDEX.exists():
        save(INDEX, records)
    if read(INDEX) != records:
        raise ValueError("Changed pair")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
