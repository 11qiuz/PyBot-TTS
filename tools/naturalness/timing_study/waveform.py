"""Independent STFT audit of matched interventions, using only the synthesized WAVs."""

from __future__ import annotations
import argparse
import numpy as np
import soundfile as sf
from ..similarity_study import registry as reg, observations as obs, stats, study as st
from . import base as b
from .base import check


def version(record=False):
    return b.seal(
        "signal",
        [
            b.HERE / "waveform.py",
            b.MANIFEST,
            b.DOC / "timing-lock.json",
            st.HERE / "registry.py",
            st.HERE / "observations.py",
            st.HERE / "stats.py",
        ],
        record,
    )


def windows(x, width):
    check(
        width in (480, 960) and x.ndim == 1 and len(x) > 0 and np.isfinite(x).all(),
        "Invalid waveform",
    )
    y = np.pad(x, (width // 2, width // 2 - 1))
    a = np.lib.stride_tricks.sliding_window_view(y, width)[::120]
    check(len(a) == (len(x) + 119) // 120, "Frame count")
    return a * np.hanning(width)


def analyze(frames):
    check(frames.ndim == 2 and frames.shape[1] in (480, 960), "Wrong frames")
    spec = np.abs(np.fft.rfft(frames, n=960, axis=1)) ** 2
    spec[:, 1:-1] *= 2.0
    bands = spec[:, :480].reshape(len(spec), 48, 10).sum(2)
    bands[:, -1] += spec[:, -1]
    check(
        np.allclose(bands.sum(1) / 960.0, (frames * frames).sum(1), rtol=1e-10, atol=1e-20),
        "Divergent band totals",
    )
    return bands


def distance(a, c):
    check(
        a.shape == c.shape
        and a.ndim == 2
        and a.shape[1] == 48
        and np.isfinite(a).all()
        and np.isfinite(c).all()
        and a.min() >= 0
        and c.min() >= 0,
        "Incompatible spectra",
    )
    ref = a.sum(axis=1)
    check(ref.max() > 0, "No reference power")
    eps = 1e-10 * ref.max()
    sa, sc = ref + eps, c.sum(1) + eps
    p = (a + eps / 48) / sa[:, None]
    q = (c + eps / 48) / sc[:, None]
    shape = 0.5 * np.sum((np.sqrt(p) - np.sqrt(q)) ** 2, axis=1)
    level = 10 * np.log10(sc / sa)
    return dict(
        hellinger=float(np.sqrt(np.average(shape, weights=ref))),
        level_db=float(np.sqrt(np.average(level**2, weights=ref))),
    )


def read(row):
    p = reg.verify(row)
    x, sr = sf.read(p)
    check(
        sr == 24000 and sf.info(p).subtype == "PCM_24" and x.ndim == 1 and np.max(abs(x)) < 1,
        "Wrong signal format",
    )
    return x


def measurements(rows):
    table = []
    lookup = {(r["uid"], r["carrier"], r["shape"]): r for r in rows}
    uids = sorted({k[0] for k in lookup})
    check(len(uids) == 22 and len(lookup) == len(rows) == b.CELL_COUNT, "Incomplete design")
    for num, uid in enumerate(uids, 1):
        for t in (0, 1):
            group = [lookup[uid, t, k] for k in b.KINDS]
            check(
                len({(r["seed"], r["frames"], r["voiced"], r["text"]) for r in group}) == 1,
                "Clock",
            )
            computed = {}
            for r in group:
                h = r["sha256"]
                if h not in computed:
                    x = read(r)
                    result = {}
                    for ms in (20, 40):
                        z = analyze(windows(x, 24 * ms))
                        if r["shape"] == "000":
                            computed[ms] = z
                        for k, v in distance(computed[ms], z).items():
                            result[k + str(ms)] = v
                    computed[h] = result
                d = computed[h]
                if r["shape"] == "000":
                    check(all(val == 0.0 for val in d.values()), "Self-match")
                table.append(dict(uid=uid, carrier=t, shape=r["shape"], sha256=h, **d))
        if num % 5 == 0:
            print("Analyzed", num, len(uids), flush=True)
    return table


def summarize(table):
    groups = {}
    contrasts = {}
    for t in (0, 1):
        for field in ("hellinger40", "level_db40", "hellinger20", "level_db20"):
            data = {
                k: np.array(
                    [row[field] for row in table if row["carrier"] == t and row["shape"] == k]
                )
                for k in b.KINDS
            }
            check(all(a.shape == (22,) for a in data.values()), "Missing field")
            key = f"{t}.{field}"
            groups[key] = {k: stats.stat(z) for k, z in data.items()}
            contrasts[key] = {
                kind: stats.means(data[left] - data[right])
                for kind, left, right in (
                    ("IE", "rim_inside", "rim_edge"),
                    ("IL", "core_inside", "core_rime"),
                    ("unmatched", "inside", "edge"),
                )
            }
    return dict(groups=groups, contrasts=contrasts)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("record", "run", "verify"))
    arg = p.parse_args().task
    h = version(arg == "record")
    if arg == "record":
        print(h)
        return
    table = measurements(st.read(b.MANIFEST)["rows"])
    detail = obs.table(table)
    data = summarize(table)
    data.update(version=h, source=st.sha(b.MANIFEST))
    dest = b.DATA / "waveform.csv"
    summary = b.DATA / "waveform.json"
    if arg == "run":
        st.store(dest, detail)
        st.save(summary, data)
    check(dest.read_bytes() == detail and st.read(summary) == data, "Changed audit")
    print("Waveform rows", len(table), flush=True)


if __name__ == "__main__":
    main()
