"""Fit robust, bounded event-level calibration on the training partition."""

from __future__ import annotations
import numpy as np
from scipy.linalg import solve
from ..c0_dynamics.control import pack, clean
from ..c0_dynamics.corpus import read, save, fingerprint
from . import articulation as ar, gesture_data as gd, matching, extended, gestures as gs


def training(tag):
    for i, r in enumerate(matching.train_rows()):
        w, _ = extended.plan(r)
        z, _ = gd.load(r, tag)
        yield i, r["uid"], w, z


def robust(x, y, weights, penalty):
    n = x.shape[1]
    w = weights.copy()
    for _ in range(5):
        k = x.T * w[None, :]
        u = solve(k @ x + penalty * np.eye(n), k @ y, assume_a="pos")
        err = (x @ u - y) / np.r_[4.0, np.full(gs.SIZE, 5.0)]
        residual = np.sqrt(np.mean(err**2, axis=1))
        w = weights / np.sqrt(1.0 + residual**2)
    return u


def gather(dataset, label, mode):
    data = []
    for i, uid, w, z in dataset:
        inp = z["local"]
        ref = z["mic"]
        other = z["bands"]
        x = ar.inputs(w, inp, label, mode)
        mask = ar.valid(w, inp, label) & ar.valid(w, ref, label)
        base = ar.summaries(inp, label)
        target = ar.summaries(ref, label)
        alt = ar.summaries(other, label)
        # Small disagreement of two reference segmentations is given more weight.
        e = np.sqrt(np.mean((target - alt) ** 2, axis=1))
        strength = (1.0 / np.sqrt(1.0 + (e / 4.0) ** 2)) * (0.50 + 0.5 * ar.valid(w, other, label))
        # Discount isolated very long clips without over-weighting one short example.
        strength /= np.sqrt(max(len(w), 12) / 26.0)
        data.extend((i, j, x[j], target[j], base[j], strength[j]) for j in np.flatnonzero(mask))
    return tuple(np.array(a) for a in zip(*data, strict=True))


def fit(train, label, mode):
    i, j, x, y, b, p = gather(train, label, mode)
    folds = i % 6

    def model(ok):
        return robust(x[ok], y[ok] - b[ok], p[ok], 12.0 if label == "sib" else 16.0)

    error = np.zeros_like(b)
    for f in range(6):
        test = folds == f
        error[test] = x[test] @ model(~test)
    guess = b + 5.4 * np.tanh(error / 5.4)

    def summary(a):
        d = a - y
        q = gs.contrasts(a)
        real = gs.contrasts(y)
        prev = np.flatnonzero((i[1:] == i[:-1]) & (j[1:] == j[:-1] + 1))
        out = dict(spectrum=float(np.mean(abs(d[:, 1:]))), pressure=float(np.mean(abs(d[:, 0]))))
        for key in ("body", "edge", "top", "pressure"):
            e = q[key] - real[key]
            out[key + "_mae"] = float(np.mean(abs(e)))
            out[key + "_width"] = float(np.std(q[key]) / np.std(real[key]))
            if len(prev):
                out[key + "_step"] = float(np.mean(abs(e[prev + 1] - e[prev])))
        return out

    return model(np.ones(len(i), bool)), dict(n=len(i), base=summary(b), forecast=summary(guess))


def diagnose(train):
    rows = []
    tones = []
    for i, uid, w, z in train:
        labels = np.array([q["tone"] for q in w])
        for k, a in z.items():
            on = gs.contrasts(a.consonant())
            vow = gs.contrasts(a.voice())
            group = gs.group(w)
            for j, d in enumerate(w):
                rows.append(
                    dict(
                        uid=uid,
                        who=k,
                        index=j,
                        hanzi=d["hanzi"],
                        onset=d["onset"],
                        rime=d["rime"],
                        tone=d["tone"],
                        valid=int(a.valid[2 * j + 1]),
                        initial=int(a.valid[2 * j]),
                        trusted=int(a.trusted[j]),
                        pitch=a.note[j],
                        rise=a.curve[j, 2] - a.curve[j, 0],
                        onset_top=on["top"][j],
                        power=on["pressure"][j],
                        sib=int(group["sib"][j]),
                        retro=int(group["retro"][j]),
                        **{h: v[j] for h, v in vow.items()},
                    )
                )
            for note in range(1, 6):
                mask = (labels == note) & a.trusted
                if mask.any():
                    tones.append(
                        dict(
                            uid=uid,
                            who=k,
                            tone=note,
                            n=int(mask.sum()),
                            f0=float(a.note[mask].mean()),
                            delta=float((a.curve[mask, 2] - a.curve[mask, 0]).mean()),
                        )
                    )
    return rows, tones


def table(path, rows):
    import csv
    from io import StringIO

    f = StringIO(newline="")
    writer = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    content = f.getvalue().encode("utf8")
    if not path.exists():
        path.write_bytes(content)
    if path.read_bytes() != content:
        raise ValueError("Observation changed")
    return fingerprint(path)


def run():
    tag = gd.verify()
    train = list(training(tag))
    fits, summary = {}, {}
    for label in ar.LABELS:
        for mode in ar.LEARN:
            name = label + "_" + mode
            fits[name], summary[name] = fit(train, label, mode)
            print(
                name,
                summary[name]["n"],
                *[
                    round(summary[name]["forecast"][k], 4)
                    for k in [
                        "spectrum",
                        "pressure",
                        "body_mae",
                        "body_width",
                        "edge_mae",
                        "top_mae",
                    ]
                ],
            )
    rows, tones = diagnose(train)
    if not ar.PROFILE.exists():
        pack(ar.PROFILE, **fits)
    if any(
        not np.allclose(a, np.load(ar.PROFILE, allow_pickle=False)[k], atol=1.0e-10, rtol=1.0e-10)
        for k, a in fits.items()
    ):
        raise ValueError("Model changed")
    audit = dict(
        version=tag,
        ids=[uid for i, uid, w, z in train],
        summary=summary,
        sha256=fingerprint(ar.PROFILE),
        measurements=table(ar.corpus.DOCS / "events-training.csv", rows),
        tones=table(ar.corpus.DOCS / "tones-training.csv", tones),
    )
    if not ar.INDEX.exists():
        save(ar.INDEX, audit)
    if read(ar.INDEX) != audit:
        raise ValueError("Fit changed")
    ar.load()
    clean()


if __name__ == "__main__":
    run()
