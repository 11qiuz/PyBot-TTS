"""Compare regenerated speech of different durations at matched active RMS."""

from __future__ import annotations
import numpy as np
from ..cyber_r4.say import write_wave
from ..c0_dynamics.control import SR, HOP
from ..c0_dynamics.corpus import fingerprint
from ..c0_dynamics.public import pcm_hash
from ..c0_prediction.audit_audio import samples
from .cadence import level_curve

GAP = 16800


def active(y):
    curve = level_curve(y)
    a = y[: len(curve) * HOP].reshape(len(curve), HOP)
    good = curve >= -25.0
    if not good.any():
        raise ValueError("Empty active set")
    return float(np.mean(a[good] ** 2) ** 0.5)


def check(folder, row):
    path = folder / row["file"]
    if (
        path.parent != folder
        or path.resolve() != path
        or path.suffix.lower() != ".wav"
        or fingerprint(path) != row["sha256"]
    ):
        raise ValueError("Unknown audio")
    x = samples(path, row["frames"])
    if np.max(abs(x)) >= 0.9999 or row["sr"] != SR:
        raise ValueError("Level or rate mismatch")
    offset = 0
    levels = []
    labels = set()
    inputs = set()
    for j, item in enumerate(row["takes"]):
        if j:
            if x[offset : offset + GAP].any():
                raise ValueError("Nonsilent interval")
            offset += GAP
        if offset != item["start"] or not 0 < item["gain"] <= 1.0 or item["frames"] <= 0:
            raise ValueError("Wrong length or gain")
        y = x[offset : offset + item["frames"]]
        if len(y) != item["frames"]:
            raise ValueError("Truncation")
        levels.append(active(y))
        if abs(levels[-1] - row["rms"]) > 1.0e-6:
            raise ValueError("Inconsistent active level")
        if pcm_hash(y) != item["output_sha256"]:
            raise ValueError("Altered take")
        labels.add(item["label"])
        inputs.add(item["input_sha256"])
        offset += len(y)
    if (
        len(levels) != len(inputs)
        or len(labels) != len(inputs)
        or offset != len(x)
        or min(levels) < 0.004
    ):
        raise ValueError("Incomplete comparison")
    return path


def publish(folder, name, labels, waves, *, sp, uid, text, kind="text", only_check=False):
    if (
        len(labels) != len(waves)
        or not labels
        or not name.replace("-", "").replace("_", "").isalnum()
    ):
        raise ValueError("Invalid comparison name or panel")
    if any(np.ndim(y) != 1 or not np.isfinite(y).all() or np.max(abs(y)) >= 1.0 for y in waves):
        raise ValueError("Invalid input wave")
    levels = [active(np.asarray(y, float)) for y in waves]
    target = min(levels)
    path = folder / (name + ".wav")
    pieces = []
    takes = []
    for label, y, lev in zip(labels, waves, levels, strict=True):
        if pieces:
            pieces.append(np.zeros(GAP))
        out = np.asarray(y, float) * (target / lev)
        takes.append(
            dict(
                label=label,
                start=sum(map(len, pieces)),
                frames=len(out),
                gain=target / lev,
                input_sha256=pcm_hash(y),
                output_sha256=pcm_hash(out),
            )
        )
        pieces.append(out)
    x = np.concatenate(pieces)
    row = dict(
        file=path.name,
        uid=uid,
        sp=sp,
        text=text,
        kind=kind,
        frames=len(x),
        sr=SR,
        rms=target,
        sha256=pcm_hash(x),
        takes=takes,
    )
    if not only_check and not path.exists():
        write_wave(path, x, SR)
    check(folder, row)
    return row
