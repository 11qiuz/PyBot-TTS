"""Read PCM24 bytes independently of the rendering code. Check levels, counts and silent gaps."""

from __future__ import annotations
import wave
import numpy as np

from ..c0_dynamics.corpus import fingerprint, read
from ..c0_dynamics.public import examples
from ..c0_dynamics.listen import GAP
from .corpus import DEST


def samples(path, n):
    with wave.open(str(path)) as w:
        if (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()) != (
            1,
            3,
            24000,
            n,
        ):
            raise ValueError(f"Unexpected PCM format {path.name}")
        b = np.frombuffer(w.readframes(n), np.uint8)
    values = b.reshape(-1, 3).astype(np.int64) @ np.array([1, 256, 65536])
    return ((values + 2**23) % 2**24 - 2**23) / 2**23


def check(folder, item):
    p = folder / item["file"]
    if (
        p.resolve() != p
        or p.parent != folder
        or p.suffix != ".wav"
        or fingerprint(p) != item["sha256"]
        or item["sr"] != 24000
    ):
        raise ValueError("Not the registered listening file")
    y = samples(p, item["frames"])
    if np.max(abs(y)) >= 0.9999:
        raise ValueError("Clipped PCM")
    lengths = set()
    levels = []
    hashes = set()
    labels = set()
    offset = 0
    for j, t in enumerate(item["takes"]):
        if j:
            if np.any(y[offset : offset + GAP]):
                raise ValueError("Nonsilent transition")
            offset += GAP
        n = t["frames"]
        if offset != t["start"] or not 0.0 < t["gain"] <= 1.0 + 1.0e-12 or n <= 0:
            raise ValueError("Unmatched levels or timestamps")
        lengths.add(n)
        levels.append(float(np.sqrt(np.mean(y[offset : offset + n] ** 2))))
        hashes.add(t["input_sha256"])
        labels.add(t["label"])
        offset += n
    if (
        offset != len(y)
        or len(lengths) != 1
        or len(hashes) != len(levels)
        or len(labels) != len(levels)
        or min(levels) <= 0.004
        or np.ptp(levels) > 1.0e-7
    ):
        raise ValueError("Inconsistent audio comparison")
    return p


def validate(version):
    panel = {(r.sp, r.uid): r.digest for r in examples()}
    files = []
    manifest = DEST / "manifest.json"
    answers = DEST / "Pairs/answers.json"
    for path, counts in [(manifest, [5, 5, 3, 3, 4, 4, 4, 4, 4]), (answers, [2] * 6)]:
        doc = read(path)
        if doc["version"] != version or doc["gap"] != GAP or len(doc["items"]) != len(counts):
            raise ValueError("Unverified listening material")
        files.append(path)
        for item, n in zip(doc["items"], counts, strict=True):
            takes = item["takes"]
            if len(takes) != n:
                raise ValueError("Wrong number of takes")
            if item["kind"] == "R52" and takes[0]["input_sha256"] != panel[item["sp"], item["uid"]]:
                raise ValueError("Listening material changed from its frozen text source")
            if path == answers and {t["label"] for t in takes} != {"base", "anchor"}:
                raise ValueError("Invalid masked pair")
            files.append(check(path.parent, item))
    group = read(answers)["items"]
    for studio, n in ((True, 1), (False, 2)):
        current = [i for i in group if (i["sp"] == "studio") == studio]
        if len(current) != 2 * n or sum(i["takes"][0]["label"] == "anchor" for i in current) != n:
            raise ValueError("Unbalanced masked order")
    if len(files) != 17 or len(set(files)) != 17:
        raise ValueError("Expected fifteen WAVs and two manifests")
    return files
