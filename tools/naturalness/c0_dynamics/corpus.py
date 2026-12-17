"""Deterministic blocks inside two pre-existing TRAIN lists. No test recordings."""

from __future__ import annotations

import argparse
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import wave

import numpy as np

REPO = Path(__file__).resolve().parents[3]
WORKSPACE = REPO.parent
CACHE = WORKSPACE / ".cache/c0_dynamics"
DOCS = REPO / "docs/c0_dynamics"
LIST = DOCS / "inventory.json"
EXP = REPO / "exp_20_pybot_larynx"
BANK = EXP / "samples/zh_nat_p9/trajectory"
BZ = REPO / "legacy/exp_v15_bznsyp_tts/bznsyp_data/BZNSYP/Wave"
BCAST = EXP / "crossling_data/zh_male_broadcast"
FOLD = {"fit": 40, "pilot": 3, "test": 12, "restore": 12, "reserve": 16}
SPEAKERS = ("BZ", "SSB0273", "SSB0394", "SSB0590", "SSB0784", "SSB1863")
PINS = {
    "bz": "d85621c8b43a44f1d22900d2e3779cf2900e29d4b79dd845d0151e03021f98d0",
    "male": "99e0a870eb4f9ee69246cfb1321f0ce15fcb0c88ffa7d35d1eabbd83f3ab6490",
    "trim": "ebf52c368fad6c46eff7777c2f1ff97d85ea7de1b3510891fd541292bc211240",
}
ORDER = "c0-dynamics/train-only/v1/"
INVENTORY_SHA = "e6017795e43f22b22cb68f1000f62b1f12f7212ed60bb48e78ce6208b02bcab8"


def fingerprint(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def digest(s):
    return sha256(s.encode("utf8")).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def save(path, obj):
    raw = json.dumps(obj, indent=1, ensure_ascii=False, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False, mode="wb") as f:
        f.write(raw.encode("utf8"))
    os.replace(f.name, path)


def normalized(text):
    return re.sub(r"[^一-鿿0-9]", "", text)


@lru_cache(maxsize=1)
def registry():
    """The unit files are immutable. Never load their phase curves or waveforms."""
    path = BCAST / "manifest_broadcast.json"
    if fingerprint(path) != PINS["trim"]:
        raise ValueError("Changed broadcast trim manifest")
    annotations = read(path)
    trims = {r["id"]: r for r in annotations["utterances"]}
    records = {}
    for bank in ("bz", "male"):
        table = BANK / bank / "units.npz"
        if fingerprint(table) != PINS[bank]:
            raise ValueError(f"Changed TRAIN table {bank}")
        with np.load(table, allow_pickle=False) as z:
            meta = json.loads(str(z["manifest"]))
            ids = z["train_ids"].tolist()
            if bank == "bz":
                tokens = z["tokens"]
                text = defaultdict(list)
                for uid, char in zip(tokens["uid"], tokens["hanzi"], strict=True):
                    text[int(uid)].append(str(char))
        if digest("\n".join(ids)) != meta["split_sha256"] or len(set(ids)) != len(ids):
            raise ValueError("TRAIN list mismatch")
        for uid in ids:
            if uid in meta["phase_ids"]:
                continue
            if bank == "bz":
                if not re.fullmatch("[0-9]{6}", uid):
                    raise ValueError("Unexpected BZ id")
                row = ("BZ", BZ / (uid + ".wav"), 0, None, "".join(text[int(uid)]))
            else:
                r = trims[uid]
                if r["speaker"] not in SPEAKERS[1:] or uid in annotations["held30_ids"]:
                    raise ValueError("Out-of-scope broadcast item")
                if not re.fullmatch(r["speaker"] + "[0-9]{4}", uid):
                    raise ValueError("Invalid speaker label")
                file = BCAST / "wav24k" / (uid + ".wav")
                row = (r["speaker"], file, r["trim_start_sample"], r["trim_stop_sample"], r["text"])
            records[uid] = row
    return records


def select():
    from tools.naturalness.cyber_r52.corpus import SETS, lines

    # Only the exclusion list. No ratings, speaker profiles or evaluation audio.
    prior = [r for name in SETS for r in lines(name)]
    blocked_ids = {r["uid"] for r in prior}
    seen = {normalized(r["text"]) for r in prior} | {""}
    groups = defaultdict(list)
    for uid, (sp, *_) in registry().items():
        groups[sp].append(uid)
    rows = []
    for sp in SPEAKERS:
        iterator = iter(sorted(groups[sp], key=lambda uid: digest(ORDER + uid)))
        for fold, size in FOLD.items():
            for _ in range(size):
                for uid in iterator:
                    _, file, first, last, text = registry()[uid]
                    label = normalized(text)
                    if uid in blocked_ids or label in seen:
                        continue
                    if file.resolve() != file:
                        raise ValueError(f"Unexpected source {uid}")
                    with wave.open(str(file), "rb") as f:
                        rate = f.getframerate()
                        if (
                            rate not in (24000, 48000)
                            or f.getsampwidth() != 2
                            or f.getnchannels() != 1
                        ):
                            raise ValueError(f"Unsupported TRAIN format {uid}")
                        end = f.getnframes() if last is None else last
                        if not 0 <= first < end <= f.getnframes():
                            raise ValueError(f"Bad annotation {uid}")
                        samples = (end - first + rate // 24000 - 1) // (rate // 24000)
                    if not 43200 <= samples <= 103200:
                        continue
                    rows.append(
                        dict(
                            fold=fold,
                            sp=sp,
                            uid=uid,
                            n=samples,
                            source=fingerprint(file),
                            content=digest(label),
                            seed=5000 + int(digest(uid)[:7], 16),
                        )
                    )
                    seen.add(label)
                    break
                else:
                    raise ValueError(f"Insufficient approved TRAIN rows {sp}")
    return dict(blocks=FOLD, order=ORDER, pins=PINS, rows=rows)


def inventory():
    if fingerprint(LIST) != INVENTORY_SHA:
        raise ValueError("Changed TRAIN selection")
    data = read(LIST)
    if data["pins"] != PINS or data["blocks"] != FOLD or data["order"] != ORDER:
        raise ValueError("Changed TRAIN split")
    rows = data["rows"]
    if any(
        sum(r["fold"] == f and r["sp"] == s for r in rows) != k
        for f, k in FOLD.items()
        for s in SPEAKERS
    ):
        raise ValueError("Unbalanced split")
    if len(rows) != sum(FOLD.values()) * len(SPEAKERS) or any(
        len(set(r[k] for r in rows)) != len(rows) for k in ("uid", "source", "content")
    ):
        raise ValueError("Duplicate or unexpected TRAIN item")
    return rows


def reference(r):
    """Only the analyzer and independent acoustic measurements should call this."""
    from scipy.io import wavfile
    from scipy.signal import resample_poly

    sp, file, start, stop, text = registry()[r["uid"]]
    if (r["sp"], r["content"], r["source"]) != (sp, digest(normalized(text)), fingerprint(file)):
        raise ValueError(f"Changed TRAIN row {r['uid']}")
    rate, raw = wavfile.read(file)
    if raw.ndim != 1 or raw.dtype != np.int16 or rate not in (24000, 48000):
        raise ValueError("TRAIN format mismatch")
    x = raw[start:stop].astype(np.float64) / 32768
    if rate == 48000:
        x = resample_poly(x, 1, 2)
    if len(x) != r["n"]:
        raise ValueError("Unexpected TRAIN length")
    return x


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", action="store_true")
    a = p.parse_args()
    data = select()
    if a.record and not LIST.exists():
        save(LIST, data)
    if data != read(LIST):
        raise ValueError("The recorded split has changed")
    rows = inventory()
    print(
        f"{len(rows)} TRAIN recordings, {sum(r['n'] for r in rows)/24000:.2f}s. {fingerprint(LIST)}"
    )
