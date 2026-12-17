"""Standalone numeric tables pinned to the Phase 4 Mandarin TRAIN split."""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import numpy as np
from .features import lexicon_hash
from .predictors import Regression, WIDTH, Predictors
from ..zh_p9_trajectory_index import ROOT, SCHEMA

MODEL = ROOT / "phrasing" / "train-v1.npz"
FORMAT = "clone-phrasing-1"
SPLIT = "0d78f74517d5d68dbd5071dd50edebb2d02e393be7afef9d1a5e896e495f09b5"


def _hash(a):
    return hashlib.sha256(memoryview(a).cast("B")).hexdigest()


def fingerprint(voice):
    """Require the original clean bank, even when a custom path was supplied."""
    t = voice.tokens
    ids = voice.train_ids
    if (
        voice.meta.get("schema") != SCHEMA
        or voice.meta.get("analysis") != "p9-motion-1"
        or len(t) != 156988
        or len(voice.frames) != 8250597
        or len(ids) != 9666
        or hashlib.sha256("\n".join(ids.tolist()).encode()).hexdigest() != SPLIT
        or not np.array_equal(np.unique(t["uid"]), np.sort(ids.astype(int)))
        or not np.all((t["tone"] >= 1) & (t["tone"] <= 5))
        or np.any(t["end"] <= t["start"] + t["split"])
    ):
        raise ValueError("The phrasing model requires the complete Phase 4 BZNSYP TRAIN bank")
    return dict(
        schema=FORMAT,
        train_ids=SPLIT,
        lexicon=lexicon_hash(),
        tokens=_hash(t),
        frames=_hash(voice.frames),
        phase=_hash(voice.phasor),
        quality=_hash(voice.penalties),
    )


def _check(name, a, shape):
    if a.shape != shape or a.dtype.kind != "f" or not np.isfinite(a).all():
        raise ValueError(f"Invalid {name} in the phrasing tables")


@dataclass(frozen=True)
class Tables:
    grammar: dict
    ridge: Regression
    pitch: np.ndarray
    residual: np.ndarray
    penalty: np.ndarray
    energy: np.ndarray
    provenance: dict

    @classmethod
    def read(cls, voice, path=MODEL):
        signature = fingerprint(voice)
        with np.load(Path(path), allow_pickle=False) as z:
            meta = json.loads(str(z["manifest"]))
            if meta["source"] != signature:
                raise ValueError("Mismatched TRAIN bank, lexicon or table version")
            cues = z["cues"]
            gram = z["grammar"]
            pitch = z["pitch"]
            residual = z["residual"]
            penalty = z["penalty"]
            energy = z["energy"]
            ridge = z["ridge"]
            keys = sorted(k for k in z.files if k.startswith("var"))
            sample = Predictors.learned(voice.tokens[:2])
            if len(keys) != sum(1 for _ in sample.terms()):
                raise ValueError("Wrong number of predictor terms")
            offset = 0
            maps = []
            for name in keys:
                values = z[name]
                if (
                    values.ndim != 1
                    or values.dtype.kind not in "Uiub"
                    or len(np.unique(values)) != len(values)
                ):
                    raise ValueError(f"Invalid categories in {name}")
                maps.append({k: offset + i for i, k in enumerate(values.tolist())})
                offset += len(values)
        if (
            cues.ndim != 1
            or cues.dtype.kind != "U"
            or not len(cues)
            or len(set(cues.tolist())) != len(cues)
        ):
            raise ValueError("Invalid grammar feature names")
        n = len(voice.tokens)
        _check("grammar", gram, (len(cues), 4))
        _check("pitch", pitch, (n, 16))
        _check("residual", residual, (n, WIDTH))
        _check("penalty", penalty, (n,))
        _check("energy", energy, (n,))
        _check("ridge", ridge, (offset, WIDTH))
        return cls(
            dict(zip(cues.tolist(), gram)), Regression(ridge, maps), pitch, residual, penalty, energy, meta
        )
