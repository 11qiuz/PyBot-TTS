"""Numeric storage for the experimental Mandarin trajectory voice.

Only the compiler needs the legacy annotation index. A voice uses a small
resident token table plus an mmap of quantized 5 ms vocal-tract controls.
The only phase information is one average curve across TRAIN recordings.
There is no PCM, residual, alignment model, or pickle in the voice.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from collections import defaultdict

import numpy as np

from exp_20_pybot_larynx import EXP_DIR
from .zh_p9_trajectory_quality import release_penalty

ROOT = EXP_DIR / "samples" / "zh_nat_p9" / "trajectory"
VOICE = ROOT / "bz"
SCHEMA = "p9-control-sequences-2"
DIM = 64
# Log magnitude, DCT-II on the engine's warped 256-point grid.
_SCALE = np.array([.44, .32, .24, .22, .20, .18, .17, .16] + [.14]*7 + [.10]*16 + [.07]*32,
                  dtype=np.float32)
FRAME = np.dtype([("pitch", "<f2"), ("level", "<f2"), ("bap", "u1", 6),
                  ("dc", "<f2"), ("shape", "i1", DIM-1)])
TOKEN = np.dtype([
    ("uid", "<i4"), ("syllable", "<i2"), ("hanzi", "U2"),
    ("onset", "U4"), ("final", "U5"), ("tone", "u1"), ("initial", "?"), ("last", "?"),
    ("prev_final", "U5"), ("next_onset", "U4"), ("prev_tone", "u1"), ("next_tone", "u1"),
    ("break", "u1"), ("punct", "U2"), ("pause", "<f4"), ("prev_pause", "<f4"),
    ("start", "<i4"), ("end", "<i4"), ("split", "u1"),
    ("register", "<f4"), ("pitch", "<f4", 3), ("gain", "<f4"), ("db", "<f4"),
    ("voiced", "<f4"), ("penalty", "<f4"),
    ("left", "<f4", 16), ("right", "<f4", 16),
])


def pack(x):
    """Input columns are pitch (Hz or zero), dB, six BAPs, at least 64 cepstra."""
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] < DIM + 8 or not np.isfinite(x).all():
        raise ValueError("Expected finite full-band control frames")
    a = np.empty(len(x), FRAME)
    a["pitch"], a["level"], a["dc"] = x[:, 0], x[:, 1], x[:, 8]
    a["bap"] = np.round(x[:, 2:8]*255).clip(0, 255)
    a["shape"] = np.round(x[:, 9:8+DIM]/_SCALE).clip(-127, 127)
    return a


def unpack(a):
    x = np.empty((len(a), 8+DIM), np.float32)
    x[:, 0], x[:, 1], x[:, 8] = a["pitch"], a["level"], a["dc"]
    x[:, 2:8] = a["bap"].astype(np.float32)/255
    x[:, 9:] = a["shape"].astype(np.float32)*_SCALE
    return x


def _edge(x, starts):
    # Edge windows straddle the original phone boundary. Spectral shape and
    # energy are separate, so clicking and vowel mismatches can be costed apart.
    j = (starts[:, None] + np.arange(-2, 2)).clip(0, len(x)-1)
    y = x[j, :22].astype(np.float32)
    pitch = y[:, :, 0]
    voiced = pitch > 60
    f = (pitch*voiced).sum(1) / np.maximum(1, voiced.sum(1))
    return np.column_stack((f, voiced.mean(1), y[:, :, 1].mean(1), y[:, :, 9:22].mean(1)))


def _table(ids, index, offsets, controls, base):
    by_pos = index["by_utt_syl"]
    tokens = index["tokens"]
    meta = index["train_utt_metas"]
    rows = []
    for uid, begin, limit in zip(ids, offsets, offsets[1:]):
        doc = meta[uid]
        if limit - begin != doc["n_frames"]:
            raise ValueError(f"Annotation length mismatch at {uid}")
        prev = None
        for s in range(doc["n_syllables"]):
            ix = by_pos.get((uid, s))
            if ix is None:
                prev = None
                continue
            u = tokens[ix]
            if not (u.uid == uid and u.syl_idx == s and 0 <= u.start_fr < u.end_fr <= limit-begin):
                raise ValueError(f"Invalid syllable coordinates for {uid}/{s}")
            rows.append((
                int(uid), s, u.hanzi, u.onset, u.final, u.tone, s == 0, s == u.n_syls-1,
                u.prev_final, u.next_onset, u.prev_tone, u.next_tone,
                u.prosodic_break, u.punct_after, u.pause_after_ms, 0 if prev is None else prev.pause_after_ms,
                base + begin + u.start_fr, base + begin + u.end_fr, u.split_fr,
                doc["utt_f0_med_hz"], (u.f0_start_st, u.f0_mid_st, u.f0_end_st),
                u.rel_db, u.parseval_p75_db, u.voiced_frac, u.quality_penalty, 0, 0,
            ))
            prev = u
    if not rows:
        raise ValueError("No TRAIN syllables matched annotations")
    a = np.asarray(rows, TOKEN)
    a["left"] = _edge(controls, a["start"]-base)
    a["right"] = _edge(controls, a["end"]-base)
    return a


def compile_voice(dest=VOICE, parts=None):
    """Check the split and the ordering of every shard before publishing a bank."""
    from .zh_p9_trajectory_bank import AUDIO, CACHE, SHARD, VERSION, eligible, read_bznsyp_wav_24k
    from .zh_p9_trajectory_phase import average, contribution

    ids, index = eligible()
    if parts is not None:
        if parts < 1:
            raise ValueError("parts must be positive")
        ids = ids[:parts*SHARD]
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    n_frames = sum(index["train_utt_metas"][k]["n_frames"] for k in ids)
    path = dest / "frames.tmp.npy"
    frames = np.lib.format.open_memmap(path, mode="w+", dtype=FRAME, shape=(n_frames,))
    tables = []
    phases = []
    phase_ids = ids[:24]
    pos = 0
    for j in range(0, len(ids), SHARD):
        rows = ids[j:j+SHARD]
        with np.load(CACHE/f"bz_{j//SHARD:04d}.npz", allow_pickle=False) as z:
            if z["ids"].tolist() != rows or str(z["version"]) != VERSION:
                raise ValueError("The split or feature schema changed")
            x, offsets = z["frames"], z["offsets"]
        if (len(offsets) != len(rows) + 1 or offsets[0] != 0 or offsets[-1] != len(x)
                or (np.diff(offsets) <= 0).any()):
            raise ValueError("Invalid TRAIN shard offsets")
        if j == 0:
            # The legacy V15 profile predates DEV60. Its phase average includes
            # one DEV utterance, so build ours inside the new split.
            for k, uid in enumerate(phase_ids):
                wav = read_bznsyp_wav_24k(AUDIO / f"{uid}.wav")
                phases.append(contribution(wav, x[offsets[k]:offsets[k+1]].astype(float)))
        tables.append(_table(rows, index, offsets, x, pos))
        frames[pos:pos+len(x)] = pack(x)
        pos += len(x)
    if pos != n_frames:
        raise ValueError("Frame count differs from annotation")
    frames.flush()
    table = np.concatenate(tables)
    penalties = release_penalty(table, frames)
    del frames
    phase = average(phases)
    digest = hashlib.sha256("\n".join(ids).encode()).hexdigest()
    manifest = dict(schema=SCHEMA, analysis=VERSION, train=len(ids), split_sha256=digest,
                    frames=n_frames, tokens=len(table), cepstra=DIM, phase_ids=phase_ids,
                    phones=len(set(zip(table["onset"], table["final"]))),
                    bytes=n_frames*FRAME.itemsize + table.nbytes + penalties.nbytes)
    np.savez(dest/"units.tmp.npz", tokens=table, phasor=phase, train_ids=ids, penalties=penalties,
             manifest=json.dumps(manifest, sort_keys=True))
    path.replace(dest/"frames.npy")
    (dest/"units.tmp.npz").replace(dest/"units.npz")
    print(json.dumps(manifest, indent=2), flush=True)


class Voice:
    def __init__(self, root=VOICE):
        path = Path(root)
        with np.load(path/"units.npz", allow_pickle=False) as z:
            self.meta = json.loads(str(z["manifest"]))
            self.tokens, self.phasor, self.train_ids = z["tokens"], z["phasor"], z["train_ids"]
            self._penalties = z["penalties"] if "penalties" in z else None
        self.frames = np.load(path/"frames.npy", allow_pickle=False, mmap_mode="r")
        t = self.tokens
        train = self.train_ids.tolist()
        if (self.meta.get("schema") != SCHEMA or t.dtype != TOKEN or self.frames.dtype != FRAME
                or self.frames.ndim != 1 or t.ndim != 1 or not len(t)
                or self.train_ids.ndim != 1 or self.train_ids.dtype.kind != "U"
                or len(t) != self.meta.get("tokens") or len(self.frames) != self.meta.get("frames")
                or not train or len(set(train)) != len(train) or len(train) != self.meta.get("train")
                or hashlib.sha256("\n".join(train).encode()).hexdigest() != self.meta.get("split_sha256")
                or not self.meta.get("phase_ids") or set(self.meta["phase_ids"]) - set(train)
                or self.meta.get("cepstra") != DIM or self.phasor.shape != (513,)
                or not np.isfinite(self.phasor).all() or not np.allclose(abs(self.phasor), 1., atol=1e-5)
                or np.any(t["start"] < 0) or np.any(t["end"] > len(self.frames))
                or np.any(t["end"] - t["start"] <= t["split"])
                or np.any(t["register"] < 50.) or np.any(t["register"] > 600.)
                or any(not np.isfinite(t[f]).all() for f in t.dtype.names if t[f].dtype.kind == "f")):
            raise ValueError("Inconsistent Mandarin voice files")
        if self._penalties is not None and (
                self._penalties.shape != (len(t),) or not np.isfinite(self._penalties).all()
                or np.any(self._penalties < 0.)):
            raise ValueError("Invalid Mandarin release costs")
        lookup = defaultdict(list)
        for i, key in enumerate(zip(t["onset"].tolist(), t["final"].tolist())):
            lookup[key].append(i)
        self.lookup = {k: np.array(v, np.int32) for k, v in lookup.items()}

    @property
    def penalties(self):
        if self._penalties is None:
            self._penalties = release_penalty(self.tokens, self.frames)
        return self._penalties

    def read(self, i):
        t = self.tokens[i]
        return unpack(self.frames[t["start"]:t["end"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=VOICE)
    parser.add_argument("--parts", type=int)
    args = parser.parse_args()
    compile_voice(args.output, args.parts)
