"""Unpack the BDL/RMS split sentences from the HF parquet cache to 24 kHz wavs.

Only the 240 chosen sentences are extracted (200 enrollment + 40 test) for each
reader, keeping the corpus reproducible without copying 200 MB of parquet.

    python -m exp_20_pybot_larynx.clone.prepare_bdl_rms_audio
"""
from __future__ import annotations

import json
import wave
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parent.parent.parent
CACHE = Path(r"C:\Users\MECHREVO\.cache\huggingface\hub\datasets--MikhailT--cmu-arctic"
             r"\snapshots\b88ad416e092c4dfdffc6071f4b8e2d057a160f9\data")
OUT = REPO / "exp_20_pybot_larynx" / "samples" / "bdl_rms_bilingual"


def read_wav_bytes(blob: bytes):
    """Decode a PCM16 RIFF blob into float32 mono plus its sample rate."""
    import io
    with wave.open(io.BytesIO(blob), "rb") as w:
        sr = w.getframerate()
        n = w.getnframes()
        ch = w.getnchannels()
        raw = w.readframes(n)
    x = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(axis=1)
    return x, sr


def write_wav(path: Path, x: np.ndarray, sr: int):
    y = np.clip(x, -1.0, 1.0)
    pcm = (y * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())


def main():
    split = json.loads((OUT / "split.json").read_text(encoding="utf8"))
    wanted = {s: split[f"{s}_indices"] if f"{s}_indices" in split else None for s in ()}
    enroll = set(split["enroll_indices"])
    test = set(split["test_indices"])
    keep = enroll | test
    print(f"keep {len(keep)} sentences per reader")

    manifest = []
    for spk in split["speakers"]:
        wav_dir = OUT / "wav" / spk
        wav_dir.mkdir(parents=True, exist_ok=True)
        p = next(CACHE.glob(f"{spk}-*.parquet"))
        table = pq.ParquetFile(p).read(columns=["file", "text", "audio"]).to_pylist()
        n_written = 0
        for row in table:
            sid = Path(row["file"]).stem.split("-", 1)[1]
            if sid not in keep:
                continue
            dst = wav_dir / f"{spk}_{sid}.wav"
            if not dst.is_file():
                x, sr = read_wav_bytes(row["audio"]["bytes"])
                write_wav(dst, x, sr)
                n_written += 1
            x, sr = read_wav_bytes(row["audio"]["bytes"])
            manifest.append({
                "id": f"{spk}_{sid}",
                "speaker": spk,
                "sentence": sid,
                "split": "enroll" if sid in enroll else "test",
                "text": row["text"].strip(),
                "path": str(dst.relative_to(REPO)).replace("\\", "/"),
                "sr": sr,
                "duration_s": round(len(x) / sr, 3),
            })
        print(f"{spk}: wrote {n_written} new wavs (dir now {len(list(wav_dir.glob('*.wav')))})")

    manifest.sort(key=lambda r: (r["speaker"], r["sentence"]))
    (OUT / "manifest.json").write_text(
        json.dumps({"schema": 1, "source": "hf:MikhailT/cmu-arctic",
                    "items": manifest}, indent=1, ensure_ascii=False), encoding="utf8")
    dur = {}
    for r in manifest:
        dur.setdefault((r["speaker"], r["split"]), []).append(r["duration_s"])
    print()
    for k in sorted(dur):
        d = dur[k]
        print(f"  {k[0]} {k[1]}: {len(d)} utts, {sum(d):.1f}s total, median {np.median(d):.2f}s")
    print("written:", OUT / "manifest.json")


if __name__ == "__main__":
    main()
