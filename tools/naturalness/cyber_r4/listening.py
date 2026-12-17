"""Build a local, network-free listening room and exact PCM excerpts from the frozen WAVs."""

from __future__ import annotations

import argparse
import base64
import io
import json
import wave
from pathlib import Path

import numpy as np

from tools.naturalness.cyber_r3.common import SR, WORKSPACE, save, sha
from .corpus import OUT, R3
from .release_data import NAMES, NATIVE, TITLES, grid

DELIVERY = WORKSPACE / "Downloads" / "PyBotTTS-R4-20261214"


def inspect_audio(source: bytes, n: int):
    with wave.open(io.BytesIO(source), "rb") as f:
        if (f.getnchannels(), f.getframerate(), f.getsampwidth(), f.getnframes()) != (1, SR, 3, n):
            raise ValueError("Expected 24 kHz mono PCM24 with the original frame count")
        raw = f.readframes(n)
    pcm = np.frombuffer(raw, dtype=np.uint8).reshape(n, 3)
    audio = np.column_stack((np.zeros(n, dtype=np.uint8), pcm)).view("<i4").ravel().astype(float) / (2**31)
    peak = np.max(np.abs(audio))
    if not 0.01 < peak <= 0.95001:
        raise ValueError(f"Unexpected peak {peak}")
    edges = np.linspace(0, n, 144, endpoint=False, dtype=int)
    peaks = np.maximum.reduceat(np.abs(audio), edges)
    peaks = np.rint(100 * (peaks / peak) ** 0.62).astype(int)
    return raw, peaks.tolist()


def concatenate(dest: Path, parts: list[bytes], pause_ms: int):
    """Concatenate intact recorded sample bytes with a fixed silence. No gain or trimming."""
    gap = bytes(SR * 3 * pause_ms // 1000)
    payload = gap.join(parts)
    with wave.open(str(dest), "wb") as f:
        f.setparams((1, 3, SR, 0, "NONE", "not compressed"))
        f.writeframes(payload)
    raw, _ = inspect_audio(dest.read_bytes(), len(payload) // 3)
    if raw != payload:
        raise ValueError(f"Unexpected conversion for {dest}")
    return {"file": dest.name, "frames": len(payload) // 3, "sha256": sha(dest), "pause_ms": pause_ms}


def previews(out, prior, dest):
    dest.mkdir(parents=True, exist_ok=True)

    def clip(name, variant, sp, uid):
        folder, _, items = grid(out, prior, name, variant)
        r = next(x for x in items if (x["sp"], x["uid"]) == (sp, uid))
        raw, _ = inspect_audio((folder / r["wav"]).read_bytes(), r["frames"])
        return raw, dict(variant=variant, sp=sp, uid=uid, text=r["text"], sha256=r["sha256"])

    def reel(filename, items, gap=430):
        audio, labels = zip(*items, strict=True)
        return dict(**concatenate(dest / filename, list(audio), gap), clips=labels)

    metadata = [
        reel(
            "01-Dialogue.wav", [clip("scenes", "Dialogue", "studio", f"scene_{i:02d}") for i in (1, 2, 4)]
        ),
        reel(
            "02-Narration.wav",
            [clip("room24", "Dialogue", "studio", f"room_{i:02d}") for i in (9, 15, 16)],
        ),
        reel(
            "03-v4-R4-F5.wav",
            [
                clip("dev10", variant, "ssb0005", "SSB02730124")
                for variant in ("Rebuilt", "Clear", "F5_Direct")
            ],
        ),
        reel(
            "04-v4-R4-F5.wav",
            [
                clip("dev10", variant, "welt", "SSB02730217")
                for variant in ("Rebuilt", "Clear", "F5_Direct")
            ],
        ),
        reel("05-Low.wav", [clip("scenes", "LowRegister", "studio", f"scene_{i:02d}") for i in (1, 2, 4)]),
    ]
    save(dest / "excerpts.json", metadata)
    return metadata


def build(out, prior, dest):
    """The portable single file contains the scenes, ROOM24 narrator and all 40 DEV10 triplets."""
    previews(out, prior, dest)
    root = dest / "Full"
    media = root / "audio"
    media.mkdir(parents=True, exist_ok=True)
    rows = []
    short = []
    ledger = []
    for name, title in TITLES.items():
        compare = ("Rebuilt", "Clear", "F5_Direct") if name == "dev10" else ("Rebuilt", "Clear")
        for area, variants in (("studio", NATIVE), ("reference" if name == "dev10" else "clone", compare)):
            compact = (
                area == "reference"
                or (area == "studio" and name in ("scenes", "room24"))
                or (area == "clone" and name == "scenes")
            )
            batches = [grid(out, prior, name, v) for v in variants]
            for paired in zip(*(g[2] for g in batches), strict=True):
                first = paired[0]
                item = dict(
                    area=area,
                    set=name,
                    category=title,
                    speaker=first["sp"],
                    uid=first["uid"],
                    text=first["text"],
                )
                tracks, inline = [], []
                for variant, (folder, group, _), r in zip(variants, batches, paired, strict=True):
                    if (r["uid"], r["sp"], r["text"]) != (first["uid"], first["sp"], first["text"]):
                        raise ValueError("Invalid listening pair")
                    data = (folder / r["wav"]).read_bytes()
                    _, peaks = inspect_audio(data, r["frames"])
                    filename = f"{group}-{r['sp']}-{r['uid']}.wav"
                    track = dict(name=NAMES[variant], file=filename, frames=r["frames"], peaks=peaks)
                    path = media / filename
                    if not path.exists() or sha(path) != r["sha256"]:
                        path.write_bytes(data)
                    if sha(path) != r["sha256"]:
                        raise ValueError(f"Changed recording {filename}")
                    ledger.append(
                        dict(
                            **item, file=filename, sha256=r["sha256"], frames=r["frames"], variant=variant
                        )
                    )
                    tracks.append({**track, "src": "audio/" + filename})
                    if compact:
                        inline.append(
                            {
                                **track,
                                "src": "data:audio/wav;base64," + base64.b64encode(data).decode("ascii"),
                            }
                        )
                rows.append(dict(**item, tracks=tracks))
                if compact:
                    short.append(dict(**item, tracks=inline))
    if len({row["file"] for row in ledger}) != len(ledger):
        raise ValueError("Duplicate WAV names")
    template = Path(__file__).with_name("listening.html").read_text(encoding="utf-8")
    if template.count("/*RECORDINGS*/") != 1:
        raise ValueError("Missing insertion point")
    for items, file in ((rows, root / "Start.html"), (short, dest / "Listening-R4.html")):
        payload = json.dumps(items, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
        file.write_text(template.replace("/*RECORDINGS*/", payload), encoding="utf-8")
        print(file.name, len(items), "rows", sum(len(r["tracks"]) for r in items), "WAVs", flush=True)
    save(root / "audio-index.json", ledger)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--prior", type=Path, default=R3)
    p.add_argument("--dest", type=Path, default=DELIVERY)
    p.add_argument("--previews-only", action="store_true")
    a = p.parse_args()
    (previews if a.previews_only else build)(a.out, a.prior, a.dest)
