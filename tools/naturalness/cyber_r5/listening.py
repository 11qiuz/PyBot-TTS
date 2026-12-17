"""Publish local, relocatable listening files from the same PCM24 bytes used for scoring."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import wave
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from tools.naturalness.cyber_r3.common import DEFAULT_OUT as R3, SPEAKERS, read, save, sha
from tools.naturalness.cyber_r4.corpus import OUT as R4
from .corpus import FRESH, PROOF, SETS, lines
from .freeze import verify
from .release_data import NEURAL, NAMES, TITLES, VARIANTS, grid
from .readings import parse
from .stories import DELIVERY, SCRIPTS

ASSETS = Path(__file__).with_name("player")
RATE = 24000
SHORT = ("dev10", "scenes")
FULL = ("dev10", "scenes", FRESH, *SETS[1:-1])
PORTABLE = "PyBotTTS-R5.1-Listen.zip"
# An identical replay for each voice and version, including the long-number failure.
REELS = (
    ("01-Question", "dev10", "SSB02730124", "welt", ("Natural", "Connected", NEURAL)),
    ("02-Piano", "fresh12", "f_102", "ssb0005", ("Natural", "Connected")),
    ("03-Numbers", "dev10", "SSB02730128", "ssb0073", ("Natural", "Connected", NEURAL)),
    ("04-Rain", "scenes", "scene_02", "studio", ("Soft", "Casual")),
    ("05-Try", "dev10", "SSB03940005", "sparkle", ("Natural", "Connected", NEURAL)),
)


def payload(path):
    with wave.open(str(path), "rb") as file:
        if file.getparams()[:3] != (1, 3, RATE):
            raise ValueError(f"Expected mono PCM24 at 24 kHz in {path}")
        frames = file.getnframes()
        raw = file.readframes(frames)
    if not frames or len(raw) != frames * 3:
        raise ValueError(f"Short read in {path}")
    return raw


def envelope(raw, width=140):
    """Small peak meter in the page. The WAV itself is never re-encoded."""
    pcm = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
    values = pcm[:, 0] | (pcm[:, 1] << 8) | (pcm[:, 2] << 16)
    x = np.abs((values ^ 0x800000) - 0x800000) / 8388608.0
    starts = np.linspace(0, len(x), width, endpoint=False, dtype=int)
    peaks = np.maximum.reduceat(x, starts)
    return np.rint(89.0 * np.sqrt(peaks / max(peaks.max(), 1e-7))).astype(int).tolist()


def take(dest, source, row, *, check=False):
    digest = row["sha256"]
    rel = "takes/" + digest[:24] + ".wav"
    target = dest / rel
    if not target.is_file() or sha(target) != digest:
        if check:
            raise ValueError(f"Missing or changed take: {rel}")
        tmp = target.with_suffix(f".{os.getpid()}.tmp")
        shutil.copyfile(source, tmp)
        if sha(tmp) != digest:
            raise ValueError(f"Corrupt source {source}")
        tmp.replace(target)
    raw = payload(target)
    if len(raw) != row["frames"] * 3:
        raise ValueError(f"Frame mismatch at {rel}")
    result = dict(file=rel, sha256=digest, frames=row["frames"], wave=envelope(raw))
    if "seed" in row:
        result["seed"] = row["seed"]
    return result


def check_story(dest, code, title, kind, lines, *, number):
    meta = read(dest / "stories" / f"{code}.json")
    path = dest / "stories" / f"{code}.wav"
    if (meta["title"], meta["kind"], meta["file"], meta["sha256"]) != (
        title,
        kind,
        path.relative_to(dest).as_posix(),
        sha(path),
    ):
        raise ValueError(f"Story mismatch for {code}")
    raw = payload(path)
    cursor = 0
    if meta["sample_rate"] != RATE:
        raise ValueError(f"Unexpected sampling rate in {code}")
    for j, (line, cue) in enumerate(zip(lines, meta["cues"], strict=True)):
        engine, mode = (
            ("spoken_r5_1", "casual")
            if line.speaker == "studio"
            else ("cyber_larynx_r5_1", "connected_speech")
        )
        if (
            cue.get("script", cue["text"]),
            cue["text"],
            cue["speaker"],
            cue["rate"],
            cue["gap_ms"],
            cue["seed"],
            cue["engine"],
            cue["mode"],
        ) != (
            line.text,
            parse(line.text)[0],
            line.speaker,
            line.rate,
            line.gap_ms,
            8120 + 20 * number + j,
            engine,
            mode,
        ):
            raise ValueError(f"Line mismatch in {code}")
        gap = line.gap_ms * 24
        if (
            cue["frames"] <= 0
            or cue["offset"] != cursor + gap
            or any(raw[3 * cursor : 3 * (cursor + gap)])
        ):
            raise ValueError(f"Unexpected join in {code}")
        cursor += gap + cue["frames"]
    if 3 * cursor != len(raw) or meta["frames"] != cursor:
        raise ValueError(f"Unexpected length for {code}")
    return dict(meta, wave=envelope(raw))


def make_library(dest, out=PROOF, previous=R4, prior=R3, *, check=False):
    checksum = verify()
    if not check:
        (dest / "takes").mkdir(parents=True, exist_ok=True)
    stories = [check_story(dest, *story, number=i) for i, story in enumerate(SCRIPTS)]
    tables = {}
    count = 0
    for name in FULL:
        prompts = {r["uid"]: dict(id=r["uid"], text=r["text"], voices={}) for r in lines(name, prior)}
        for arm in (*VARIANTS, NEURAL) if name == "dev10" else VARIANTS:
            root, group, rows = grid(out, previous, prior, name, arm)
            for r in rows:
                data = take(dest, root / r["wav"], r, check=check)
                prompts[r["uid"]]["voices"].setdefault(r["sp"], {})[arm] = data
                count += 1
        tables[name] = list(prompts.values())
        print(name, len(prompts), count, flush=True)
    library = dict(
        version="5.1",
        checksum=checksum,
        rate=RATE,
        stories=stories,
        tables=tables,
        titles=TITLES,
        labels=NAMES,
        speakers=list(SPEAKERS),
        count=count,
    )
    if check:
        if read(dest / "library.json") != library:
            raise ValueError("Library does not match scored files")
    else:
        save(dest / "library.json", library)
    return library


def make_reels(dest, library, *, check=False):
    folder = dest / "compare"
    if not check:
        folder.mkdir(parents=True, exist_ok=True)
    reel_list = []
    for name, group, uid, sp, arms in REELS:
        prompt = next(p for p in library["tables"][group] if p["id"] == uid)
        choices = prompt["voices"][sp]
        raw = bytearray()
        takes = []
        for arm in arms:
            item = choices[arm]
            if raw:
                raw.extend(bytes(14400 * 3))
            start = len(raw) // 3
            data = payload(dest / item["file"])
            raw.extend(data)
            takes.append(
                dict(
                    arm=arm,
                    version=NAMES[arm],
                    source=item["file"],
                    sha256=item["sha256"],
                    offset=start,
                    frames=len(data) // 3,
                )
            )
        target = folder / (name + ".wav")
        tmp = target if check else target.with_suffix(".tmp.wav")
        if not check:
            with wave.open(str(tmp), "wb") as w:
                w.setparams((1, 3, RATE, 0, "NONE", "not compressed"))
                w.writeframes(raw)
        if payload(tmp) != raw:
            raise ValueError(f"PCM comparison failed in {name}")
        if not check:
            tmp.replace(target)
        reel_list.append(
            dict(
                file=target.name,
                sha256=sha(target),
                sample_rate=RATE,
                speaker=sp,
                text=prompt["text"],
                takes=takes,
            )
        )
    if check:
        if read(folder / "index.json") != reel_list:
            raise ValueError("Comparison index mismatch")
    else:
        save(folder / "index.json", reel_list)


def page(library):
    body = (ASSETS / "page.html").read_text(encoding="utf-8")
    encoded = json.dumps(library, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    for slot, value in (
        ("__CSS__", (ASSETS / "style.css").read_text(encoding="utf-8")),
        ("__JS__", (ASSETS / "app.js").read_text(encoding="utf-8")),
        ("__SAMPLES__", encoded.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")),
    ):
        if body.count(slot) != 1:
            raise ValueError(slot)
        body = body.replace(slot, value)
    return body.encode("utf-8")


def all_takes(library):
    for table in library["tables"].values():
        for prompt in table:
            for versions in prompt["voices"].values():
                yield from versions.values()


def portable(dest, library, *, check=False):
    lite = dict(library, tables={name: library["tables"][name] for name in SHORT})
    lite["count"] = sum(1 for _ in all_takes(lite))
    rows = list(all_takes(lite)) + lite["stories"]
    included = {r["file"]: r["sha256"] for r in rows}
    for r in lite["stories"]:
        rel = r["file"].replace(".wav", ".json")
        included[rel] = sha(dest / rel)
    home = page(lite)
    hashes = {**included, "Start.html": sha256(home).hexdigest()}
    manifest = "".join(f"{v}  {k}\n" for k, v in sorted(hashes.items())).encode()
    target = dest / PORTABLE
    tmp = target if check else target.with_suffix(".tmp.zip")
    if not check:
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=3) as archive:
            archive.writestr("Start.html", home)
            for rel in sorted(included):
                archive.write(dest / rel, rel)
            archive.writestr("SHA256.txt", manifest)
    with ZipFile(tmp) as archive:
        if (
            sorted(archive.namelist()) != sorted([*hashes, "SHA256.txt"])
            or archive.read("SHA256.txt") != manifest
        ):
            raise ValueError("Invalid offline archive")
        # Reading each full entry verifies its ZIP CRC as well as the digest below.
        for rel, digest in hashes.items():
            if sha256(archive.read(rel)).hexdigest() != digest:
                raise ValueError(f"Changed entry in archive: {rel}")
    if not check:
        tmp.replace(target)
    print(f"{target}  {target.stat().st_size/2**20:.1f} MiB", flush=True)


def build(dest=DELIVERY, *, out=PROOF, previous=R4, prior=R3, reuse=False, data_only=False, check=False):
    library = make_library(dest, out, previous, prior, check=check or reuse)
    make_reels(dest, library, check=check)
    if not data_only:
        if check:
            if (dest / "Start.html").read_bytes() != page(library):
                raise ValueError("Offline page differs from checked audio or source")
        else:
            tmp = dest / "Start.tmp.html"
            tmp.write_bytes(page(library))
            tmp.replace(dest / "Start.html")
        portable(dest, library, check=check)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest", type=Path, default=DELIVERY)
    p.add_argument("--out", type=Path, default=PROOF)
    p.add_argument("--previous", type=Path, default=R4)
    p.add_argument("--prior", type=Path, default=R3)
    p.add_argument("--reuse", action="store_true")
    p.add_argument("--check", action="store_true", help="Read-only verification against scored WAVs")
    p.add_argument("--data-only", action="store_true")
    build(**vars(p.parse_args()))
