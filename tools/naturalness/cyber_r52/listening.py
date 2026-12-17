"""Make offline listening pages, preserving the original PCM24 bytes and all trial identities."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from tools.naturalness.cyber_r3.common import SPEAKERS, read, save, sha
from tools.naturalness.cyber_r5.listening import RATE, all_takes, payload, take
from tools.naturalness.cyber_r5.release_data import TITLES as OLD_TITLES
from .corpus import ARMS, FRESH, NEURAL, OUT, SETS, lines
from .freeze import verify
from .report import load_grid
from .reels import NAMES, make as comparisons
from .stories import DELIVERY, SCRIPTS, check_story

ASSETS = Path(__file__).with_name("player")
THEME = ASSETS.parents[1] / "cyber_r5" / "player" / "style.css"
PORTABLE = "PyBotTTS-R5.2-Listen.zip"
SHORT = ("dev10",)
FULL = (*SHORT, FRESH, *(s for s in SETS if s not in (*SHORT, FRESH)))
TITLES = {**OLD_TITLES, "window36": "日常 36 句", FRESH: "新增 40 句"}


def active_level(raw: bytes) -> float:
    """RMS in active 20 ms frames. A browser can attenuate the louder side of a pair."""
    encoded = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
    pcm = encoded[:, 0] | (encoded[:, 1] << 8) | (encoded[:, 2] << 16)
    signal = ((pcm ^ 0x800000) - 0x800000) / 8388608.0
    size = RATE // 50
    energy = np.mean(np.pad(signal, (0, -len(signal) % size)).reshape(-1, size) ** 2, axis=1)
    gate = max(1.0e-12, np.percentile(energy, 95) * 10 ** (-25 / 10))
    active = energy[energy >= gate]
    if not active.size:
        raise ValueError("Missing active speech")
    return float(np.sqrt(active.mean()))


def pack(library, sets):
    result = dict(library, tables={name: library["tables"][name] for name in sets})
    hashes = [item["sha256"] for item in all_takes(result)]
    result["count"] = len(hashes)
    result["id"] = sha256((library["checksum"] + "".join(hashes)).encode()).hexdigest()
    return result


def make_library(dest, out=OUT, *, check=False, short=False):
    version = verify()
    if not check:
        (dest / "takes").mkdir(parents=True, exist_ok=True)
    stories = [check_story(dest, story, version) for story in SCRIPTS]
    sets = SHORT if short else FULL
    tables = {}
    for name in sets:
        prompts = {r["uid"]: dict(id=r["uid"], text=r["text"], voices={}) for r in lines(name)}
        for arm in (*ARMS, NEURAL) if name == "dev10" else ARMS:
            folder, _, rows = load_grid(out, name, arm, version)
            for row in rows:
                entry = prompts[row["uid"]]
                if row["text"] != entry["text"]:
                    raise ValueError(f"Prompt does not match recording in {name}")
                item = take(dest, folder / row["wav"], row, check=check)
                item["level"] = active_level(payload(dest / item["file"]))
                entry["voices"].setdefault(row["sp"], {})[arm] = item
        tables[name] = list(prompts.values())
        print(name, len(prompts), flush=True)
    library = pack(
        dict(
            version="5.2",
            checksum=version,
            rate=RATE,
            stories=stories,
            tables=tables,
            titles={s: TITLES[s] for s in sets},
            labels=NAMES,
            speakers=list(SPEAKERS),
        ),
        sets,
    )
    if library["count"] != (210 if short else 2794):
        raise ValueError("Incomplete listening library")
    path = dest / ("quick.json" if short else "library.json")
    if check:
        if read(path) != library:
            raise ValueError(f"Missing or stale index {path}")
    else:
        save(path, library)
    return library


def page(library):
    def source(name):
        return (ASSETS / name).read_text(encoding="utf8")

    body = source("page.html")
    content = json.dumps(library, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    escaped = content.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    for slot, value in (
        ("__CSS__", THEME.read_text(encoding="utf8") + "\n" + source("style.css")),
        ("__JS__", source("trials.js") + "\n" + source("app.js")),
        ("__SAMPLES__", escaped),
    ):
        if body.count(slot) != 1:
            raise ValueError(f"Missing or repeated slot {slot}")
        body = body.replace(slot, value)
    return body.encode("utf8")


def publish(path, data, check):
    if check:
        if path.read_bytes() != data:
            raise ValueError(f"Changed page {path}")
    else:
        temp = path.with_suffix(".tmp")
        temp.write_bytes(data)
        temp.replace(path)


def portable(dest, library, home, *, check):
    included = {r["file"]: r["sha256"] for r in [*all_takes(library), *library["stories"]]}
    for r in library["stories"]:
        rel = r["file"].replace(".wav", ".json")
        included[rel] = sha(dest / rel)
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
            raise ValueError("Unexpected files in the listening archive")
        for rel, digest in hashes.items():
            if sha256(archive.read(rel)).hexdigest() != digest:
                raise ValueError(f"Archive digest mismatch {rel}")
    if not check:
        tmp.replace(target)
    print(target.name, f"{target.stat().st_size/2**20:.1f} MiB", flush=True)


def build(dest=DELIVERY, out=OUT, *, short=False, check=False):
    library = make_library(dest, out, check=check, short=short)
    comparisons(dest, out, check=check)
    if not short:
        publish(dest / "Start.html", page(library), check)
    lite = pack(dict(library, titles={s: TITLES[s] for s in SHORT}), SHORT)
    if not short:
        if check:
            if read(dest / "quick.json") != lite:
                raise ValueError("Quick and full listening pages use different audio")
        else:
            save(dest / "quick.json", lite)
    home = page(lite)
    publish(dest / "Quick.html", home, check)
    portable(dest, lite, home, check=check)
    print("Checked", library["count"], "takes,", len(library["stories"]), "stories", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--dest", type=Path, default=DELIVERY)
    p.add_argument(
        "--short", action="store_true", help="Only DEV10, the eight stories and the reels"
    )
    p.add_argument(
        "--check", action="store_true", help="Check every byte against the scored sources"
    )
    build(**vars(p.parse_args()))
