"""Immutable, non-overwriting research records after W68d."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from ..c0_dynamics.corpus import REPO, WORKSPACE, save, read, digest, fingerprint
from ..source_study import study as ss, local, repertoire as rep

PARENT = REPO / "docs/phrase_study"
STAGE = PARENT / "stage-w68d.json"
PIN = "64e851411476f084b208e458ea4b02c9da10d31c4c889d01a54a3ffd9f37dbbe"
HERE = REPO / "tools/naturalness/articulation_study"
DOCS = REPO / "docs/articulation_study"
CACHE = WORKSPACE / ".cache/articulation_study"
DEST = WORKSPACE / "Downloads/PyBotTTS-Articulation"
SP = rep.SP
NAMES = {"welt": "Welt", **local.LABELS}
SEED = 6391
write = ss.write
preserve = ss.preserve


def key(sp, uid):
    if not sp.isidentifier() or not uid.isidentifier():
        raise ValueError("Unexpected text case")
    return sp + "_" + uid


def origin():
    if fingerprint(STAGE) != PIN:
        raise ValueError("Stage drift")
    return read(STAGE)


def inherit():
    for k, h in origin()["snapshot"].items():
        if k.startswith("PyBot-TTS/tools/naturalness/phrase_study/") or k.endswith(
            "/local-sources.json"
        ):
            yield WORKSPACE / k, h
    # Reuse the exact compiled controls' dependency set. No same-utterance
    # cache or historical audition WAV is needed to render new text.
    for line in (PARENT / "input.sha256").read_text(encoding="utf8").splitlines():
        h, k = line.split("  ", 1)
        if k.endswith((".py", ".npz", ".pyd", "/local-sources.json")) and not k.startswith(
            ".cache/"
        ):
            yield WORKSPACE / k, h


def lock(name, modules, record=False, extras=()):
    if not all(k.isidentifier() for k in (name, *modules)):
        raise ValueError("Unexpected lock")
    deps = [
        STAGE,
        PARENT / "input.sha256",
        DOCS / (name + "-protocol.md"),
        *(HERE / (k + ".py") for k in sorted(set(("study", "__init__", *modules)))),
        *extras,
    ]
    parents = dict(inherit())
    if fingerprint(deps[1]) != origin()["snapshot"][deps[1].relative_to(WORKSPACE).as_posix()]:
        raise ValueError("Old manifest changed")
    inputs = {}
    for p in sorted(set(deps) | set(parents)):
        if not p.is_file() or p.resolve() != p or not p.is_relative_to(WORKSPACE):
            raise ValueError("Unknown input " + str(p))
        h = fingerprint(p)
        if p in parents and h != parents[p]:
            raise ValueError("W68 input changed " + str(p))
        inputs[p.relative_to(WORKSPACE).as_posix()] = h
    token = digest(json.dumps(inputs, sort_keys=True))
    dest = DOCS / (name + "-lock.json")
    if record and not dest.exists():
        if (CACHE / name).exists() or any(
            (DOCS / (name + k)).exists() for k in (".json", ".csv", "-audio.json")
        ):
            raise ValueError("Unregistered measurements")
        save(
            dest,
            dict(
                utc=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                sha256=token,
                inputs=inputs,
            ),
        )
    prior = read(dest)
    if prior["inputs"] != inputs or prior["sha256"] != token:
        raise ValueError("Lock drift " + name)
    return token
