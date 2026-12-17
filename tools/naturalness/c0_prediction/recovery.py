"""Verify a published bundle without speech data, project imports, or extraction."""

from __future__ import annotations
import argparse
from hashlib import sha256
from pathlib import Path, PureWindowsPath
from zipfile import ZipFile

MEMBERS = "SHA256.txt"
STAGES = (
    ("C0", "前期恢复说明.txt", 176),
    ("R52", "R52恢复说明.txt", 572),
)


def safe(name):
    path = PureWindowsPath(name)
    return bool(
        name
        and not path.anchor
        and path.as_posix() == name
        and ":" not in name
        and not {"..", "."}.intersection(path.parts)
        and not any(c in name for c in "\n\r\0")
    )


def parse(manifest):
    out = {}
    for line in manifest.decode("utf8").splitlines():
        digest, sep, name = line.partition("  ")
        if (
            len(digest) != 64
            or not all(c in "0123456789abcdef" for c in digest)
            or not sep
            or not safe(name)
            or name in out
            or name == MEMBERS
        ):
            raise ValueError("Invalid or duplicate manifest entry")
        out[name] = digest
    if not out or sorted(out) != list(out) or len({k.casefold() for k in out}) != len(out):
        raise ValueError("Noncanonical manifest")
    return out


def check_zip(path):
    """Only read bytes. Never extract or execute any member."""
    with ZipFile(path) as bundle:
        expected = parse(bundle.read(MEMBERS))
        if bundle.namelist() != [*expected, MEMBERS]:
            raise ValueError("Unlisted, missing, reordered or duplicate member")
        for key, digest in expected.items():
            with bundle.open(key) as item:
                if checksum(item) != digest:
                    raise ValueError("Digest mismatch in " + key)
        for code, note, count in STAGES:
            stage = parse(bundle.read(f"snapshots/{code}.sha256"))
            if len(stage) != count or "恢复说明.txt" not in stage:
                raise ValueError("Incomplete stage " + code)
            for key, digest in stage.items():
                name = note if key == "恢复说明.txt" else key
                if expected.get(name) != digest:
                    raise ValueError("Stage mismatch in " + name)
        return len(expected)


def checksum(stream):
    h = sha256()
    for part in iter(lambda: stream.read(1024 * 1024), b""):
        h.update(part)
    return h.hexdigest()


def validate(path, known=None):
    path = Path(path)
    with path.open("rb") as stream:
        digest = checksum(stream)
    if known is None:
        stamp = path.with_suffix(path.suffix + ".sha256")
        if stamp.read_text(encoding="ascii") != f"{digest}  {path.name}\n":
            raise ValueError("External digest mismatch")
    elif known.lower() != digest:
        raise ValueError("Unexpected archive SHA-256")
    return digest, check_zip(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--sha256", help="Known digest instead of the adjacent .sha256 file")
    args = parser.parse_args()
    sha, size = validate(args.path, args.sha256)
    print(sha, size, "files verified including C0 and R5.2")
