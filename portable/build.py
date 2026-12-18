"""Assemble the public, offline P8 ZIP from the tracked runtime allowlist."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EMBED_SHA256 = "91d828c2da3a029b41699e918674a0cb379c02cf20dab9c501306885f837402a"
PTH = "python313.zip\n.\nLib/site-packages\n../PyBot-TTS\n../PyBot-TTS/legacy\n..\nimport site\n"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def allowed():
    names = (HERE / "runtime-files.txt").read_text(encoding="utf-8").splitlines()
    if names != sorted(set(names)):
        raise ValueError("Unsorted or duplicate package inventory")
    for name in names:
        p = ROOT / name
        if (not p.is_file() or not p.resolve().is_relative_to(ROOT)
                or p.relative_to(ROOT).as_posix() != name or ".." in p.parts
                or p.name != "LICENSE" and p.suffix not in {".py", ".npz", ".dict", ".txt", ".json", ".html"}
                or p.relative_to(ROOT).parts[0] not in {
                    "legacy", "pybot_webui", "exp_20_pybot_larynx", "portable", "LICENSE"}):
            raise ValueError(f"Invalid package entry {name!r}")
        yield Path(name)


def copy_app(folder):
    for item in allowed():
        target = folder / "PyBot-TTS" / item
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(ROOT / item, target)
    command = (HERE / "Start.cmd").read_text(encoding="ascii")
    (folder / "Start.cmd").write_bytes(command.replace("\n", "\r\n").encode("ascii"))
    guide = (HERE / "quickstart.txt").read_text(encoding="utf-8")
    (folder / "使用说明.txt").write_text(guide, encoding="utf-8-sig")
    shutil.copyfile(HERE / "requirements.lock", folder / "requirements.lock")


def install(archive, wheels, folder, scratch):
    if sha(archive) != EMBED_SHA256:
        raise ValueError("Wrong CPython 3.13.9 Windows x64 embedded archive")
    runtime = folder / "runtime"
    with zipfile.ZipFile(archive) as source:
        source.extractall(runtime)
    (runtime / "python313._pth").write_text(PTH, encoding="ascii")
    subprocess.run([sys.executable, "-I", "-m", "pip", "--isolated", "install", "--no-index",
                    "--find-links", str(wheels), "--require-hashes", "--no-compile",
                    "--only-binary=:all:", "--disable-pip-version-check", "--no-cache-dir",
                    "--target", str(scratch), "-r", str(HERE / "requirements.lock")], check=True)
    shutil.copytree(scratch, runtime / "Lib" / "site-packages", ignore=shutil.ignore_patterns(
        "__pycache__", "*.pyc", "*.pyo", "test", "tests", "bin", "*.pkl", "*.pickle"))


def package(folder, dest):
    """Seal a fresh directory. Never include saved audio or personal inputs."""
    files = sorted(p for p in folder.rglob("*") if p.is_file())
    for p in files:
        rel = p.relative_to(folder)
        if (not p.resolve().is_relative_to(folder.resolve()) or p.is_symlink()
                or p.suffix.lower() in {".wav", ".flac", ".mp3", ".pkl", ".pickle", ".pt", ".ptl",
                                        ".onnx", ".safetensors", ".pyc"}
                or any(s in (".cache", ".git", "output", "test-output", "clone_profiles") for s in rel.parts)):
            raise ValueError(f"Non-runtime file {rel}")
    check = folder / "SHA256SUMS.txt"
    with check.open("x", encoding="utf-8", newline="\n") as out:
        for p in files:
            out.write(f"{sha(p)}  {p.relative_to(folder).as_posix()}\n")
    with zipfile.ZipFile(dest, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as result:
        for p in [*files, check]:
            result.write(p, p.relative_to(folder.parent).as_posix())
    digest = sha(dest)
    dest.with_suffix(".zip.sha256").write_text(f"{digest}  {dest.name}\n", encoding="ascii")
    print(f"{digest}  {dest}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embed", type=Path, required=True)
    parser.add_argument("--wheels", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 13) or sys.platform != "win32" or sys.maxsize < 2**32:
        parser.error("Use Windows x64 CPython 3.13 to assemble the release")
    dest = args.out.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    folder = dest / "PyBot-TTS-P8"
    folder.mkdir()
    copy_app(folder)
    install(args.embed.resolve(), args.wheels.resolve(), folder, dest / "packages")
    package(folder, dest / "PyBot-TTS-P8-Windows-x64.zip")


if __name__ == "__main__":
    main()
