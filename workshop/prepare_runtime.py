"""Prepare an isolated Windows runtime from three local, hash-pinned ZIP inputs."""
import argparse
import hashlib
from pathlib import Path
import shutil
import zipfile

P8 = "PyBot-TTS-P8-Windows-x64.zip"
PINS = {
    P8: "52da072484a320436a49814e489daf5a7471736ff3b6462139e35ab1452b4243",
    "zstandard-0.24.0-cp313-cp313-win_amd64.whl": "d64899cc0f33a8f446f1e60bffc21fa88b99f0e8208750d9144ea717610a80ce",
    "praat_parselmouth-0.4.7-cp313-cp313-win_amd64.whl": "e3bfe1fc8d0f0252766978affa2e7f9b68876540688dfb9c56535fcaa2f4776a",
}


def build(p8, wheels, out):
    out = out.resolve()
    out.mkdir(exist_ok=False, parents=True)
    for name, sha in PINS.items():
        asset = p8 if name == P8 else wheels / name
        with asset.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != sha:
                raise ValueError(f"Unexpected archive: {name}")
        with zipfile.ZipFile(asset) as z:
            for member in z.infolist():
                if member.is_dir():
                    continue
                rel = Path(member.filename)
                if name == P8:
                    prefix = Path("PyBot-TTS-P8/runtime")
                    if not rel.is_relative_to(prefix):
                        continue
                    rel = rel.relative_to(prefix)
                    if ("tests" in rel.parts or rel.suffix in (".whl", ".pyc")
                            or rel.name == "python313._pth"):
                        continue
                else:
                    rel = Path("Lib/site-packages") / rel
                dst = (out / rel).resolve()
                if not dst.is_relative_to(out):
                    raise ValueError(rel)
                dst.parent.mkdir(parents=True, exist_ok=True)
                with dst.open("xb") as target, z.open(member) as source:
                    shutil.copyfileobj(source, target)
    (out / "python313._pth").write_text(
        "python313.zip\n.\nLib/site-packages\n../workshop\nimport site\n", encoding="ascii")
    print("Windows x64 runtime ready")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("p8", type=Path)
    cli.add_argument("wheels", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    build(args.p8, args.wheels, args.out)
