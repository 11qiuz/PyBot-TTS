"""Portable content check for the SV10 release, using Python 3.11+ stdlib only."""

import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import stat
import wave
import zipfile

PREVIOUS = "10f3725c7732078dca9459082adf67d9a868aacb66954beaec1931ecb6cc0547"
PARENT_LIST = "a647a401ea3cc544ca09e9eb3a57f0d3406828e0fa976cafaf0211ae8cc1b626"
PARENT_STAGE = "d850ab09fa9bebc7da0105376d939dc7caea35431c57559456e909f04d53bc99"
ROOT = "PyBot-TTS/docs/timing_study/"
MODULES = "PyBot-TTS/tools/naturalness/timing_study/"
PUBLIC = "Downloads/PyBotTTS-Timing/"
INVENTORY = "members-sv10.sha256"
STAGE = ROOT + "stage-sv10.json"
PORTABLE = "verify_timing.py"
NOTE = "00-SV10.txt"


def require(ok, why):
    if not ok:
        raise ValueError(str(why))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def safe(k):
    x = PurePosixPath(k)
    require(
        x.as_posix() == k
        and not x.is_absolute()
        and x.parts
        and all(a not in k for a in ("\\", "\0", ":", "\n", "\r"))
        and ".." not in x.parts
        and all(a.strip(" .") == a for a in x.parts),
        "Unexpected path",
    )
    return k


def inventory(data):
    files = {}
    for s in data.decode().splitlines():
        h, k = s.split("  ", 1)
        require(re.fullmatch(r"[0-9a-f]{64}", h) and k not in files, "Non-unique manifest")
        files[safe(k)] = h
    require(
        sorted(files) == list(files) and len({x.casefold() for x in files}) == len(files),
        "Invalid file list",
    )
    return files


def verify(read, names=None):
    old = read("members.sha256")
    require(sha(old) == PARENT_LIST, "Wrong parent list")
    previous = inventory(old)
    previous["members.sha256"] = PARENT_LIST
    require(
        len(previous) == 383
        and previous["PyBot-TTS/docs/similarity_study/stage-sv9.json"] == PARENT_STAGE,
        "Wrong release",
    )
    current = inventory(read(INVENTORY))
    require(
        INVENTORY not in current and all(current[k] == v for k, v in previous.items()),
        "Parent changed",
    )
    if names is not None:
        require(
            len(names) == len(current) + 1 and set(names) == set(current) | {INVENTORY},
            "Unexpected ZIP inventory",
        )
    for k, v in current.items():
        data = read(k)
        require(sha(data) == v, "Different file " + k)
        if k.endswith(".wav"):
            with wave.open(io.BytesIO(data), "rb") as f:
                n = f.getnframes()
                require(
                    n > 0
                    and (f.getnchannels(), f.getframerate(), f.getsampwidth()) == (1, 24000, 3)
                    and len(f.readframes(n)) == 3 * n,
                    k,
                )
    stage = json.loads(read(STAGE))
    require(
        stage["name"] == "SV10"
        and stage["parent"] == PREVIOUS
        and stage["prior"] == PARENT_STAGE,
        "Incompatible stage",
    )
    extra = {
        k: v for k, v in current.items() if k not in previous and k not in (STAGE, NOTE, PORTABLE)
    }
    require(
        extra == stage["snapshot"] and current[PORTABLE] == current[MODULES + "verify_timing.py"],
        "Snapshot mismatch",
    )
    exact = {"Blind/试听说明.md", "Blind/152-Welt.wav", "Blind/153-Welt.wav"}
    require(
        {k[len(PUBLIC) :] for k in extra if k.startswith(PUBLIC)} == exact, "Wrong public files"
    )
    require(
        all(
            k.startswith((ROOT, MODULES, PUBLIC))
            and PurePosixPath(k).suffix in (".py", ".csv", ".md", ".txt", ".json", ".wav")
            and (not k.endswith(".wav") or k.startswith(PUBLIC))
            for k in extra
        ),
        "Out-of-scope data",
    )
    key = json.loads(read(ROOT + "answer-key.json"))
    manifest = json.loads(read(ROOT + "timing.json"))
    rows = {z["id"]: z for z in manifest["rows"]}
    require(
        key["source"] == extra[ROOT + "timing.json"]
        and len(rows) == len(manifest["rows"]) == 704,
        "Experiment membership",
    )
    require(
        len(key["items"]) == 2 and {x["number"] for x in key["items"]} == {152, 153}, "Auditions"
    )
    for z in key["items"]:
        require(
            z["sha256"] == current[PUBLIC + "Blind/" + z["file"]] and len(z["takes"]) == 5,
            "Wrong listening groups",
        )
        for take in z["takes"]:
            r = rows[take["id"]]
            require(
                take["sha256"] == r["sha256"] and r["text"] == z["text"], "Wrong backing stimulus"
            )
    for name in ("timing", "listening", "score", "signal", "actual", "physical"):
        lock = json.loads(read(ROOT + name + "-lock.json"))
        raw = json.dumps(
            lock["inputs"], ensure_ascii=False, separators=(",", ":"), sort_keys=True
        ).encode()
        require(sha(raw) == lock["version"], "Changed " + name + " inputs")
        for rel, h in lock["inputs"].items():
            if rel in current:
                require(h == current[rel], rel)
    require(current[ROOT + "audit.json"] == stage["audit"], "Missing audit")
    supplement = json.loads(read(ROOT + "actual.json"))
    checks = json.loads(read(ROOT + "physical-audit.json"))
    require(
        extra[ROOT + "physical-audit.json"] == stage["supplement"]
        and checks["results"] == extra[ROOT + "results/physical.json"]
        and checks["source"] == extra[ROOT + "actual.json"]
        and checks["code"] == extra[MODULES + "physical_audit.py"]
        and checks["correction"] == extra[MODULES + "physical_summary.py"]
        and checks["pairs"] == checks["matched"] == 44,
        "Changed physical matching data",
    )
    planned = {(r["uid"], r["carrier"]): r for r in supplement["rows"]}
    expected = {(r["uid"], r["carrier"]) for r in rows.values()}
    require(
        set(planned) == expected and len(planned) == len(supplement["rows"]) == 44,
        "Incomplete matched conditions",
    )
    for (uid, carrier), row in planned.items():
        meta = supplement["metadata"][uid + "_" + str(carrier)]
        require(
            row["sha256"] == meta["sha256"]
            and row["shape"] == meta["reduced"]
            and row["coefficient"] == meta["coefficient"],
            uid,
        )
    clips = [k for k in current if k.endswith(".wav")]
    blind = sorted(int(PurePosixPath(k).name[:3]) for k in clips if "/Blind/" in k)
    require(len(clips) == 76 and blind == list(range(135, 154)), "Listening files")
    return dict(
        files=len(current) + 1,
        prior_files=len(previous),
        wav=len(clips),
        blind=len(blind),
        grid=len(rows),
        supplemental=len(planned),
    )


def folder(path):
    root = path.resolve()

    def read(k):
        p = root / safe(k)
        require(p.resolve() == p and p.is_relative_to(root) and p.is_file(), k)
        return p.read_bytes()

    return verify(read)


def archive(path, expected=None):
    if expected is not None:
        require(digest(path) == expected.lower(), "Wrong ZIP digest")
    with zipfile.ZipFile(path) as z:
        entries = z.infolist()
        require(
            len(entries) < 1000 and sum(x.file_size for x in entries) < 512 * 1024 * 1024,
            "Unexpected archive size",
        )
        for x in entries:
            safe(x.filename)
            require(not x.is_dir() and not stat.S_ISLNK(x.external_attr >> 16), x.filename)
        return verify(z.read, z.namelist())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("path", type=Path, nargs="?", default=Path(__file__).parent)
    p.add_argument("--sha256")
    args = p.parse_args()
    if args.path.is_dir():
        require(args.sha256 is None, "--sha256 requires an archive")
        result = folder(args.path)
    else:
        result = archive(args.path, args.sha256)
        print("SHA-256", digest(args.path))
    print("Verified", result)
