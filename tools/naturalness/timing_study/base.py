"""An independent continuation of the closed W85b/SV9 measurement set."""

from pathlib import Path
from itertools import product
from ..similarity_study import study as st

NAME = "timing"
HERE = Path(__file__).resolve().parent
DOC = st.REPO / "docs/timing_study"
OUT = st.OUT.parent / "PyBotTTS-Timing"
CACHE = st.CACHE.parent / "timing_study"
DATA = DOC / "results"
MANIFEST = DOC / "timing.json"
SIGNAL = DOC / "timing-acoustics.json"
PRIOR = st.DOCS / "stage-sv9.json"
PIN = "d850ab09fa9bebc7da0105376d939dc7caea35431c57559456e909f04d53bc99"
PREV_ARCHIVE = st.OUT / "PyBotTTS-W85b-SV9.zip"
ARCHIVE_DIGEST = "10f3725c7732078dca9459082adf67d9a868aacb66954beaec1931ecb6cc0547"
MASKS = tuple("".join(m) for m in product("01", repeat=3))
EXTRA = ("edge", "inside", "rime", "smooth", "rim_edge", "rim_inside", "core_inside", "core_rime")
KINDS = MASKS + EXTRA
END = {"000": "111", "111": "reverse"}
CELL_COUNT = 22 * 2 * len(KINDS)
WINDOW = 4
TRANSITION = 5


def check(ok, why):
    if not ok:
        raise ValueError(str(why))


def seal(name, paths, record):
    check(st.sha(PRIOR) == PIN, "SV9 stage changed")
    files = sorted(
        {*paths, PRIOR, HERE / "__init__.py", HERE / "base.py", DOC / (name + "-protocol.md")}
    )
    check(
        all(p.is_relative_to(st.WORK) and p.resolve() == p for p in files),
        "Unexpected source path",
    )
    inputs = {st.rel(p): st.sha(p) for p in files}
    published = st.read(PRIOR)["snapshot"]
    for key, h in inputs.items():
        if key in published:
            check(h == published[key], key)
    obj = {"version": st.token(inputs), "inputs": inputs}
    p = DOC / (name + "-lock.json")
    if record:
        st.save(p, obj)
    check(st.read(p) == obj, "Frozen " + name + " inputs changed")
    return obj["version"]
