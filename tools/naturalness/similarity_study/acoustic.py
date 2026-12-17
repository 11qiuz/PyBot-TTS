"""Read only the emitted waveform. Separate process from ASR and speaker models."""

from __future__ import annotations
import argparse
from pathlib import Path
import re
import numpy as np
import soundfile as sf
from ..source_study import ear
from ..c0_dynamics import corpus as train
from ..c0_dynamics.control import stream, clean
from . import study as st, registry as reg

# One fixed Praat range per speaker for all engines, including high/low tests.
CENTERS = dict(
    welt=103.29936218261719,
    huo=332.11859130859375,
    zhuang=215.5374755859375,
    ssb0073=148.0,
    ssb0005=205.0,
    sparkle=260.0,
)


def samples(rows):
    unique = {}
    for r in rows:
        code = r["sha256"]
        if code in unique and r["sp"] != unique[code]["sp"]:
            raise ValueError("Same audio assigned to different speakers")
        unique[code] = r
    return list(unique.values())


def point(row):
    clean()
    x, sr = sf.read(reg.verify(row))
    seconds = len(x) / sr
    center = CENTERS[row["sp"]]
    f = ear.pitch(x, int(seconds / 0.005), center, sr=sr)
    v = f[f > 0]
    if not v.size:
        raise ValueError("No voiced frames in " + row["id"])
    p10, p50, p90 = map(float, np.percentile(v, [10, 50, 90]))
    ceiling = min(625, max(310, center * 2.4))
    floor = min(120, max(58, center * 0.45))
    return row["sha256"], dict(
        seconds=seconds,
        voiced_s=0.005 * len(v),
        f10=p10,
        f50=p50,
        f90=p90,
        range_st=12 * np.log2(p90 / p10),
        at_limit=float(np.mean((v <= floor * 1.03) | (v >= ceiling * 0.97))),
        rms_db=10 * np.log10(max(1e-12, np.mean(x**2))),
        peak=float(abs(x).max()),
        fullscale=int((abs(x) > 0.99999).sum()),
    )


def path(panel):
    if panel not in reg.PANELS:
        raise ValueError(panel)
    return st.DOCS / (panel + "-acoustics.json")


def overlap():
    listed = train.registry()
    lines = {train.normalized(v[-1]) for v in listed.values()}
    names = set()
    full = set()
    for bank in ("male", "bz"):
        with np.load(train.BANK / bank / "units.npz", allow_pickle=False) as f:
            names.update(f["train_ids"].tolist())
            if bank == "bz":
                from collections import defaultdict

                groups = defaultdict(list)
                for u in f["tokens"]:
                    groups[int(u["uid"])].append(str(u["hanzi"]))
                full.update(train.normalized("".join(words)) for words in groups.values())
    full.update(
        train.normalized(x["text"])
        for x in st.read(train.BCAST / "manifest_broadcast.json")["utterances"]
        if x["id"] in names
    )
    source = {
        train.normalized(v["text"])
        for v in st.read(reg.LEGACY / "speakers.json")["items"]
        if v["sp"] == "welt"
    }
    source.update(
        train.normalized(v["text"])
        for v in st.read(reg.LEGACY / "longer.json")["items"]
        if v["part"] == "more"
    )
    source.update(train.normalized(q["transcript"]) for q in st.read(st.LOCAL).values())
    return dict(names=names, registry=lines, full=full, source=source)


def matches(rows):
    known = overlap()
    data = {}
    for d in rows:
        if d["panel"] == "real":
            continue
        text = train.normalized(d["text"])
        if text in data:
            continue
        key = re.sub("^bznsyp_", "", d["uid"])
        data[text] = dict(
            identifier=key in known["names"],
            **{k: text in known[k] for k in ("registry", "full", "source")},
        )
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", choices=reg.PANELS)
    parser.add_argument("--workers", type=int, default=2)
    a = parser.parse_args()
    rows = reg.inputs(a.panel)
    records = dict(stream(point, samples(rows), a.workers))
    known = matches(rows)
    data = dict(
        source=st.sha(reg.path(a.panel)),
        code=st.sha(Path(__file__).resolve()),
        praat=st.sha(ear.LIB),
        centers=CENTERS,
        signals=records,
        text_matches=known,
    )
    st.save(path(a.panel), data)
    print(
        a.panel,
        len(records),
        "signals",
        len(known),
        "lines",
        sum(x["fullscale"] for x in records.values()),
        "clipped samples",
        flush=True,
    )


if __name__ == "__main__":
    main()
