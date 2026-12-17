"""Separate the text-only W43b panel from same-utterance W44 diagnostics."""

from __future__ import annotations
import argparse
from ..c0_dynamics.corpus import read
from ..c0_dynamics.control import clean
from ..register_study import playlist
from . import examples as ex, study as st, cross, paired, mixture as m, hint

INDEX = st.DOCS / "hint-audio.json"


def diagnostic(r, a, c, name, labels, hashes, check):
    z = paired.pair(r, a, c, secondary=False)
    waves = {k: ex.render(src) for k, src, n in hint.controls(a, z) if k in labels}
    entry = playlist.publish(
        st.DEST,
        name,
        labels,
        [waves[k] for k in labels],
        sp=r["sp"],
        uid=r["uid"],
        text=r["text"],
        kind="same_utterance_diagnostic",
        only_check=check,
    )
    for take in entry["takes"]:
        key = take["label"]
        if take["input_sha256"] != hashes[r["uid"]][key][0]:
            raise ValueError("Changed diagnostic")
        take["uses_reference"] = key != "plan"
    print(name, r["text"], entry["sha256"], flush=True)
    entry["seed"] = r["seed"]
    return entry


def main(check=False):
    report = read(st.DOCS / "cross.json")
    hints = read(st.DOCS / "hint.json")
    if report["version"] != cross.tag() or hints["version"] != hint.tag():
        raise ValueError("Changed experiments")
    r, info = ex.material("welt_probe_02")
    a = m.setup(*info)
    keys = ("plan", "split", "mix")
    y = [ex.render(cross.create(a, key)) for key in keys]
    rows = [ex.publish("55-Split", r, keys, y, check, report["pcm"][r["uid"]])]
    rows.append(
        diagnostic(
            r,
            a,
            info[0],
            "56-Landmarks",
            ("plan", "volume", "shape", "thirds", "dense"),
            hints["pcm"],
            check,
        )
    )
    r, info = ex.material("welt_probe_03")
    rows.append(
        diagnostic(
            r,
            m.setup(*info),
            info[0],
            "57-Sequence",
            ("plan", "flip", "thirds"),
            hints["pcm"],
            check,
        )
    )
    if check and not INDEX.exists():
        raise ValueError("Missing original manifest")
    st.preserve(INDEX, rows)
    clean()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    main(p.parse_args().check)
