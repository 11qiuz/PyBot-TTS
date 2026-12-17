"""Same-utterance interventions. The text-only starting take is marked separately."""

from __future__ import annotations
import argparse
from ..c0_dynamics.control import clean
from ..c0_dynamics.corpus import read
from ..register_study import playlist
from . import study as st, examples as ex, mixture as m, skeleton as sk

INDEX = st.DOCS / "skeleton-audio.json"
PANELS = (
    ("60-Clock", "welt_probe_02", ("0000", "0100", "0010", "0001", "0111")),
    ("61-Stack", "welt_probe_02", ("0000", "1000", "0111", "1111")),
    ("62-Question", "welt_probe_03", ("0000", "1100", "1110", "1111")),
)


def run(check=False):
    report = read(st.DOCS / "skeleton.json")
    if sk.tag() != report["version"]:
        raise ValueError("Changed study")
    rows = []
    for name, uid, keys in PANELS:
        r, info = ex.material(uid)
        a = m.setup(*info)
        z = sk.teacher(r, a, info[0])
        ys = [sk.play(sk.version(a, z, key)) for key in keys]
        item = playlist.publish(
            st.DEST,
            name,
            keys,
            ys,
            sp="welt",
            uid=uid,
            text=r["text"],
            kind="same_utterance_diagnostic",
            only_check=check,
        )
        for take in item["takes"]:
            key = take["label"]
            if take["input_sha256"] != report["pcm"][uid][key][0]:
                raise ValueError("Not the scored voice")
            take.update(
                uses_reference=key != "0000",
                operations=[k for k, flag in zip(sk.FACTORS, key, strict=True) if flag == "1"],
            )
        item["seed"] = r["seed"]
        rows.append(item)
        print(name, item["sha256"], flush=True)
    if check and not INDEX.exists():
        raise ValueError("Missing original")
    st.preserve(INDEX, rows)
    clean()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
