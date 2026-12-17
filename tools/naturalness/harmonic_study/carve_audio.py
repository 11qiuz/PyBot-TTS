"""W50. Two directions, one unmodified clock in each file."""

import argparse
from ..c0_dynamics.corpus import read
from ..register_study import playlist
from . import study as st, carve

INDEX = st.DOCS / "carve-audio.json"
PANELS = (
    ("70-Erasure", "c0", ("0000", "1000", "1100", "1111")),
    ("71-Colour", "plan", ("0000", "1000", "1100", "1111")),
)


def run(check=False):
    table = read(st.DOCS / "carve.json")
    if carve.tag() != table["version"]:
        raise ValueError("Old result")
    r = next(v for v in st.panel() if v["uid"] == "welt_probe_02")
    pair = carve.build(r)
    rows = []
    for name, origin, keys in PANELS:
        ys = [carve.speech(pair.transfer[origin], key, origin) for key in keys]
        item = playlist.publish(
            st.DEST,
            name,
            keys,
            ys,
            sp="welt",
            uid=r["uid"],
            text=r["text"],
            kind="same_utterance_diagnostic",
            only_check=check,
        )
        for take in item["takes"]:
            key = take["label"]
            if take["input_sha256"] != table["pcm"][r["uid"]][origin + key][0]:
                raise ValueError("Unregistered voice")
            take.update(clock=origin, uses_reference=origin == "c0" or key != "0000")
        item["seed"] = r["seed"]
        rows.append(item)
        print(name, item["sha256"])
    if check and not INDEX.exists():
        raise ValueError("Missing original")
    st.preserve(INDEX, rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
