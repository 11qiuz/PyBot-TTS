"""Restore score.write's column order when re-reading sorted-key JSON.

The registered statistical program is used unchanged, including its exact CSV check.
"""

from unittest.mock import patch
from . import base as b, effects, score
from ..similarity_study import study as st, observations as ob


def original_order(values):
    first = st.read(b.MANIFEST)["rows"][0]
    signal = st.read(b.SIGNAL)["signals"][first["sha256"]]
    fields = (
        *first,
        "prediction",
        "edits",
        "n",
        *signal,
        *(m + "_" + a for m in ob.MODELS for a in ("ind", "prompt")),
    )
    b.check(
        len(fields) == len(set(fields))
        and len(values) == b.CELL_COUNT
        and all(set(v) == set(fields) for v in values),
        "Unexpected observation schema",
    )
    return [{k: v[k] for k in fields} for v in values]


def main():
    read = st.read
    saved = read(score.RAW)
    restored = original_order(saved["data"])
    b.check(
        restored == saved["data"]
        and ob.table(restored) == (b.DATA / "utterances.csv").read_bytes(),
        "CSV and measurements differ",
    )

    def load(path):
        return dict(saved, data=restored) if path == score.RAW else read(path)

    with patch.object(st, "read", load):
        effects.main()


if __name__ == "__main__":
    main()
