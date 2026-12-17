"""Name the SV5 manifest for the SV4 exporter. Reuse its unmodified hash checks."""

from __future__ import annotations
from unittest.mock import patch
from . import crosscheck as ck, registry as reg, study as st


def main():
    version = ck.tag()
    ck.rows()
    expected = st.read(ck.ACOUSTIC)["source"]
    if st.sha(ck.FILE) != expected:
        raise ValueError("Unexpected manifest")
    existing = reg.path

    def resolve_panel(panel):
        if panel == ck.STUDY:
            return ck.FILE
        return existing(panel)

    with patch.object(reg, "path", resolve_panel):
        ck.write()
    st.save(
        st.DOCS / "cross-export.json",
        dict(
            lock=version,
            adapter=st.sha(st.HERE / "cross_export.py"),
            source=expected,
            output=st.sha(st.CACHE / "measures/crossing.json"),
        ),
    )


if __name__ == "__main__":
    main()
