"""Make transcript differences audible with paired links to the original render bytes."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from tools.naturalness.cyber_r3.common import SPEAKERS, read, sha
from tools.naturalness.cyber_r5.listening import take
from .corpus import ARMS, NEURAL, NATIVE, OUT, FRESH
from .diagnostics import diagnose
from .freeze import FOLDER, verify
from .listening import ASSETS, FULL, TITLES, publish
from .reels import NAMES
from .report import audit_edits, load_grid, measure
from .stories import DELIVERY

PAIRINGS = (
    ("Narration", "Casual"),
    ("Calibrated", "Connected"),
    ("Calibrated", NEURAL),
    ("Converse", "Casual"),
    ("Expressive", "Converse"),
    ("Hushed", "Converse"),
    ("QuietClone", "Calibrated"),
)


def compact(row, text, asr, edits):
    return dict(
        file=f"takes/{row['sha256'][:24]}.wav",
        sha256=row["sha256"],
        prediction=row["prediction"],
        normalized=asr,
        edits=row["edits"],
        target=text,
        n=row["n"],
        changes=[(e["target_index"], e["recognized_index"], e["kind"]) for e in edits],
    )


def prepare(dest=DELIVERY, out=OUT, *, native=False, check=False):
    version = verify()
    if not check:
        (dest / "takes").mkdir(parents=True, exist_ok=True)
    rows = []
    for name in [FRESH, *(n for n in FULL if n != FRESH)]:
        arms = NATIVE if native else (*ARMS, NEURAL) if name == "dev10" else ARMS
        for arm in arms:
            root, group, files = load_grid(out, name, arm, version)
            for item in files:
                rel = dest / "takes" / (item["sha256"][:24] + ".wav")
                if not rel.is_file() or sha(rel) != item["sha256"]:
                    take(dest, root / item["wav"], item, check=check)
            rows.extend(measure(root, group, files, arm, name, False))
    normalized = audit_edits(rows)
    audit, entries = diagnose(rows, normalized)
    if not native:
        published = read(FOLDER / "metrics.json")
        if (
            not published["complete"]
            or published["version"] != version
            or published["files"] != len(rows)
            or published["edit_analysis"] != audit
        ):
            raise ValueError("Listening notes and published evidence disagree")

    def key(row):
        return row["corpus"], row["uid"], row["sp"]

    changes = defaultdict(list)
    for e in entries:
        changes[(*key(e), e["variant"])].append(e)
    cases = {}
    for row, (x, y) in zip(rows, normalized, strict=True):
        label = row["variant"]
        case = cases.setdefault(
            key(row),
            dict(
                text=row["text"],
                uid=row["uid"],
                speaker=row["sp"],
                corpus=row["corpus"],
                samples={},
            ),
        )
        if row["text"] != case["text"] or label in case["samples"]:
            raise ValueError("Non-unique recording or unmatched prompt")
        case["samples"][label] = compact(row, x, y, changes[(*key(row), label)])
    return dict(
        version=version,
        titles=TITLES,
        labels=NAMES,
        pairs=[pair for pair in PAIRINGS if not native or pair[0] in NATIVE],
        speakers=["studio"] if native else ["studio", *SPEAKERS],
        cases=list(cases.values()),
    )


def build(dest=DELIVERY, out=OUT, *, native=False, check=False):
    data = prepare(dest, out, native=native, check=check)
    template = (ASSETS / "review.html").read_text(encoding="utf8")
    source = (ASSETS / "review.js").read_text(encoding="utf8")
    encoded = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    encoded = encoded.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e")
    if template.count("__DATA__") != 1 or template.count("__SOURCE__") != 1:
        raise ValueError("Invalid review template")
    html = template.replace("__SOURCE__", source).replace("__DATA__", encoded)
    path = dest / ("Native.html" if native else "Review.html")
    publish(path, html.encode("utf8"), check)
    print(path, len(data["cases"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest", type=Path, default=DELIVERY)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--native", action="store_true", help="Review the single reader only")
    p.add_argument("--check", action="store_true")
    build(**vars(p.parse_args()))
