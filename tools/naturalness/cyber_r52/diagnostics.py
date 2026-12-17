"""Describe character edits in a transcript. Never change the CER or infer a correct reading."""

from collections import Counter, defaultdict
import csv
from functools import lru_cache
import unicodedata

from tools.naturalness.cyber_r3.common import REPO, sha

LEXICON = REPO / "legacy" / "exp_v10_g2p_and_align" / "lexicons" / "pinyin.txt"
LEXICON_DIGEST = "2342a6f98c85dbc3c8d26aef31744876a36326c6466e51e9a0f16898c36c2011"
COLUMNS = (
    "corpus",
    "variant",
    "sp",
    "uid",
    "sha256",
    "target",
    "recognized",
    "target_index",
    "recognized_index",
    "kind",
    "target_readings",
    "recognized_readings",
    "text",
    "prediction",
)


@lru_cache(maxsize=1)
def lexicon():
    if sha(LEXICON) != LEXICON_DIGEST:
        raise ValueError("The local pinyin lexicon changed")
    mapping = {}
    for line in LEXICON.read_text(encoding="utf8").splitlines():
        if not line.startswith("U+"):
            continue
        code, values = line.partition("#")[0].split(":")
        mapping[chr(int(code[2:], 16))] = tuple(values.strip().split(","))
    return mapping


def base(py):
    """Keep ü distinct from u and remove only the four lexical tone marks."""
    return "".join(
        c for c in unicodedata.normalize("NFD", py) if c not in "\u0304\u0301\u030c\u0300"
    )


def classify(target, recognized):
    if not target:
        return "insertion"
    if not recognized:
        return "deletion"
    a, b = (lexicon().get(c, ()) for c in (target, recognized))
    if not a or not b:
        return "unlisted"
    if len(a) == len(b) == 1 and a == b:
        return "single_same"
    if a[0] == b[0]:
        return "first_same"
    if set(a).intersection(b):
        return "alternative_same"
    if set(map(base, a)).intersection(map(base, b)):
        return "tone_differs"
    return "other_substitution"


def align(x, y):
    """Minimum unit edit distance. Prefer diagonal ties, without consulting pronunciations."""
    dp = [list(range(len(y) + 1))]
    for i, a in enumerate(x, 1):
        row = [i]
        for j, b in enumerate(y, 1):
            row.append(min(dp[-1][j - 1] + (a != b), dp[-1][j] + 1, row[-1] + 1))
        dp.append(row)
    edits = []
    i, j = len(x), len(y)
    while i or j:
        if i and j and dp[i][j] == dp[i - 1][j - 1] + (x[i - 1] != y[j - 1]):
            if x[i - 1] != y[j - 1]:
                edits.append((i, j, x[i - 1], y[j - 1]))
            i, j = i - 1, j - 1
        elif i and dp[i][j] == dp[i - 1][j] + 1:
            edits.append((i, None, x[i - 1], ""))
            i -= 1
        else:
            edits.append((None, j, "", y[j - 1]))
            j -= 1
    return edits[::-1]


def diagnose(rows, normalized):
    totals = defaultdict(Counter)
    details = []
    pronunciations = lexicon()
    for row, (x, y) in zip(rows, normalized, strict=True):
        edits = align(x, y)
        if (len(x), len(edits)) != (row["n"], row["edits"]):
            raise ValueError(f"Mismatch between audit and score at {row['uid']}")
        group = totals[f"{row['corpus']}_{row['variant']}"]
        for i, j, a, b in edits:
            kind = classify(a, b)
            group[kind] += 1
            details.append(
                dict(
                    **{
                        k: row[k]
                        for k in ("corpus", "variant", "sp", "uid", "sha256", "text", "prediction")
                    },
                    target=a,
                    recognized=b,
                    target_index=i,
                    recognized_index=j,
                    kind=kind,
                    target_readings=" ".join(pronunciations.get(a, ())),
                    recognized_readings=" ".join(pronunciations.get(b, ())),
                )
            )
    return dict(lexicon_sha256=LEXICON_DIGEST, groups=dict(totals)), details


def write_details(dest, rows):
    with (dest / "edits.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
