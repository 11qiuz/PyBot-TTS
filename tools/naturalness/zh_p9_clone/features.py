"""Observable features for word grouping in Mandarin.

Each candidate boundary gets one of five labels. Dictionary entries are
evidence, never forced cuts. All coefficients come from the frozen TRAIN
annotations. The runtime does not need the original transcripts on disk.
"""

from __future__ import annotations
from functools import lru_cache
from pathlib import Path
import hashlib

LEXICON = (
    Path(__file__).resolve().parents[3]
    / "legacy"
    / "exp_v10_g2p_and_align"
    / "lexicons"
    / "large_pinyin.txt"
)


def kind(onset):
    """Sonorant/empty, stop, or fricative/affricate onset."""
    if onset in ("", "l", "m", "n", "r"):
        return 1
    return 2 if onset in ("b", "d", "g", "p", "t", "k") else 3


def clauses(words):
    left = 0
    for i, w in enumerate(words):
        if w["punct_after"] or i + 1 == len(words):
            yield words[left : i + 1]
            left = i + 1


def groups(words):
    left = 0
    for i, w in enumerate(words):
        if w["pause_after_ms"] >= 35 or i + 1 == len(words):
            yield words[left : i + 1]
            left = i + 1


def lexicon_hash():
    return hashlib.sha256(LEXICON.read_bytes()).hexdigest()


CLASSES = [
    "的得地",
    "是有在",
    "也就都才很更比最还又再却只常正已经刚总真先曾要想需应该能会可愿",
    "这那每其什哪怎谁多几某各另",
    "了着过",
    "不没别无未非",
    "把给被使让将同对向以到按从与于如为在和但而跟或并及且因所以",
    "啊吧呀呢吗喔哦哇啦嗯嘛耶哈呵哎呗",
    "们他她它我你您咱俺大家自",
    "千万百亿零一二三四五六七八九十两半几〇",
    "个件层位家台只名岁号届种秒年天万人次张点日月时元块米匹辆本条分钟",
    "上下来去里外边后前中旁左右东西南北到出进开内",
    "第老小大较",
    "说看听见问去要爱让做走叫想该会能告诉笑买",
]
CLASS = {ch: str(i) for i, c in reversed(list(enumerate(CLASSES))) for ch in c}


def family(ch):
    return CLASS.get(ch, ch if ch in "^$" else "N")


def history(w, g, b, prev):
    return (
        ("l", min(w, 6), 1.3),
        ("g", min(g, 14), 1.2),
        ("b", min(b, 16), 1.15),
        ("lw", min(w, 5) * 20 + min(g, 10), 0.65),
        ("lg", min(g, 10) * 20 + min(b, 14), 0.58),
        ("p", prev, 0.75),
    )


def next_state(state, y):
    w, g, b, _ = state
    return (
        min(7, w + 1) if y == 0 else 1,
        min(15, g + 1) if y <= 1 else 1,
        min(17, b + 1) if y <= 2 else 1,
        y,
    )


START = (1, 1, 1, 4)


def observations(ch, o, tone):
    n = len(ch)
    s = "^^^" + ch + "$$$"
    q = ["^"] * 3 + list(map(family, ch)) + ["$"] * 3
    for k in range(n - 1):
        i = k + 3
        a, b, c, d, e, f = s[i - 2 : i + 4]
        A, B, C, D, E, F = q[i - 2 : i + 4]
        L = min(k, 11)
        R = min(n - 2 - k, 11)
        group = kind(o[k + 1])
        x = [
            ("always", "", 1.7),
            ("position", min(14, n), 0.7),
            ("zone", int((k + 1.0) * 7 / n), 0.91),
            ("edge", str(min(L, 6)) + "-" + str(min(R, 6)), 1.0),
            ("lpos", L, 1.0),
            ("rpos", R, 1.0),
            ("pron", str(tone[k]) + str(tone[k + 1]), 0.56),
            ("head", o[k + 1], 0.55),
            ("group", group, 0.65),
            ("c", c, 1.78),
            ("d", d, 1.78),
            ("b", b, 0.57),
            ("e", e, 0.57),
            ("a", a, 0.24),
            ("f", f, 0.24),
            ("cd", c + d, 1.5),
            ("bc", b + c, 0.96),
            ("de", d + e, 0.96),
            ("cx", c + "_" + D, 0.73),
            ("xd", C + "_" + d, 0.73),
            ("ce", c + e, 0.52),
            ("bd", b + d, 0.52),
            ("bcd", b + c + d, 0.83),
            ("cde", c + d + e, 0.83),
            ("cd2", a + b + c, 0.67),
            ("de2", d + e + f, 0.67),
            ("C", C, 1.0),
            ("D", D, 1.0),
            ("B", B, 0.76),
            ("E", E, 0.76),
            ("CD", C + "-" + D, 1.2),
            ("BC", B + "-" + C, 0.91),
            ("DE", D + "-" + E, 0.91),
            ("BCD", B + "-" + C + "-" + D, 0.72),
            ("CDE", C + "-" + D + "-" + E, 0.72),
            ("same", int(c == d) + 2 * (b == c) + 4 * (d == e), 1.3),
            ("positionC", C + "-" + str(min(R, 4)), 0.72),
            ("positionD", D + "-" + str(min(L, 4)), 0.77),
        ]
        yield x


@lru_cache(maxsize=1)
def dictionary():
    path = LEXICON
    with path.open("r", encoding="utf-8") as f:
        return {w for row in f if not row.startswith("#") and 1 < len(w := row.split(":", 1)[0]) < 7}


def lexical_cues(text):
    store = dictionary()
    n = len(text)
    st = [0] * n
    en = [0] * n
    cross = [0] * n
    count = [0] * n
    pos = [0] * n
    for i in range(n):
        for j in range(i + 2, min(n + 1, i + 7)):
            if text[i:j] not in store:
                continue
            length = j - i
            st[i] = max(st[i], length)
            en[j - 1] = max(en[j - 1], length)
            for k in range(i, j - 1):
                count[k] += 1
                if length > cross[k]:
                    cross[k] = length
                    pos[k] = k - i + 1

    def cap(x):
        return min(4, x)

    for i in range(n - 1):
        x = cap(cross[i])
        u = cap(st[i])
        v = cap(en[i + 1])
        a = cap(en[i])
        b = cap(st[i + 1])
        r = min(3, count[i])
        prev = cap(cross[i - 1]) if i else -1
        nxt = cap(cross[i + 1])
        L = family(text[i])
        R = family(text[i + 1])
        bracket = max(a, b)
        well = min(a, b)
        yield [
            ("span", x, 2.0),
            ("begin", u, 1.13),
            ("finish", v, 1.13),
            ("stop", a, 1.6),
            ("next_start", b, 1.6),
            ("together", r, 1.0),
            ("distance", 10 * x + min(4, pos[i]), 1.21),
            ("both", 100 * a + 10 * x + b, 1.18),
            ("big", 10 * bracket + x, 1.27),
            ("adj", 10 * well + x, 0.87),
            ("links", 10 * prev + x, 1.0),
            ("back", 10 * nxt + x, 1.0),
            ("inside", 100 * u + 10 * x + v, 0.91),
            ("part", 100 * prev + 10 * x + nxt, 0.75),
            ("type_l", str(x) + "_" + L, 0.84),
            ("type_r", str(x) + "_" + R, 0.84),
            ("start_l", str(b) + "_" + L, 0.84),
            ("end_r", str(a) + "_" + R, 0.84),
            ("inside_l", str(x) + "_" + text[i], 0.64),
            ("inside_r", str(x) + "_" + text[i + 1], 0.64),
            ("after_l", str(b) + "_" + text[i], 0.59),
            ("before_r", str(a) + "_" + text[i + 1], 0.59),
        ]


def dictionary_observations(ch, o, tone):
    for a, b in zip(observations(ch, o, tone), lexical_cues(ch), strict=True):
        yield a + b
