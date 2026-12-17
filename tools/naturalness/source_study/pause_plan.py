"""Mandarin front-end for an event-indexed, sample-count pause schedule."""

from __future__ import annotations
from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_UP
import re
from ..c0_dynamics.control import SR
from . import score

PUNCT = {
    "，": 265,
    "、": 145,
    "。": 460,
    "！": 330,
    "？": 465,
    "；": 365,
    "：": 340,
    "…": 650,
    "—": 215,
    "～": 250,
}
DIRECTIVE = re.compile(
    r"^(?:pause|停顿)\s*(?:[=：:]\s*)?(?:(\d+(?:\.\d+)?|\.\d+)\s*(ms|s|秒|毫秒)?)?$", re.I
)


@dataclass(frozen=True, order=True)
class Rest:
    after: int
    samples: int

    def __post_init__(self):
        if (
            type(self.after) is not int
            or self.after < 0
            or type(self.samples) is not int
            or not 0 <= self.samples <= 8 * SR
        ):
            raise ValueError("停顿需要合法的位置和 0 至 8 秒的时长")

    @classmethod
    def ms(cls, i, value):
        length = Decimal(str(value))
        if not length.is_finite() or not 0 <= length <= 8000:
            raise ValueError("停顿应在 0 至 8000 毫秒之间")
        return cls(i, int((length * SR / 1000).to_integral_value(rounding=ROUND_HALF_UP)))

    @property
    def milliseconds(self):
        return self.samples * 1000.0 / SR


@dataclass(frozen=True)
class Script:
    annotated: str
    text: str
    marks: tuple
    parts: tuple
    rests: tuple
    inserted: tuple
    explicit: tuple


def compile_script(text, mode="auto", timing="shared"):
    if not isinstance(text, str) or not text.strip() or timing not in ("shared", "native"):
        raise ValueError("需要非空台词，时间模式可选 shared 或 native")
    stripped = []
    requests = {}
    pos = count = 0
    for m in score.script._TOKEN.finditer(text):
        literal = text[pos : m.start()]
        stripped.append(literal)
        count += sum(bool(score.script._HAN.fullmatch(ch)) or "0" <= ch <= "9" for ch in literal)
        pos = m.end()
        k = (m[1] or m[2] or "").strip()
        spec = DIRECTIVE.fullmatch(k)
        if spec is None:
            stripped.append(m[0])
            continue
        if count in requests:
            raise ValueError("同一处只能有一条停顿指令")
        unit = (spec[2] or "s").lower()
        duration = Decimal(spec[1] or ".42") * (1 if unit in ("ms", "毫秒") else 1000)
        requests[count] = (Rest.ms(count, duration), len(stripped))
        stripped.append("")
    stripped.append(text[pos:])
    raw = "".join(stripped)
    initial = score.parse(raw, mode)
    breaks = [k for p in initial for k in p.breaks]
    n = len(breaks)
    explicit = {}
    insert = []
    for i, (r, j) in requests.items():
        if i > n:
            raise ValueError("停顿坐标与正文不一致")
        if 0 < i < n and not breaks[i - 1]:
            if not r.samples:
                continue
            stripped[j] = "，"
            insert.append(i)
        explicit[i] = r
    annotated = "".join(stripped)
    parts = tuple(score.parse(annotated, mode)) if insert else tuple(initial)
    marks = tuple(q for p in parts for q in p.marks)
    if n != len(marks) or [m.char for m in marks] != [m.char for p in initial for m in p.marks]:
        raise ValueError("停顿改变了正文")
    events = {}
    if timing == "shared":
        punctuation = [k for part in parts for k in part.breaks]
        for i, k in enumerate(punctuation[:-1], start=1):
            if k:
                events[i] = Rest.ms(i, max(PUNCT.get(q, 265) for q in k))
    events.update(explicit)
    return Script(
        annotated,
        score.plain(parts),
        marks,
        parts,
        tuple(sorted(events.values())),
        tuple(insert),
        tuple(sorted(explicit)),
    )
