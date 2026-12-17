"""Separate event times, pause samples, tone choices and Mandarin directions."""

from __future__ import annotations
from dataclasses import dataclass, replace
from decimal import Decimal
import re
from ..source_study import pause_plan as pp, score, timed
from . import breath, lexical

ALIASES = {
    "吸气": "breath",
    "呼吸": "breath",
    "换气": "refill",
    "倒吸气": "gasp",
    "倒吸一口气": "gasp",
    "抽气": "catch",
    "抽泣": "sob",
    "啜泣": "sob",
    "呜咽": "whimper",
    "叹气": "sigh",
    "呼气": "exhale",
    "吐气": "exhale",
    "喘气": "pant",
    "大笑": "laugh",
    "轻笑": "chuckle",
    **{k: k for k in breath.SPEC},
}
DURATION = re.compile(r"^(\d+(?:\.\d+)?|\.\d+)(ms|s|毫秒|秒)$")
TONE = re.compile(r"^(?:字调|声调|tone)\s*(?:[=：:]\s*)?([1-4])$")


@dataclass(frozen=True)
class Insertion:
    after: int
    events: tuple
    # Cumulative quiet samples preceding each event. Empty means let the
    # program choose a position in the supplied or punctuation rest.
    at: tuple
    manual: bool


@dataclass(frozen=True)
class Plan:
    speech: object
    lengths: tuple
    tones: tuple
    cues: tuple
    automatic: tuple
    original: str
    mode: str
    timing: str


def cue(token):
    args = re.split(r"[\s,，=：:]+", token.strip().lower())
    if args[0] not in ALIASES:
        return None
    kind = ALIASES[args[0]]
    length = breath.SPEC[kind][0]
    intensity = 1.0
    if len(args) > 1:
        t = DURATION.fullmatch(args[1])
        if not t:
            raise ValueError("请给发声事件加上时间单位，例如 [抽气 235ms]")
        ms = Decimal(t[1]) * (1 if t[2] in ("ms", "毫秒") else 1000)
        if ms != int(ms):
            raise ValueError("发声时长请用整数毫秒")
        length = int(ms)
    if len(args) > 2:
        intensity = float(args[2])
    if len(args) > 3:
        raise ValueError("指令示例为 [抽气 235ms 0.8]")
    return breath.Cue(kind, length, intensity)


def compile_line(text, mode="auto", timing="shared"):
    if not isinstance(text, str):
        raise ValueError("需要台词")
    seq = []
    table = {}
    tones = []
    last = pos = 0

    def size(u):
        return sum(bool(score.script._HAN.fullmatch(c)) or "0" <= c <= "9" for c in u)

    for m in score.script._TOKEN.finditer(text):
        u = text[last : m.start()]
        seq.append(u)
        pos += size(u)
        last = m.end()
        key = (m[1] or m[2] or "").strip().lower()
        tone = TONE.fullmatch(key)
        rest = pp.DIRECTIVE.fullmatch(key)
        sound = cue(key)
        if tone:
            tones.append(lexical.Mark(pos + 1, int(tone[1])))
        elif rest or sound:
            if rest:
                length = Decimal(rest[1] or ".42") * (
                    1 if (rest[2] or "s") in ("ms", "毫秒") else 1000
                )
                event = pp.Rest.ms(pos, length)
            else:
                event = sound
            table.setdefault(pos, []).append((len(seq), event))
            seq.append("")
        else:
            seq.append(m[0])
    seq.append(text[last:])
    n = pos + size(seq[-1])
    if len(set(q.unit for q in tones)) != len(tones) or any(q.unit > n for q in tones):
        raise ValueError("字调指令重复或后面没有字")
    if not any(isinstance(v, breath.Cue) for row in table.values() for _, v in row):
        speech, req = timed.parse("".join(seq) if not table else strip_tones(text), mode, timing)
        return Plan(speech, req, tuple(tones), (), (), text, mode, timing)
    inserts = []
    assigned = {}
    implicit = []
    for i, row in table.items():
        events = []
        offsets = []
        quiet = 0
        pauses = 0
        previous = False
        for _, v in row:
            if isinstance(v, pp.Rest):
                if previous:
                    raise ValueError("同一处有相邻的重复停顿")
                previous = True
                quiet += v.samples
                pauses += 1
            else:
                events.append(v)
                offsets.append(quiet)
                previous = False
        idx = row[0][0]
        if pauses:
            assigned[i] = pp.Rest(i, quiet)
            # Substitute the exact sum after parsing, including a zero-time
            # boundary that requires a punctuation slot for an event.
            seq[idx] = "[停顿 265ms]" if quiet or events else "[停顿 0ms]"
        if not events:
            continue
        if not pauses and 0 < i < n:
            implicit.append(i)
        inserts.append(Insertion(i, tuple(events), tuple(offsets) if pauses else (), pauses > 0))
    # Resolve existing punctuation first. Supply an editable gap only
    # where the caller placed an event inside an unbroken run.
    speech, req = timed.parse("".join(seq), mode, timing)
    punct = [k for part in speech.parts for k in part.breaks]
    promoted = []
    for i in implicit:
        if not punct[i - 1] or timing == "native":
            ms = max((pp.PUNCT.get(c, 265) for c in punct[i - 1]), default=265)
            seq[table[i][0][0]] = f"[停顿 {ms}ms]"
            promoted.append(i)
    if promoted:
        speech, req = timed.parse("".join(seq), mode, timing)
    if len(speech.marks) != n:
        raise ValueError("事件位置与台词不匹配")
    rests = tuple(assigned.get(r.after, r) for r in speech.rests)
    speech = replace(
        speech, rests=rests, explicit=tuple(k for k in speech.explicit if k not in promoted)
    )
    return Plan(speech, req, tuple(tones), tuple(inserts), tuple(promoted), text, mode, timing)


def strip_tones(text):
    def keep(m):
        k = (m[1] or m[2] or "").strip().lower()
        return "" if TONE.fullmatch(k) else m[0]

    return score.script._TOKEN.sub(keep, text)
