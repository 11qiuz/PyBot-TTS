"""Per-reading lexical instructions before Mandarin unit selection."""

from __future__ import annotations
from contextlib import contextmanager
from dataclasses import dataclass
import re
from ..source_study import score

READING = re.compile(r"(?:读音|拼音|pinyin)\s*(?:=\s*)?([a-zü]+[1-5])", re.I)


@dataclass(frozen=True)
class Override:
    unit: int
    char: str
    pinyin: str


def extract(text):
    """Count spoken units after removing bracketed instructions and focus marks."""
    if not isinstance(text, str):
        raise ValueError("需要台词")
    chunks = []
    chars = []
    marks = {}
    last = 0

    def take(s):
        chars.extend(c for c in s if score.script._HAN.fullmatch(c) or "0" <= c <= "9")
        chunks.append(s)

    for token in score.script._TOKEN.finditer(text):
        take(text[last : token.start()])
        last = token.end()
        part = (token[1] or token[2] or "").strip()
        matched = READING.fullmatch(part)
        if matched:
            if len(chars) in marks:
                raise ValueError("同一字不能重复指定读音")
            marks[len(chars)] = matched[1].lower().replace("ü", "v")
        else:
            chunks.append(token[0])
    take(text[last:])
    if any(k >= len(chars) or not score.script._HAN.fullmatch(chars[k]) for k in marks):
        raise ValueError("请把读音放在要指定的汉字前面")
    return "".join(chunks), tuple(Override(k + 1, chars[k], v) for k, v in marks.items())


class Pinned:
    def __init__(self, planner, marks):
        self.source = planner
        self.marks = marks
        self.changes = []

    def plan(self, text, rate=1.0):
        from pybot_cyber_larynx import _reading as rd

        events = self.source.events
        words = rd.spoken_words(events.p.phrasing.plan(text))
        changes = []
        for mark in self.marks:
            if not 1 <= mark.unit <= len(words) or words[mark.unit - 1]["hanzi"] != mark.char:
                raise ValueError("读音位置与文字规划不一致")
            w = words[mark.unit - 1]
            prev = w["pinyin"]
            rd._pronounce(w, mark.pinyin)
            changes.append(dict(**vars(mark), before=prev))
        rd.flow.plan(events, text, rd._CONFIG, words=words)
        for mark in self.marks:
            if words[mark.unit - 1]["pinyin"] != mark.pinyin:
                raise ValueError("固定轻声或读音规则与所选拼音冲突")
        rd._time_syllables(words)
        u = rd.flow.articulate(self.source.path, words, rate * 0.93, p=rd._SELECTION)
        rd.flow.transfer(events, u, rd._CONFIG)
        self.changes = changes
        return u


@contextmanager
def override(actor, marks):
    if not marks:
        yield None
        return
    cl = actor.cloner
    if cl is None:
        from ..cyber_r52.render import MandarinCloner

        engines = actor.reader.engines
        if MandarinCloner not in engines:
            engines[MandarinCloner] = MandarinCloner()
        cl = engines[MandarinCloner]
    with cl._lock:
        old = cl._planner
        cl._planner = Pinned(old, marks)
        try:
            yield cl._planner
        finally:
            cl._planner = old
