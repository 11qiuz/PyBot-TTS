"""Per-occurrence Mandarin readings for the optional native audition tools.

The benchmark reader always consumes unannotated text. A marked reading
applies to one fresh plan and never mutates the caller's voice or lexicon.
"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
import re

from pybot_cyber_larynx import _dialogue_plan as flow
from pybot_cyber_larynx._reading import (
    _CONFIG,
    _SELECTION,
    _pronounce,
    _time_syllables,
    spoken_words,
)
from tools.naturalness.zh_p9_clone.features import clauses
from tools.naturalness.zh_p9_clone.phrasing import repair_sandhi


_MARK = re.compile(r"(?P<letter>[一-鿿])\[(?P<py>[a-zA-ZüÜ]{1,7}[1-5])\]")


@dataclass(frozen=True)
class Mark:
    character: str
    occurrence: int
    pinyin: str


def parse(script: str):
    """Strip marks, counting occurrences of each marked character before normalization."""
    chunks = []
    marks = []
    counts = {}
    start = 0
    for match in _MARK.finditer(script):
        chunk = script[start : match.start() + 1]
        chunks.append(chunk)
        for ch in chunk:
            counts[ch] = counts.get(ch, 0) + 1
        ch = match["letter"]
        marks.append(Mark(ch, counts[ch], match["py"].lower().replace("ü", "v")))
        start = match.end()
    chunks.append(script[start:])
    text = "".join(chunks)
    if "[" in text or "]" in text:
        raise ValueError("请在汉字后标注一个带声调数字的拼音，例如 落[la4]。轻声用 5。")
    return text, marks


def apply_marks(text, words, marks):
    """Identify a glyph by its occurrence, since normalizing numbers shifts text offsets."""
    targets = []
    for mark in marks:
        choices = [w for w in words if w["hanzi"] == mark.character]
        if len(choices) != text.count(mark.character) or not 1 <= mark.occurrence <= len(choices):
            raise ValueError(f"无法定位标音的“{mark.character}”，请把数字或缩写写成汉字。")
        word = choices[mark.occurrence - 1]
        try:
            _pronounce(word, mark.pinyin)
        except (KeyError, ValueError) as exc:
            raise ValueError(f"无法识别拼音 {mark.pinyin}") from exc
        targets.append((word, mark))
    for group in clauses(words):
        repair_sandhi(group)
    return targets


class _MarkedPlan:
    def __init__(self, planner, marks):
        self.events = planner.events
        self.path = planner.path
        self.marks = marks

    def plan(self, text, rate):
        words = spoken_words(self.events.p.phrasing.plan(text))
        targets = apply_marks(text, words, self.marks)
        flow.plan(self.events, text, _CONFIG, words=words)
        for word, mark in targets:
            if word["pinyin"][:-1] != mark.pinyin[:-1] or word["lexical_tone"] != int(mark.pinyin[-1]):
                raise ValueError(f"读音冲突，请检查 {mark.character}[{mark.pinyin}]。")
        _time_syllables(words)
        u = flow.articulate(self.path, words, rate * 0.93, p=_SELECTION)
        flow.transfer(self.events, u, _CONFIG)
        return u


def read(voice, script, *, style="casual", rate=1.0, seed=2026):
    text, marks = parse(script)
    if not marks:
        return voice.speak(text, style=style, rate=rate, seed=seed)
    performer = copy(voice)
    performer.planner = _MarkedPlan(voice.planner, marks)
    result = performer.speak(text, style=style, rate=rate, seed=seed)
    result.meta["readings"] = [vars(mark) for mark in marks]
    return result
