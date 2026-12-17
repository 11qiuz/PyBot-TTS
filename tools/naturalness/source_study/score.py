"""Use the E25 direction language and symbolic score on the existing male voice.

There is no E25 acoustic synthesis and no conversion from a second speaker.
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from exp_20_pybot_larynx.arbiter import SyllableSpan
from exp_20_pybot_larynx.expressive.acting import intent, motion, script
from exp_20_pybot_larynx.expressive.acting.base import NeutralLine
from ..c0_dynamics.control import clean
from ..c0_dynamics.corpus import REPO


def inputs():
    root = REPO / "exp_20_pybot_larynx"
    return (root / "arbiter.py", *sorted((root / "expressive").rglob("*.py")))


def parse(text, mode="auto"):
    parts = script.parse_script(text, mode=mode)
    if not parts or any(not isinstance(s, script.Line) for s in parts):
        raise ValueError("请使用普通话台词和语气标签，独立的非言语音效需另行处理。")
    if any(
        m.direction.styles and set(m.direction.styles) & {"whisper", "stutter"}
        for line in parts
        for m in line.marks
    ):
        raise ValueError("这里保留原有声带开关，暂不支持真耳语和口吃。")
    return parts


def plain(parts):
    return "".join(line.text for line in parts)


def annotated(words):
    return "".join(q["hanzi"] + q["punctuation"] for q in words)


@dataclass(frozen=True)
class Notes:
    beats: list
    spans: list
    state: object
    register: np.ndarray
    stretch: np.ndarray


def plan(a, parts, state=None, *, stable=0.86, reply=None):
    if not 0 <= stable <= 1:
        raise ValueError("Invalid stability")
    c = a.plan.control
    hz = float(np.median(c.f0_hz[c.voiced]))
    marks = [m for p in parts for m in p.marks]
    if [m.char for m in marks] != [q["hanzi"] for q in a.words]:
        raise ValueError("语气标注与发音字数或次序不一致")
    spans = []
    units = []
    for i, (q, t) in enumerate(zip(a.words, a.stage.t, strict=True)):
        lo, mid, end = map(int, t)
        gap = (a.stage.t[i + 1, 0] - end) * 5 if i + 1 < len(a.words) else 0.0
        spans.append(
            SyllableSpan(
                i,
                q["hanzi"],
                q["onset"],
                q["rime"],
                q["tone"],
                lo,
                mid,
                end,
                float(gap),
                int(q["boundary"]),
            )
        )
        units.append(
            dict(
                **q,
                final=q["rime"],
                is_func_word=q["light"],
                is_word_final=q["word_end"],
                pause_after_ms=float(gap),
                prosodic_break=q["boundary"],
                punct_after=q["punctuation"],
            )
        )
    beats = []
    if state is None:
        state = intent.ActorState()
    for i, line in enumerate(parts):
        start = len(beats)
        sl = slice(start, start + len(line.marks))
        base = NeutralLine(c, spans[sl], units[sl], [], hz)
        group, state = intent.plan_beats(
            line,
            base,
            state,
            intensity=1.0,
            stability=stable,
            seed=int(a.plan.seed) + 9973 * i,
            reply=reply if i == 0 else None,
        )
        beats.extend(group)
    if any(b.target.whisper > 0.01 for b in beats):
        raise ValueError("This renderer preserves voiced speech")
    register, stretch = np.asarray(
        [motion._register(s, b) for s, b in zip(spans, beats, strict=True)]
    ).T
    clean()
    return Notes(beats, spans, state, register, stretch)
