"""Find a complete, compatible rhythm in the TRAIN prosody table.

The query contributes the reading of every word. Only the deviation from a
training phrase's own expected tones, pressure and durations is transferred.
No reference recording or spectral frames enter this search.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d as smooth
from scipy.special import softmax

from tools.naturalness.zh_p9_clone.features import kind
from tools.naturalness.zh_p9_clone.predictors import PITCH, LEVEL, RIME, ONSET
from .._contour import limit

_QUESTION_WORDS = (
    "什么",
    "怎么",
    "哪里",
    "哪儿",
    "谁",
    "多少",
    "为什么",
    "是不是",
    "对不对",
    "有没有",
    "好不好",
    "行不行",
    "能不能",
    "可不可以",
    "几",
)


@dataclass(frozen=True)
class Phrase:
    focus: np.ndarray
    reduction: np.ndarray
    question: bool
    interrogative: bool
    pitch: np.ndarray
    level: np.ndarray
    onset: np.ndarray
    rime: np.ndarray


def sections(words, spans):
    """Use planned pauses. Bound work on unpunctuated paragraphs."""
    begin = 0
    for i, (_, _, stop) in enumerate(spans):
        count = i + 1 - begin
        if (
            i + 1 == len(spans)
            or spans[i + 1][0] - stop >= 6
            or (count >= 20 and words[i]["is_word_final"])
            or count >= 24
        ):
            yield begin, i + 1
            begin = i + 1


def _accent(word, repeated, interrogative):
    ch, tone = word["hanzi"], word["tone"]
    light = 0.0
    if tone == 5 or ch in "的地得们了着过呀吗呢啦吧哇么":
        light = 0.86
    elif word["is_func_word"]:
        light = 0.46
    elif ch in "我你他她这那是有把在都就和于也":
        light = 0.21
    if ch in "不没别又先才想听看等很太刚正得还怎什每最谁更再":
        light *= 0.44
    if repeated:
        light = max(light, 0.71)
    emphasis = 0.17 * (tone == 4)
    if ch in "怎什哪谁几" and interrogative:
        emphasis = 0.76
    elif ch in "真再想没仅先都好别快慢听看等每更":
        emphasis = 0.35
    return emphasis, light


def _center(x):
    return np.clip(x - np.mean(x), -1.6, 1.6)


def _focus(words, interrogative):
    n = len(words)
    prominence, light = np.zeros((2, n))
    for i, word in enumerate(words):
        repeated = bool(i and words[i - 1]["hanzi"] == word["hanzi"])
        accent, light[i] = _accent(word, repeated, interrogative)
        prominence[i] = (
            0.93 * word["prominence"][0]
            + 0.38 * word["is_word_final"]
            + 0.72 * accent
            - 0.87 * light[i]
            - 0.31 * (i + 1 == n)
            + 0.14 * np.sin(np.pi * ((i + 0.5) / n))
        )
    if n > 2:
        prominence -= prominence.mean()
        peak = int(prominence.argmax())
        prominence[peak] = min(1.35, prominence[peak] + 0.36)
        prominence[abs(np.arange(n) - peak) == 1] -= 0.16
    word_final = np.asarray([w["is_word_final"] for w in words])
    breaks = np.asarray([w["prosodic_break"] for w in words])
    focus = (
        0.82 * _center(prominence.clip(-1.08, 1.52))
        + 0.38 * (breaks >= 2)
        - 0.61 * light
        + 0.25 * word_final
        - 0.13 * np.arange(n) / n
    )
    return _center(focus), light


def _candidates(bank, n):
    """Match syllable counts first. Sparse lengths share nearby contours."""
    starts = np.flatnonzero(bank.start)
    candidates = starts[bank.num[starts] == n]
    if len(candidates) < 115:
        radius = max(2, round(n * 0.16))
        candidates = starts[abs(bank.num[starts] - min(15, n)) <= radius]
    if not len(candidates):
        raise ValueError("Missing TRAIN phrase templates")
    lengths = bank.num[candidates]
    phase = np.arange(n) / max(n - 1, 1)
    steps = np.rint(phase[None, :] * (lengths[:, None] - 1)).astype(int)
    return candidates, lengths, candidates[:, None] + steps


def _linguistic_cost(events, words, ids):
    bank = events.x

    def values(key):
        return np.asarray([word[key] for word in words])

    tone = values("tone")
    onset = values("onset")
    weak = (tone == 5) | values("is_func_word").astype(bool)
    breaks = values("prosodic_break").clip(0, 3)
    penalty = 1.32 * (bank.tone[ids] != tone) + 0.47 * ((bank.tone[ids] == 5) != (tone == 5))
    penalty += 0.52 * (bank.weak[ids] != weak) + 0.62 * abs(bank.bg[ids].clip(0, 3) - breaks)
    penalty += 0.32 * (bank.kind[ids] != [kind(o) for o in onset]) + 0.23 * (
        bank.onset[ids] != onset
    )
    penalty += 0.11 * (bank.final[ids] != values("final")) - 0.82 * (
        bank.hanzi[ids] == values("hanzi")
    )
    penalty += 0.43 * np.minimum(4.0, events.bad[ids] + 0.28 * events.a.bad[ids])
    weight = np.ones(len(words))
    weight[-1] = 1.64
    weight[0] = 1.31
    return (penalty * (weight / weight.mean())).mean(1)


def select(events, words, *, alternate=0):
    """Blend a lead phrase with eight neighbors after removing lexical effects."""
    n = len(words)
    if not 1 <= n <= 24:
        raise ValueError("Pass a single phrase of 1 to 24 syllables")
    text = "".join(w["hanzi"] for w in words)
    mark = words[-1]["punct_after"]
    question = mark in ("?", "？") or text.endswith(("吗", "么", "嘛"))
    interrogative = any(term in text for term in _QUESTION_WORDS)
    clause = 1 if question else 2 if mark in ("!", "！") else 3 if mark in ("。", ".") else 0
    focus, reduction = _focus(words, interrogative)
    starts, lengths, ids = _candidates(events.x, n)
    cost = _linguistic_cost(events, words, ids)
    residual = events.a.r[ids, : ONSET + 1]
    pitch = residual[:, :, PITCH]
    register = pitch.mean(2)
    level, duration = residual[:, :, LEVEL], residual[:, :, RIME]
    effort = 0.43 * level / 2.18 + 0.25 * register / 2.31 + 0.51 * duration / 0.157
    effort = effort - effort.mean(1, keepdims=True)

    cost += (0.83 if clause in (1, 2) else 0.51) * (events.x.clause[starts] != clause)
    cost += 0.7 * abs(np.log(n / lengths))
    cost += 0.22 * abs(effort - focus * 1.21).mean(1)
    cost -= 0.45 * (np.clip(effort, -1.63, 1.63) * focus).mean(1)
    cost += 0.21 * np.mean(np.maximum(0, pitch.std(2) - 1.71), axis=1)
    cost += 0.13 * np.mean(np.maximum(0, abs(register) - 4.0), axis=1)
    cost += 0.07 * abs(register.mean(1) - 0.44 * question)
    cost += 0.15 * abs(register.std(1) - min(1.88, n * 0.54))
    cost += 0.49 * abs(duration.mean(1) + 0.041)

    order = np.argsort(cost, kind="stable")[:9]
    other = min(alternate, len(order) - 1)
    order[0], order[other] = order[other], order[0]
    weights = 0.58 * softmax(-3.12 * cost[order])
    weights[0] += 0.42

    def blend(array):
        return np.tensordot(weights, array[order], axes=(0, 0))

    center = blend(register)
    bend = blend(pitch) - center[:, None]
    center = limit(center - 0.37 * center.mean(), 3.64)
    if n > 2:
        center += 0.2 * (center - smooth(center, 0.69, mode="nearest"))
        if question:
            center[-1] += 0.53 if interrogative else 1.17
            center[-2] += 0.46
    return Phrase(
        focus=focus,
        reduction=reduction,
        question=question,
        interrogative=interrogative,
        pitch=center[:, None] + limit(bend, 1.17),
        level=limit(blend(level), 4.4),
        onset=limit(blend(residual[:, :, ONSET]), 0.24),
        rime=limit(blend(duration), 0.29),
    )
