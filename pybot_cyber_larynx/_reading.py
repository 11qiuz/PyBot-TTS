"""Phrase and tone selection for the optional R5 reader.

The text front end still decides word boundaries and lexical pronunciations.
Apply local spoken readings before retrieving tone gestures and articulations
from the TRAIN tables. None of these changes mutate the shared tables.
"""

from __future__ import annotations

import numpy as np

from tools.naturalness.zh_p9_clone.features import clauses
from tools.naturalness.zh_p9_clone.phrasing import _set_tone, repair_sandhi, pinyin_to_ipa, normalize_of
from tools.naturalness.zh_p9_clone.articulation import Selection
from . import _dialogue_plan as flow

_CONFIG = flow.Config(
    reg=0.73,
    penalty=0.28,
    anchor=0.21,
    length=0.50,
    jump=2.25,
    join=1.09,
    emphasis=0.63,
    dynamic=0.74,
    energy=0.34,
)
_SELECTION = Selection(
    beam=50, level=0.40, pitch=0.73, tone=1.23, duration=0.84, blend=0.92, texture=0.18, lanczos=0.72
)
_DOUBLING = frozenset("看听试想说聊走尝摸闻找问翻读猜笑转跑敲瞧拍坐逛歇查比学玩")
_COUNTERS = tuple("一二三四五六七八九十百千几两每")
_DAYS = ("周", "星期", "礼拜")
_YI_FIXED = (
    "万一",
    "唯一",
    "统一",
    "之一",
    "五一",
    "十一",
    "初一",
    "第一",
    "高一",
    "大一",
    "星期一",
    "周一",
    "礼拜一",
)
_ONLY = tuple("是好有能会剩需想顾给要用去可靠得说看爱把怕因为管不差许限做留在愿对让跟带到") + ("知道",)
_MODAL = tuple("先再去想快把找赶看问说等带拿做跟给留走用记请回来换学多早买写试") + (
    "好好",
    "小心",
    "抓紧",
    "注意",
)
_FALL = tuple("飘降掉滑洒坠散着失零回花雨叶雪水泪日心角村院部下滚起遗") + (
    "夕阳",
    "太阳",
    "月亮",
    "灯光",
    "目光",
    "视线",
    "尘埃",
)
_LAND = tuple("地叶花雨雪日脚幕寞泪入成山潮差笔石座款水") + ("在地", "下来", "下去", "了下来", "了一片")


def _reading(ch, left, right, mark):
    # A call stands alone. The transitive verb 喂 retains its lexical tone.
    if ch == "喂" and not left and not right and mark in ("？", "?", ",", "，"):
        return "wei2"
    if ch == "嗯" and not left and not right and mark in ("？", "?"):
        return "en2"
    if (
        ch in ("这", "那")
        and right.startswith("儿")
        and not right.startswith(("儿童", "儿子", "儿科", "儿歌"))
    ):
        return "zhe4" if ch == "这" else "na4"
    if ch == "调" and right.startswith(
        ("小", "大", "高", "低", "亮", "暗", "轻", "慢", "快", "节", "整", "音量", "音色", "温度")
    ):
        if not left.endswith(("空", "强", "语", "曲", "腔", "格", "单", "步", "协调")):
            return "tiao2"
    if ch == "儿" and left.endswith(tuple("这哪那点会玩事边块花样味门空劲活伴串瓶根圈片段份颗座")):
        if not right.startswith(tuple("童子女科歌孙媳时戏茶郎")):
            return "er5"
    if ch == "只":
        if left.endswith(_COUNTERS) and left[:-1].endswith(_DAYS):
            return "zhi3"
        if left.endswith(("万一", "唯一", "统一", "之一")):
            return "zhi3"
        if left.endswith(_YI_FIXED) and right.startswith(_ONLY):
            return "zhi3"
        if left.endswith(_COUNTERS) or left.endswith(("一只", "几只", "每只")):
            return "zhi1"
        if left.endswith(("这", "那", "哪")) and not right.startswith(_ONLY):
            return "zhi1"
    if ch == "得":
        if left.endswith(tuple("过玩睡说唱写看穿讲做听笑住吃考练画长卖拍走跑")) and right.startswith(
            ("怎么样", "怎样", "不错", "真", "还", "特别", "可", "见", "起", "晚", "很", "太")
        ):
            return "de5"
        if left.endswith(
            ("我", "你", "他", "她", "咱们", "大家", "可能", "估计", "都", "还", "你们", "我们", "他们")
        ) and right.startswith(_MODAL):
            return "dei3"
    if (
        ch == "个"
        and left.endswith(tuple("两三四五六七八九十"))
        and not right.startswith(("人信息", "体", "性", "头", "子", "别", "人简历"))
    ):
        return "ge5"
    if (
        ch == "了"
        and not right
        and left.endswith(tuple("停走开关来醒完好知到去没散亮上晚清水白热变下迟"))
        and not left.endswith(("不知", "没完", "没了"))
    ):
        return "le5"
    if ch == "候" and left.endswith("时"):
        return "hou5"
    if ch == "落":
        if left.endswith(_FALL) or right.startswith(_LAND):
            return "luo4"
        if left.endswith(("忘", "丢")) or right.startswith(("东西", "下东西", "下什么")):
            return "la4"
        if "把" in left and right.startswith(
            ("在家", "在车", "在外", "在屋", "在店", "在教室", "在学校", "在公司")
        ):
            return "la4"
    return None


def _pronounce(word, py):
    if word.get("pinyin") == py and word["lexical_tone"] == int(py[-1]):
        return
    onset, final, tone, phones = pinyin_to_ipa(py)
    onset, final = normalize_of(onset, final)
    word.update(
        prior_pinyin=word["pinyin"],
        lexical_tone=tone,
        onset=onset,
        final=final,
        ipa_phones=phones,
        is_func_word=tone == 5,
        pinyin=py,
    )
    _set_tone(word, tone)


def spoken_words(words):
    """Repair neutral reduplications and local polyphones within punctuation."""
    for phrase in clauses(words):
        chars = [w["hanzi"] for w in phrase]
        for i, w in enumerate(phrase):
            ch = chars[i]
            left = "".join(chars[max(i - 5, 0) : i])
            right = "".join(chars[i + 1 : i + 6])
            py = _reading(ch, left, right, w["punct_after"])
            if py:
                _pronounce(w, py)
                if py == "er5":
                    # The rhotic coda belongs to the preceding rime.
                    phrase[i - 1].update(pause_after_ms=0.0, prosodic_break=0, is_word_final=False)
            elif (
                ch in _DOUBLING
                and i
                and chars[i - 1] == ch
                and not right.startswith(ch)
                and phrase[i - 1]["pause_after_ms"] < 35
            ):
                if i == 1 or chars[i - 2] != ch:
                    _pronounce(w, w["pinyin"][:-1] + "5")
        repair_sandhi(phrase)
        for i, w in enumerate(phrase[:-1]):
            if w["hanzi"] != "一" or phrase[i + 1]["hanzi"] != "只":
                continue
            if (
                (i and chars[i - 1] == "第")
                or phrase[i + 1]["lexical_tone"] == 3
                and "".join(chars[max(i - 3, 0) : i + 1]).endswith(_YI_FIXED)
            ):
                _set_tone(w, 1)
            elif phrase[i + 1]["lexical_tone"] == 1:
                _set_tone(w, 4)
    return words


class SpeechEvents(flow.Events):
    """Keep the pitch gesture close to the lexical tone without flattening it."""

    def unary(self, g, X, Y, i, ids, want, c):
        cost = super().unary(g, X, Y, i, ids, want, c)
        F = self.a.F[ids]
        est = Y[i, :16]
        st = self.a.C[ids] + c.reg * self.reg[ids, None]
        center = F.mean(1) - est.mean()
        pitcherr = F - est
        d = np.sqrt((pitcherr**2).mean(1) + 0.15)
        change = st[:, 2] - st[:, 0]
        t = g[i]["tone"]
        # Penalize pitch tracking glitches and contours contradicting the tone.
        mismatch = np.maximum(
            0,
            (change if t == 4 else -change if t == 2 else abs(change) * 0.72 - 1.9 if t == 1 else -2.0)
            - 1.0,
        )
        slope = abs(np.diff(F, axis=1)).max(1)
        return (
            cost
            + 0.15 * np.minimum(d, 10)
            + 0.34 * mismatch
            + 0.29 * np.maximum(0.0, slope - 1.74)
            + 0.075 * np.maximum(0.0, abs(center) - 2.0) ** 1.38
            + 0.11 * np.maximum(0.0, abs(self.reg[ids]) - 2.4)
        )

    def edges(self, i, A, B, X, Y, w, c):
        z = super().edges(i, A, B, X, Y, w, c)
        left = self.a.F[A, -2:].mean(1) + self.reg[A] * c.reg
        right = self.a.F[B, :2].mean(1) + self.reg[B] * c.reg
        d = right - left[:, None]
        allowance = 2.65 if X.kind[i + 1] == 1 else 4.85
        return z + 0.103 * np.maximum(abs(d) - allowance, 0.0) ** 1.42


def _time_syllables(wds):
    """Distribute emphasis over vowels, leaving release and stop durations alone."""
    a = 0
    for j, w in enumerate(wds):
        last = j + 1 == len(wds)
        p = w["punct_after"]
        ms = w["pause_after_ms"]
        if not last and ms >= 35:
            if not p and ms < 110 and j - a < 10:
                w["pause_after_ms"] = 0.0
            elif not p:
                w["pause_after_ms"] = float(np.clip(ms * 0.89, 58.0, 130.0))
            elif p in ("，", ",", "、"):
                w["pause_after_ms"] = float(np.clip(ms * 1.04 + 18.0, 126.0, 275.0))
            elif p in ("。", "？", "！", ".", "?", "!"):
                w["pause_after_ms"] = float(np.clip(ms * 1.1 + 28.0, 267.0, 460.0))
        if w["pause_after_ms"] >= 35 or last:
            N = j - a + 1
            for i in range(a, j + 1):
                q = wds[i]
                weak = q["is_func_word"] or q["tone"] == 5
                unit = q["duration_ms"]
                on = q["onset_ms"]
                dur = unit - on
                focus = np.clip(q["prominence"][0], -0.7, 0.7)
                adj = 1.0
                if i == j:
                    if q["tone"] == 5:
                        adj = 1.04 if N < 4 else 0.99
                    elif N < 3:
                        adj = 1.11
                    else:
                        adj = 1.08
                elif i == a:
                    adj = 1.06 if N > 3 else 1.0
                elif weak:
                    adj = 0.89
                elif q["is_word_final"]:
                    adj = 1.07 if q.get("prosodic_break", 0) > 1 else 1.02
                if q["hanzi"] == "儿" and q["tone"] == 5:
                    adj = 0.84
                elif i < j and wds[i + 1]["hanzi"] == "儿" and wds[i + 1]["tone"] == 5:
                    adj *= 1.11 if i + 1 == j else 1.05
                if i != j and i != a:
                    adj *= 1.0 + 0.09 * focus
                    if N > 5:
                        adj *= 0.98
                r = np.clip(dur * adj, 40 if weak else 58, 368 if i == j else 302)
                q["duration_ms"] = on + r
            a = j + 1


class SpeechPlanner:
    """Reusable Mandarin planner, shared by the native reader and the converter."""

    def __init__(self, planner=None):
        if planner is None:
            from tools.naturalness.zh_p9_clone.voice import Planner

            planner = Planner.load()
        self.events = SpeechEvents(planner)
        self.path = flow.DialoguePath(self.events.v)

    def plan(self, text, rate=1.0):
        words = spoken_words(self.events.p.phrasing.plan(text))
        if not words:
            raise ValueError("The Mandarin planner did not find any pronounceable syllables")
        flow.plan(self.events, text, _CONFIG, words=words)
        _time_syllables(words)
        utterance = flow.articulate(self.path, words, rate * 0.93, p=_SELECTION)
        flow.transfer(self.events, utterance, _CONFIG)
        return utterance
