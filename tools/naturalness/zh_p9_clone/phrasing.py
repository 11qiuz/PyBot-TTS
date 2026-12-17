"""Predict spoken word boundaries, short pauses and local reading repairs."""

from __future__ import annotations
from collections import Counter

import numpy as np
from scipy.special import logsumexp
from exp_v5_arch.crossling_frontend import pinyin_to_ipa
from exp_20_pybot_larynx.acoustics.knowledge import normalize_of
from ..zh_p9_trajectory import plan
from .features import clauses, START, dictionary_observations, history, next_state


def characters(words):
    return "".join(w["hanzi"] for w in words)


def _set_tone(w, tone):
    w.update(
        tone=tone,
        pinyin=w["pinyin"][:-1] + str(tone),
        stress_or_tone="T" + str(tone),
        ipa=" ".join(w["ipa_phones"]) + " T" + str(tone),
    )


def _reading(left, ch, right):
    """Limit corrections to local contexts within a punctuation group."""
    if ch == "得":
        if left.endswith(
            (
                "早上",
                "晚上",
                "下午",
                "上午",
                "中午",
                "明天",
                "今天",
                "现在",
                "这次",
                "还是",
                "一定",
                "恐怕",
                "可能",
            )
        ) and right.startswith(tuple("去来做回找先再注意换请把赶写想跟等帮交上买抓带")):
            return "dei3"
        if left.endswith(
            tuple(
                "说睡起醒走开跑想干考写画做看打变急累忙冻疼吓长演听感玩过记用跳唱穿学吃站笑来冷热活抱摔病飞讲洗吵压受躲猜拍放等滚"
            )
        ):
            if right.startswith(
                (
                    "很",
                    "太",
                    "更",
                    "像",
                    "这么",
                    "那么",
                    "不",
                    "多",
                    "最",
                    "清",
                    "比",
                    "可",
                    "好",
                    "够",
                    "真",
                    "特别",
                    "快",
                    "慢",
                    "要",
                    "有点",
                    "见",
                    "着",
                    "准",
                    "晚",
                    "早",
                    "住",
                    "起",
                    "过",
                    "下",
                    "进",
                    "了",
                    "开",
                    "出",
                    "上",
                    "懂",
                    "到",
                    "及",
                    "慌",
                    "完",
                    "顺",
                    "远",
                    "仔细",
                    "漂亮",
                    "一",
                    "轻",
                    "挺",
                )
            ):
                return "de5"
    if ch == "种" and (
        left.endswith(("谁", "亲手", "自己", "刚刚", "当年", "打算", "准备", "农民", "爷爷", "奶奶"))
        and right.startswith(("的", "了", "过", "下", "上", "菜", "树", "花", "地", "大豆", "水稻"))
    ):
        return "zhong4"
    if ch == "中" and (
        right.startswith(("奖", "签", "招", "选", "计", "毒", "暑"))
        or (
            left.endswith(("没", "猜", "射", "命", "击", "认", "选", "看", "押", "挑", "抽", "答"))
            and right.startswith(
                ("了", "的", "过", "没", "吗", "啦", "啊", "呀", "意", "你", "他", "她", "彩")
            )
        )
    ):
        return "zhong4"
    if (
        ch == "倒"
        and right.startswith(("是", "也", "还", "真", "想", "要", "挺"))
        and not left.endswith(("滑", "摔", "跌", "躺", "病"))
    ):
        return "dao4"
    if (
        ch == "地"
        and left.endswith(
            (
                "慢",
                "快",
                "悄",
                "轻",
                "好",
                "紧",
                "猛",
                "声",
                "然",
                "静",
                "劲",
                "清楚",
                "认真",
                "仔细",
                "温柔",
            )
        )
        and right
        and not right.startswith(
            ("方", "点", "面", "球", "区", "板", "图", "铁", "上", "下", "址", "带", "势", "震")
        )
    ):
        return "de5"
    if left and right and left[-1] == right[0]:
        if ch == "一" and left[-1] in "看想试说做听聊问等走查算找放尝读瞧笑猜讲转画认跑比扫":
            return "yi5"
        if ch == "不" and left[-1] in "是要对想会能好行可去看听说吃来忙认买":
            return "bu5"
    if (
        ch == "个"
        and left.endswith(tuple("那这有一哪每来半下上几"))
        and not right.startswith(("性", "体", "头", "别", "子", "人信息", "人隐私", "人简历"))
    ):
        return "ge5"
    if ch == "气" and left.endswith(("运", "力", "脾", "客", "福", "名")):
        return "qi5"
    if ch == "拾" and left.endswith("收"):
        return "shi5"
    if ch == "诉" and left.endswith("告") and not right.startswith(("讼", "求", "人", "状", "权", "请求")):
        return "su5"
    if ch == "女" and left.endswith("闺"):
        return "nv5"
    if (
        ch == "上"
        and left.endswith(("晚", "早"))
        and not right.startswith(("班", "学", "课", "车", "市", "涨", "线", "午"))
    ):
        return "shang5"
    return None


def readings(words):
    for group in clauses(words):
        s = characters(group)
        for i, w in enumerate(group):
            py = _reading(s[max(i - 9, 0) : i], s[i], s[i + 1 : i + 9])
            if py is None:
                # The upstream text and surface tone may disagree after sandhi.
                _set_tone(w, w["tone"])
                continue
            o, f, t, ipa = pinyin_to_ipa(py)
            o, f = normalize_of(o, f)
            w.update(
                prior_pinyin=w["pinyin"],
                lexical_tone=t,
                onset=o,
                final=f,
                ipa_phones=ipa,
                is_func_word=t == 5,
                pinyin=py,
            )
            _set_tone(w, t)
    return words


def repair_sandhi(group):
    # A pause can intervene between consecutive underlying third tones.
    for i, w in enumerate(group):
        if w["lexical_tone"] != 3:
            continue
        paired = i + 1 < len(group) and group[i + 1]["lexical_tone"] == 3 and w["pause_after_ms"] < 35.0
        _set_tone(w, 2 if paired else 3)


def consecutive(t):
    pos = (
        (t["uid"][:-1] == t["uid"][1:])
        & ((t["syllable"][:-1] + 1) == t["syllable"][1:])
        & (t["punct"][:-1] == "")
    )
    return np.flatnonzero(pos)


def logit(y, n):
    p = (y + 1.2) / (n + 2.4)
    return np.log(p / (1.0 - p))


def corpus_level(t):
    ix = consecutive(t)
    left = t["hanzi"][ix]
    r = t["hanzi"][ix + 1]
    wl = Counter(left.tolist())
    wr = Counter(r.tolist())
    pairs = Counter(zip(left.tolist(), r.tolist()))
    joined = Counter((a, b) for a, b, y in zip(left.tolist(), r.tolist(), t["break"][ix]) if y == 0)
    out = {}
    for (a, b), n in pairs.items():
        yes = joined[(a, b)]
        if n < 2:
            continue
        pmi = n / np.sqrt(wl[a] * wr[b])
        confidence = logit(yes, n)
        out[a + b] = (confidence, pmi, n)
    return out


def text_data(group):
    return "".join(w["hanzi"] for w in group), [w["onset"] for w in group], [w["tone"] for w in group]


class Phrasing:
    def __init__(self, voice, tables):
        self.table = tables.grammar
        self.hist = {}
        self.hints = corpus_level(voice.tokens)

    def weigh(self, feats):
        w = np.zeros(4)
        for f, k, weight in feats:
            z = self.table.get(f + "=" + str(k))
            if z is not None:
                w += weight * z
        return w

    def evidence(self, words):
        seq = [self.weigh(ft) for ft in dictionary_observations(*text_data(words))]
        return np.column_stack([np.zeros(len(seq)), seq]) if seq else np.zeros((0, 5))

    def hints_for(self, words):
        s = characters(words)
        H = np.zeros(len(s) - 1)
        for j, (a, b) in enumerate(zip(s, s[1:])):
            pair = a + b
            z, pmi, n = self.hints.get(pair, (0.0, 0.0, 0))
            if pmi > 0.055 and z > 0.96:
                H[j] -= min(2.3, (0.54 * z + 0.84) * pmi**0.27)
            if pmi > 0.08 and n >= 2:
                H[j] -= 0.32
            if z < -0.95 and n >= 5:
                H[j] += 0.45
            if a in "得的地儿着过吗呢了嘛呀吧" and j and b not in "的地吗了吗呢啊嘛呀":
                H[j] += 0.19
            if (b in "的得着呢吗了呀嘛吧" and a not in "了的地呢吧") or (
                a == b and a not in "人年天每谁家处"
            ):
                H[j] -= 0.85
            if b == "地" and words[j + 1]["tone"] == 5:
                H[j] -= 1.65
            if a in "每这那哪一个半" and b in "些个本张辆" and a != b:
                H[j] -= 0.75
            if words[j].get("word_len", 1) > 1 and not words[j].get("is_word_final"):
                H[j] -= 0.45
            if a in "慢轻悄" and b == "地":
                H[j] -= 1.5
        return H

    def apply_words(self, words, beam=45):
        if len(words) < 2:
            return []
        scores = self.evidence(words)
        H = self.hints_for(words)
        scores[:, 1:] += 0.88 * H[:, None]
        scores[:, 1:] += np.asarray([0.0, 0.0, 0.87, 0.56])
        n = len(words)
        paths = {START: (0.0, ())}
        for i, w in enumerate(scores):
            states = list(paths)
            for s in states:
                if s not in self.hist:
                    self.hist[s] = self.weigh(history(*s))
            P = np.tile(w, (len(states), 1))
            P[:, 1:] += np.array([self.hist[s] for s in states])
            # Preserve lexical clitics and keep 1-syllable commands intact.
            if min(i + 1, n - i - 1) < 2:
                P[:, 3:] -= 3.1
            if words[i + 1]["tone"] == 5:
                P[:, 2:] -= 1.55
            P -= logsumexp(P, axis=1)[:, None]
            result = {}
            for k, st in enumerate(states):
                val, head = paths[st]
                for y, z in enumerate(P[k]):
                    a = next_state(st, y)
                    if a not in result or result[a][0] < val + z:
                        result[a] = (val + z, head + (y,))
            paths = dict(sorted(result.items(), key=lambda kv: -kv[1][0])[:beam])
        return max(paths.values())[1]

    def plan(self, text, *, allow_pauses=True):
        words = readings(plan(text))
        for group in clauses(words):
            labels = self.apply_words(group)
            for w, k in zip(group, labels):
                w["prosodic_break"] = (0, 1, 2, 2, 3)[k]
                w["pause_after_ms"] = (0.0, 0.0, 0.0, 59.0, 112.0)[k] if allow_pauses else 0.0
            w = group[-1]
            p = w["punct_after"]
            if p == "、":
                w.update(pause_after_ms=91.0, prosodic_break=2)
            elif p in ("，", ","):
                w.update(pause_after_ms=172.0, prosodic_break=3)
            elif p in ("；", "：", ";", ":"):
                w.update(pause_after_ms=220.0, prosodic_break=3)
            elif w is not words[-1]:
                w.update(pause_after_ms=277.0, prosodic_break=3)
            else:
                w["prosodic_break"] = 4
            repair_sandhi(group)
            start = 0
            for i, w in enumerate(group):
                if w["prosodic_break"] == 0 and i + 1 < len(group):
                    continue
                for j, z in enumerate(group[start : i + 1]):
                    z.update(word_len=i + 1 - start, pos_in_word=j, is_word_final=start + j == i)
                start = i + 1
        pause_lengths(words)
        return words


def pause_lengths(words):
    """Scale pauses using the lengths of neighboring text groups."""
    n = len(words)
    a = 0
    for i, w in enumerate(words):
        stop = w["punct_after"]
        if w["pause_after_ms"] < 35.0 and i + 1 < n:
            continue
        prev = i + 1 - a
        after = n - i - 1
        count = min(
            after, max(0, next((j + 1 for j, v in enumerate(words[i + 1 :]) if v["punct_after"]), after))
        )
        if i + 1 < n:
            if stop in ("，", ",", "、"):
                ms = 54.0 + np.clip(0.52 * prev + 0.48 * count, 2.0, 10.0) * 17.0
                if w["tone"] == 5:
                    ms += 26.0
                if stop == "、":
                    ms *= 0.53
                if w["hanzi"] in "但说是得想看在才":
                    ms *= 0.71
            elif not stop:
                ms = (
                    (46.0 + 3.8 * min(8, prev))
                    if w["pause_after_ms"] < 100.0
                    else 85.0 + 4.0 * min(8, prev)
                )
            else:
                ms = w["pause_after_ms"] + np.clip(prev + count - 10.0, -4.0, 4.0) * 12.0
            w["pause_after_ms"] = float(ms)
        a = i + 1
