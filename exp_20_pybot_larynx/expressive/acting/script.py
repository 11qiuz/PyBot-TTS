"""Mandarin acting script. Directives annotate syllables without splitting their phonetic context."""
from __future__ import annotations

from dataclasses import dataclass, replace
import re

from .actions import ACTIONS
from ..emotion_parser import _EMOTION_TAG_ALIASES, _PAUSE_TAG_RE, _VOCALIZATION_ALIASES


# Distinguish a quiet voice, a breathy voice and voiceless whispering.
_STYLES = {
    **_EMOTION_TAG_ALIASES,
    "中性":"neutral", "喜悦":"happy", "欣喜":"happy", "愉快":"happy", "惊喜":"surprised", "带笑":"smile", "带笑说话":"smile", "笑着说":"smile",
    "微笑":"smile", "含笑":"smile", "忍笑":"stifle", "憋笑":"stifle", "小声":"hush", "轻声":"soft",
    "放轻声音":"soft", "轻声说":"soft", "大声":"loud", "大声说":"loud", "高声":"loud",
    "扬声":"loud", "大声招呼":"loud", "喊话":"loud",
    "压低声音":"low", "低声":"low", "气声":"airy", "耳语":"whisper", "悄声":"hush",
    "真耳语":"whisper", "强忍哭声":"restrained", "忍住眼泪":"restrained", "含泪":"restrained", "哭腔":"cry", "哭":"cry", "哭泣":"cry",
    "哽咽":"choked", "啜泣着说":"cry", "抽泣着说":"cry", "紧张":"tense",
    "颤抖":"trembling", "发抖":"trembling", "不安":"tense", "恐慌":"fearful",
    "惊恐":"fearful", "慌张":"fearful", "惊慌":"fearful", "喊叫":"shout", "大喊":"shout", "喊":"shout",
    "怒吼":"shout", "气愤":"angry", "暴怒":"angry", "压抑":"suppressed", "压抑愤怒":"suppressed",
    "认真":"serious", "冷静":"serious", "沉重":"serious", "轻柔":"gentle",
    "失落":"sad", "低落":"sad", "委屈":"aggrieved", "委屈地说":"aggrieved",
    "悲痛":"aggrieved","悲恸":"aggrieved","带着哭意":"aggrieved","难过得说不出话":"choked",
    "厌恶":"disgust","嫌弃":"disgust","反感":"disgust","轻蔑":"disgust","不屑":"disgust",
    "松了一口气":"relief", "如释重负":"relief", "松口气":"relief", "放松":"relief",
    "无奈":"resigned", "疲惫":"tired", "疲倦":"tired", "困倦":"sleepy",
    "困了":"sleepy", "慵懒":"lazy", "懒洋洋":"lazy", "犹豫":"hesitant",
    "迟疑":"hesitant", "思考":"thinking", "欲言又止":"unfinished",
    "口吃":"stutter", "结巴":"stutter", "自我纠正":"repair", "纠正":"repair",
}
_STYLES.update({v:v for v in tuple(_STYLES.values())})
_EVENTS = {k:v[0] for k,v in _VOCALIZATION_ALIASES.items()}
_EVENTS.update({"呼吸":"breath", "换气":"refill", "呼气":"exhale", "吐气":"exhale",
                "喘气":"pant", "抽泣":"sob", "啜泣":"sob", "抽气":"catch",
                "大笑":"laugh", "笑":"laugh", "倒吸一口气":"gasp","呜咽":"whimper","whimper":"whimper",
                "gasp":"gasp", "sob":"sob", "exhale":"exhale"})
_MODIFIERS = {
    "逐渐加快":("accel",1.), "渐快":("accel",1.), "越说越快":("accel",1.),
    "逐渐放慢":("accel",-1.), "渐慢":("accel",-1.), "越说越慢":("accel",-1.),
    "加快":("rate",1.), "放慢":("rate",-1.), "慢慢地":("rate",-1.),
    "渐强":("swell",1.), "逐渐积累":("swell",1.), "逐渐增强":("swell",1.),
    "渐弱":("swell",-1.), "慢慢消退":("swell",-1.), "逐渐消退":("swell",-1.),
    "爆发":("burst",True), "突然爆发":("burst",True), "突然":("burst",True),
    "轻微":("weight",.55), "强烈":("weight",1.22),
}
_TOKEN = re.compile(r"\[([^\[\]\n]+)\]|【([^【】\n]+)】|(\*\*|\*)")
_HAN = re.compile(r"[\u3400-\u9fff]")
_BREAKS = "，、。！？；：…—～"
_QUOTE = "「」『』“”‘’()（）《》\"' "
_DIGITS = "零一二三四五六七八九"
_NORMAL = str.maketrans(",.!?;:~", "，。！？；：～")


@dataclass(frozen=True)
class Direction:
    styles: tuple[str,...] = ()
    accel: float = 0.
    rate: float = 0.
    swell: float = 0.
    burst: bool = False
    weight: float = 1.
    transition: bool = False
    action: str = ""
    reset: bool = False


@dataclass(frozen=True)
class Mark:
    char: str
    direction: Direction
    focus: int
    group: int
    progress: float = .5
    prior_progress: float = 0.


@dataclass(frozen=True)
class Line:
    text: str
    marks: tuple[Mark,...]
    # Punctuation after each spoken syllable, including the sentence terminator.
    breaks: tuple[str,...]


@dataclass(frozen=True)
class Event:
    kind: str
    duration_ms: float = 0.
    weight: float = 1.


def style_name(name):
    key = name.strip().lower()
    if key not in _STYLES:
        raise ValueError(f"未知中文表演方式 [{name}]")
    return _STYLES[key]


def _tag(key, current):
    """Compound tags can mix intentions and modifiers. Events are ordered."""
    specs, styles, events = {}, [], []
    for part in re.split(r"[,，、+＋/]",key):
        p = part.strip().lower()
        if not p:
            raise ValueError(f"空指令 [{key}]")
        if p in _EVENTS:
            events.append(Event(_EVENTS[p]))
        elif (pause := _PAUSE_TAG_RE.fullmatch(p)):
            val = float(pause[1] or .42) * (1 if pause[2] == "ms" else 1000)
            if not 20 <= val <= 8000:
                raise ValueError("停顿须在 20 到 8000 毫秒内")
            events.append(Event("pause",val))
        elif p in ACTIONS:
            if "action" in specs and specs["action"]!=ACTIONS[p]:
                raise ValueError("同一处请指定一个说话目的")
            specs["action"] = ACTIONS[p]
        elif p in _MODIFIERS:
            attr, val = _MODIFIERS[p]
            specs[attr] = val
        elif p.startswith(("强度=", "强度:", "强度：")):
            strength = float(p[3:])
            if not 0. <= strength <= 1.5:
                raise ValueError("强度须在 0 到 1.5 内")
            specs["weight"] = strength
        else:
            if p.startswith(("逐渐转为","逐渐转向")):
                specs["transition"] = True
                p = p[4:]
            styles.append(style_name(p))
    if styles:
        current = Direction(styles=tuple(dict.fromkeys(styles)))
    if specs and not styles:
        current = replace(current,burst=False,transition=False,reset=False)
        if specs.get("burst"):
            stronger = {"suppressed":"angry","restrained":"cry","choked":"cry","aggrieved":"cry",
                        "tense":"fearful","happy":"excited","smile":"excited"}
            styles = tuple(stronger.get(k,k) for k in current.styles) or ("angry",)
            current = replace(current,styles=styles,swell=0.)
        elif specs.get("swell") and not current.styles:
            current = replace(current,styles=("tense",))
    return replace(current, **specs), [replace(e, weight=specs.get("weight",1.)) for e in events], bool(styles or specs)


def parse_script(text: str, *, mode: str = "auto") -> list[Line | Event]:
    """Parse before pronunciation. Unsupported directions are errors, never spoken text.

    Plain tags persist until another direction or [自动]. [恢复] or [/] pops
    the last change. An explicit stutter creates one marked initial repetition.
    """
    if mode=="auto":
        start = Direction()
    elif mode.strip().lower() in ACTIONS:
        start = Direction(action=ACTIONS[mode.strip().lower()])
    else:
        start = Direction((style_name(mode),))
    direction = start
    stack: list[Direction] = []
    group, focus, cursor = 0,0,0
    parts: list[Line | Event] = []
    marks, pauses = [], []
    repeat_next = False

    def flush():
        if marks:
            plain = "".join(m.char + b for m,b in zip(marks,pauses))
            parts.append(Line(plain,tuple(marks),tuple(pauses)))
            marks.clear()
            pauses.clear()

    def literal(piece):
        nonlocal repeat_next
        piece = re.sub(r"\.{2,}|…+", "…", piece).replace("--","—").translate(_NORMAL)
        for ch in piece:
            if ch == "\n":
                if marks and not pauses[-1]:
                    pauses[-1] = "。"
                flush()
                continue
            if ch.isspace() or ch in _QUOTE:
                continue
            if "0" <= ch <= "9":
                ch = _DIGITS[int(ch)]
            if ch in _BREAKS:
                if marks and (not pauses[-1] or ch not in pauses[-1]):
                    pauses[-1] += ch
                continue
            if not _HAN.fullmatch(ch):
                raise ValueError(f"独立中文合成不支持字符 {ch!r}，请使用中文或已定义的表演标签")
            if marks and any(x in pauses[-1] for x in "。！？；"):
                flush()
            if repeat_next:
                marks.append(Mark(ch,direction,focus,group))
                pauses.append("—")
                repeat_next = False
            marks.append(Mark(ch,direction,focus,group))
            pauses.append("")

    for token in _TOKEN.finditer(text):
        literal(text[cursor:token.start()])
        cursor = token.end()
        if token[3]:
            level = len(token[3])
            if focus and focus != level:
                raise ValueError("请用同样数量的星号结束重读")
            focus = 0 if focus else level
            continue
        key = (token[1] or token[2]).strip()
        if key in ("/","恢复","还原") or key.startswith("/"):
            if not stack:
                raise ValueError("没有可恢复的前一段表演")
            if key.startswith("/") and len(key)>1:
                closing = key[1:].strip().lower()
                ok = (ACTIONS[closing]==direction.action if closing in ACTIONS
                      else style_name(closing) in direction.styles)
                if not ok:
                    raise ValueError("结束标签与当前表演方式不符")
            direction = stack.pop()
            group += 1
            repeat_next = False
            continue
        if key in ("自动","auto"):
            direction = Direction(reset=True)
            stack.clear()
            group += 1
            repeat_next = False
            continue
        new, events, changed = _tag(key,direction)
        if events:
            flush()
            parts.extend(events)
        if changed:
            stack.append(direction)
            direction = new
            group += 1
            repeat_next = "stutter" in direction.styles
    literal(text[cursor:])
    flush()
    if focus:
        raise ValueError("重读标记未闭合")
    if not parts:
        raise ValueError("没有可合成的汉字或副语言动作")
    # The direction clock belongs to the script. A comma, event or new sentence
    # need not restart a crescendo, acceleration or gradual change of intention.
    sizes = {}
    for item in parts:
        if isinstance(item,Line):
            for m in item.marks:
                sizes[m.group] = sizes.get(m.group,0)+1
    ordinal = {}
    for i,item in enumerate(parts):
        if not isinstance(item,Line):
            continue
        updated = []
        for m in item.marks:
            j = ordinal.get(m.group,0)
            n = sizes[m.group]
            phase = j/(n-1) if n>1 else (0. if m.direction.burst else 1. if m.direction.transition else .5)
            updated.append(replace(m,progress=phase,prior_progress=max(0.,j-1)/max(1,n-1)))
            ordinal[m.group] = j+1
        parts[i] = replace(item,marks=tuple(updated))
    return parts
