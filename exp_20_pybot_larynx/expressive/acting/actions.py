"""Conversational actions: what the speaker wants the listener to do.

An action chooses a lexical centre, preparation time and type of release.
Affect is separately specified. A tagged affect takes precedence over the
suggested background, and an explicit emphasis replaces the inferred centre.
"""
from __future__ import annotations

from dataclasses import dataclass,replace
import math
import re

ACTIONS = {
    "提醒":"remind","叮嘱":"remind","挽留":"plead","恳求":"plead","央求":"plead","哀求":"plead",
    "命令":"order","制止":"order","喝止":"order","试探":"probe","试探着问":"probe",
    "安抚":"soothe","哄劝":"soothe","逞强":"deny","强撑":"deny","嘴硬":"deny",
    "呼唤":"call","呼喊":"call","隔远喊":"call","远远喊":"call","警告":"warn","示警":"warn",
}
ACTIONS.update({k:k for k in tuple(ACTIONS.values())})

# An explicit direction can override any of these background colours.
BACKGROUND = {
    "remind": {"gentle":.33,"serious":.26},
    "plead": {"aggrieved":.43,"gentle":.34,"hesitant":.14},
    "order": {"serious":.57,"suppressed":.36},
    "probe": {"hesitant":.38,"gentle":.26},
    "soothe": {"gentle":.67,"soft":.25},
    "deny": {"restrained":.52,"hesitant":.23},
    "call": {"loud":.78,"shout":.21},
    "warn": {"tense":.36,"loud":.54},
}


@dataclass(frozen=True)
class Action:
    kind: str = ""
    source: str = ""
    index: int = -1
    strength: float = 0.


@dataclass(frozen=True)
class Point:
    kind: str = ""
    source: str = ""
    distance: int = 0        # signed syllables from the lexical nucleus
    strength: float = 0.
    selected: bool = False    # explicit emphasis or question/answer alignment


_REPORT_IN = re.compile(
    "听说|他说|她说|我说过|你说过|别人说|没说|没让|不是说|没叫|让他|让她|"
    "叫我|叫他|叫她|写着|喊着|说道|问道|如果|要是"
)
_REPORT_BEFORE = re.compile(
    "(?:上写着|写着|喊着|叫着|说道|问道|听他说|听她说|我从没说|我没说|"
    "(?:他|她|它|别人|大家|有人|老师|妈妈|爸爸|医生|老板|上面|牌子上|纸上|书上|信上|手机上)"
    "(?:刚才|刚刚|还|也|又|大|小声|一直|老|总)?(?:说|讲|喊|大喊|叫)|"
    "(?:没|别|不要|不是|从没|别老|别总)(?:跟[我你他她])?(?:说|让|叫|喊|写))$"
)
_IMPATIENT_Q = re.compile("到底|快点|赶紧|闭嘴|别吵|别闹|消停|滚|出去|听懂|搞清楚")


def infer(s,edge,before,after,reply):
    # Avoid acting out reported instructions, hypotheticals or negated commands.
    if _REPORT_IN.search(s) or _REPORT_BEFORE.search(before):
        return ""
    if s in ("我没事","我真的没事","我没有哭","我没哭","我挺好的") and (
            "…" in edge or after.startswith(("真的","不用","没事","别担心"))):
        return "deny"
    if s in ("真的","真的没事","没骗你","真的没哭") and before.endswith(("我没事","我真的没事","我没哭","我挺好的")):
        return "deny"
    if re.match("^(你|大家|千万|你们)?(小心|快躲|当心|快闪开|快跑|别动|快停下)",s):
        return "warn"
    if (re.match("^(求求你|求你|拜托|再陪我|陪陪我|别丢下我|不要丢下我|别离开我)",s)
            or re.fullmatch("(你|你能不能|求你)?(别走|不要走|留下来|再等等|再等一下)(好吗|好不好|行吗|了|啊)?",s)
            or before.endswith(("求求你","拜托你","求你","就这一次"))):
        return "plead"
    if re.match("^(你|你们|大家)?(记得|别忘了|不要忘了|千万别|可别忘|记住|记好)",s):
        return "remind"
    if (re.match("^(别害怕|别担心|别急|别怕|别哭|慢慢来|没事的|放心吧|不用怕|有我在)",s)
            or reply=="reassure" and len(s)>1):
        return "soothe"
    if (re.match("^(给我站住|给我闭嘴|站住|住手|不许动|闭嘴|放开我|出去|马上停下|立刻停下)$",s)
            or ("！" in edge and re.match("^(你|你们)?(马上|立刻|别再|不许|把.+给我|都给我)",s))):
        return "order"
    if ("？" in edge and not _IMPATIENT_Q.search(s)
            and re.search("方不方便|方便吗|能不能|可不可以|是不是有点|要不然|要不要|该不会|愿不愿意",s)):
        return "probe"
    if (s in ("喂","有人吗","听得见吗") and "！" in edge) or before.endswith(("喂","嗨")) and "！" in edge:
        return "call"
    return ""


_TRAIL = "了吧呀啊吗呢么啦的嘛哇噢哦哟呗哪着"
_VERBS = (
    "告诉|停|站|住手|放|坐|等|走|跑|回来|来|听|看|关|开|打|把|拿|说|碰|动|叫|"
    "过来|带|留|陪|帮|去|换|答应|出去|回|走开|躲|下来|继续|搞定"
)
_HEAD_FIRST_PAIRS = {
    "告诉","关上","打开","放下","拿起","拿走","带走","过来","过去","出来","出去","回来","回去",
    "下来","下去","上去","上来","说完","做完","听完","看完","坐下","停下","留下","站住",
    "记住","走开","放宽","一起","慢点","快点","早点","晚点","轻点","小点","一点","一下",
    "这里","那里","这边","那边","前面","后面","左边","右边","上面","下面","外面","里面",
    "听着","看着","等着","拿着","坐着","站着","什么","怎么","这么","那么","会儿",
}
_DIR_COMPLEMENTS = {"起来","下来","上去","下去","过来","过去","出来","出去","回来","回去"}
_FUNC_CHARS = set("我你他她它这那您在把被跟和从对向给的得地了着吗呢呀啊吧个件扇次趟遍儿")
_ANOTA = re.compile(r"([方能可愿要行好高喜清])不\1")


def _salient_content(s, units, *, start=0, prefer="late"):
    """Pick a prosodically natural lexical head, avoiding particles, weak complements and bare pronouns."""
    end = max(start, len(s.rstrip(_TRAIL)) - 1)
    if start >= end:
        return min(start, len(s) - 1)
    scores = [0.0] * (end + 1)
    span = max(1, end - start)
    for k in range(start, end + 1):
        ch = s[k]
        u = units[k]
        sc = 0.0
        if u.get("tone") == 5:
            sc -= 1.5
        if u.get("is_func_word"):
            sc -= 0.9
        if ch in "我你他她它这那您":
            sc -= 0.7
        if ch in "在把被跟和从对向给的得地了着吗呢呀啊吧个件扇次趟遍儿":
            sc -= 1.2
        if ch == "很" and k + 1 <= end:
            sc -= 0.85
        if k > 0 and k + 1 < len(s) and ch == "不" and s[k - 1] == s[k + 1]:
            sc -= 1.5
            if k - 1 >= start:
                scores[k - 1] += 0.6
        if k >= 2 and s[k - 1:k + 1] in _DIR_COMPLEMENTS and s[k - 2] not in _FUNC_CHARS:
            sc -= 1.2
            scores[k - 1] -= 1.0
            if k - 2 >= start:
                scores[k - 2] += 0.65
        elif k > 0 and s[k - 1:k + 1] in _HEAD_FIRST_PAIRS:
            sc -= 1.1
            if k - 1 >= start:
                scores[k - 1] += 0.45
        elif k > 0 and ch in "上下来去完起掉住" and s[k - 1] not in _FUNC_CHARS and not units[k - 1].get("is_func_word"):
            sc -= 1.1
            if k - 1 >= start:
                scores[k - 1] += 0.45
        elif k > 0 and ch in "里边儿" and not units[k - 1].get("is_word_final", True):
            sc -= 1.0
            if k - 1 >= start:
                scores[k - 1] += 0.35
        if k + 1 < len(s) and s[k:k + 2] in ("这边", "那边", "这里", "那里"):
            sc += 0.65
        pos = (k - start) / span
        sc += 0.25 * (pos if prefer == "late" else 1.0 - pos)
        scores[k] += sc
    return max(range(start, end + 1), key=lambda k: scores[k])


def centre(kind,s,units):
    """Lexical nucleus for a conversational action using construction cues and word-head salience."""
    end = max(0,len(s.rstrip(_TRAIL))-1)
    if kind=="warn":
        trigger = re.search("小心|当心|快躲|快闪|快跑|快停|快|别动|别碰|别|停|危险|注意",s)
        if trigger:
            return trigger.start()
        return _salient_content(s,units,prefer="early")
    if kind=="order":
        lead = re.match("^(?:你们|你|大家)?(?:现在)?(?:马上|立刻|都给我|给我)?(?:不许|别再|不要|别)?",s)
        # If a verb takes a 2-char directional complement (e.g. 收起来), stress the verb before it.
        dcomp = re.search("起来|下来|上去|下去|过来|过去|出来|出去|回来|回去", s[lead.end():])
        if dcomp and lead.end() + dcomp.start() > lead.end():
            v_pos = lead.end() + dcomp.start() - 1
            if s[v_pos] not in _FUNC_CHARS and not units[v_pos].get("is_func_word"):
                return v_pos
        # A disposal or prohibition construction carries the command on its main verb or prohibition.
        it = [m for m in re.finditer(_VERBS,s[lead.end():])
              if not (lead.end() + m.start() >= 2 and s[lead.end()+m.start()-1:lead.end()+m.start()+1] in _DIR_COMPLEMENTS)]
        if it:
            preferred = next((m for m in it if m[0]!="把"),it[0])
            return lead.end()+preferred.start()
        prohib = re.search("不能|不许|不准|不要|别",s)
        if prohib:
            return prohib.start()
        return _salient_content(s,units,start=min(lead.end(),end),prefer="early")
    if kind=="remind":
        key = re.search("明天|今天|今晚|下午|早上|晚上|中午|周[一二三四五六日]|[一二两三四五六七八九十]点|那边|这里|那里|门口|前面|后面|左边|右边",s)
        if key:
            return key.start()
        return _salient_content(s,units,prefer="late")
    if kind=="plead":
        if end>0 and s[end]=="我" and s[end-1] in "等陪看听帮带留":
            return end
        key = re.search("求求|拜托|别走|不要走|别离开|别丢下|留下|再等|再|陪|别|等|求|请|不要",s)
        if key:
            return key.start()
        return _salient_content(s,units,prefer="late")
    if kind=="call":
        if len(s)<=2 or s[0] in "喂哎嘿嗨":
            return 0
        return _salient_content(s,units,prefer="late")
    if kind=="deny":
        key = re.search("没事|没哭|没骗|真的|挺好|不算|算什么|搞定|撑得住|不要紧|没|真|不|挺",s)
        if key:
            return key.start()
        return _salient_content(s,units,prefer="early")
    if kind=="probe":
        anota = _ANOTA.search(s)
        if anota:
            return anota.start()
        key = re.search("方便|愿意|可以|有点|是不是|不能|不要|不是",s)
        if key:
            return key.start()
        return _salient_content(s,units,prefer="late")
    if kind=="soothe":
        key = re.search("有我在|我在|别怕|别担心|别急|别哭|放心|没事|不走|在这|慢慢|慢点|放宽|陪|听",s)
        if key:
            tok = key[0]
            if tok in ("慢慢","慢点","放宽","陪","听"):
                return key.start()
            return min(key.start()+len(tok)-1,end)
        return _salient_content(s,units,prefer="late")
    return _salient_content(s,units,prefer="late")


def choose(marks,units,s,edge,before,after,reply,*,enabled):
    d = marks[0].direction
    if not enabled or "whisper" in d.styles:
        return Action()
    if d.action:
        kind,source,weight = d.action,"tag",1.
    else:
        if d.styles==("neutral",) or len(s)<2 and s not in ("喂","走","停"):
            return Action()
        kind = infer(s,edge,before,after,reply)
        if not kind:
            return Action()
        # Avoid overriding a deliberate counter-reading with a heuristic.
        if d.styles and not (set(d.styles)&set(BACKGROUND[kind]) or
                  kind=="order" and set(d.styles)&{"angry","shout"} or
                  kind=="plead" and set(d.styles)&{"cry","choked","sad","restrained"}):
            return Action()
        source,weight = ("reply" if reply=="reassure" else "text"),.72 if not d.styles else .60
    return Action(kind,source,centre(kind,s,units),weight)


def inflect(shape,pace,point,tail,weak):
    """Move duration into a goal-bearing vowel and shape the release."""
    k,d,force = point.kind,point.distance,point.strength
    centre = float(d==0)
    prep = float(d==-1)
    decay = math.exp(-.64*(d-1)) if d>0 else 0.
    # Pacing, vowel hold, after-accent pace and final extension.
    speed,hold,after,finish = {
        "order":(.22,.16,.22,-.13),"warn":(.24,.12,.21,-.05),
        "remind":(.06,.21,.07,-.01),"soothe":(-.06,.14,-.04,.20),
        "plead":(-.14,.28,-.08,.18),"probe":(-.13,.09,-.09,.19),
        "deny":(.18,.08,.04,.14),"call":(.02,.36,.02,.24),
    }[k]
    effective = (.64 if point.selected else 1.)*force
    adjust = (hold*centre+finish*float(tail))*(.67 if weak else 1.)
    if k=="deny" and d<0:
        adjust += .096
    if k=="call" and tail and centre:
        adjust -= .11
    pace += effective*(speed*prep+after*decay)
    return replace(shape,lengthen=shape.lengthen+effective*adjust),pace
