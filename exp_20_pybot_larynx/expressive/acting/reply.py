"""One-turn pragmatic cues. No waveform, speaker, pitch or respiratory state crosses roles."""
from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
import re

from .discourse import Cue
from .script import Event, Line

_WH = re.compile("什么时候|几点钟|几时|几点|哪一天|哪天|哪里|哪儿|什么地方|怎么处理|怎么办|干什么|做什么|怎么样|哪个|什么|多少|谁")
_SHORT = re.compile("^(嗯+|哦|噢|好啊?|行啊?|对啊?|是啊?|是的|听见了|听到了|知道了|我知道了|没错|好吧|真的啊?|真的吗|啊|我在|我也听到了|我也是|可以|没事|没事的)$")
_READY = ("嗯","好","对","是","可以","行","没错","我在","知道了")
_FLIP = str.maketrans("我你", "你我")
_HEAD_FIRST = {
    "那边","这边","那里","这里","关上","打开","放下","拿起","拿走","带走","过来","过去",
    "出来","出去","回来","回去","下来","下去","上去","上来","说完","做完","听完","看完",
    "坐下","停下","留下","站住","记住","走开","放宽","一起","慢点","快点","一点","一下",
    "前面","后面","左边","右边","上面","下面","外面","里面","不能","不要","还没","没有",
}
_WEAK_NEW = set("我你他她它这那在把被跟和从对向给的得地了着过吗呢呀啊吧")


@dataclass(frozen=True)
class Prompt:
    """Audible content and a coarse conversational act at the last speaker change."""
    text: str = ""
    edge: str = ""
    act: str = ""
    padded: bool = False


@dataclass(frozen=True)
class Reply:
    kind: str = ""
    mix: tuple[tuple[str,float], ...] = ()
    cue: Cue = Cue()
    gap_ms: int = 230


def heard(performance):
    """Summarize the end of a turn. A final nonverbal act can be an utterance."""
    p = performance
    end = len(p.ctrl.voiced)
    padded = bool(p.events and p.events[-1].kind=="pause" and p.events[-1].end_fr==end
                  and not p.events[-1].automatic)
    last = p.deliveries[-1] if p.deliveries else None
    floor = last.offset+last.motion.spans[-1].end_fr if last else 0
    event = next((e.kind for e in reversed(p.events)
                  if not e.automatic and e.start_fr>=floor and e.kind!="pause"),"")
    act = {"laugh":"joy","chuckle":"joy","sob":"hurt","whimper":"hurt",
           "catch":"hurt","sigh":"hurt","gasp":"alert"}.get(event,"")
    if event or not last:
        return Prompt(act=act,padded=padded)
    line = last.line
    text = "".join(m.char for m in line.marks)[-42:]
    edge = line.breaks[-1]
    b = last.motion.beats[-1]
    if (re.search("别怕|别担心|没事了|放心|已经安全|不用害怕|虚惊|是只猫",text)
            or b.weight("relief")>.46):
        act = "safe"
    elif (re.search("别出声|听见|听到|有动静|有人在|别惊动|小声点|脚步声|快躲",text)
          and not re.search("听到.{0,4}(歌|音乐|消息)|听见.{0,4}(歌|音乐|笑话)",text)
          or b.weight("tense","fearful","hush","whisper")>.45):
        act = "alert"
    elif (re.search("能陪|陪陪我|别走|很难受|好想你|别丢下|我没事.*真的|对不起",text)
          or b.weight("restrained","sad","choked","cry","aggrieved")>.37):
        act = "hurt"
    elif b.weight("happy","excited","playful","smile")>.45 and "？" not in edge:
        act = "joy"
    elif b.weight("angry","suppressed","shout")>.43:
        act = "conflict"
    elif "？" in edge:
        act = "question"
    elif "…" in edge or "—" in edge:
        act = "incomplete"
    else:
        act = "tell"
    return Prompt(text,edge,act,padded)


def _span_head(answer, a, b, prefer_last=False):
    span = answer[a:b]
    if b - a <= 1:
        return a
    if span in _HEAD_FIRST or (b - a >= 2 and answer[b - 2:b] in _HEAD_FIRST and b - a == 2):
        return a
    if prefer_last:
        if answer[b - 1] in "上下来去完起掉里边儿着呢了吗呀啊吧":
            return b - 2
        return b - 1
    return a


def _match_known(ref, answer, prefix_len=0, suffix_len=0):
    known = set()
    for match in SequenceMatcher(None, ref, answer, autojunk=False).get_matching_blocks():
        anchor = (
            (match.a == 0 and match.b == 0 and prefix_len >= 1)
            or (match.a == prefix_len and match.b == len(answer) - 1 and suffix_len == 1)
            or (match.size == 1 and ref[match.a] in "把在等去来给跟被让"
                and match.a == prefix_len - 1 and match.b > 0)
        )
        if match.size >= 2 or (match.size == 1 and anchor):
            known.update(range(match.b, match.b + match.size))
    return known


def _answer_focus(q,s):
    """Find the new constituent between repeated words in an echo answer.

    Supports both same-pronoun tests (我->我) and speaker-perspective swaps (我<->你).
    Require literal shared frame evidence; otherwise return an empty Cue.
    """
    wh = _WH.search(q)
    if not wh:
        return Cue()
    answer = s.rstrip("了呀啊呢的吧")
    if not answer:
        return Cue()
    best = None
    for variant in (q, q.translate(_FLIP)):
        m = _WH.search(variant)
        if not m:
            continue
        prefix, suffix = variant[:m.start()], variant[m.end():].rstrip("呢啊呀吗")
        known = _match_known(prefix + suffix, answer, len(prefix), len(suffix))
        # Also allow matching when the question has a modal like 该/要/能 omitted in the answer.
        stripped_pre = re.sub("[该要能会可]", "", prefix)
        if stripped_pre != prefix:
            k2 = _match_known(stripped_pre + suffix, answer, len(stripped_pre), len(suffix))
            if len(k2) > len(known):
                known = k2
        new = [i for i in range(len(answer)) if i not in known]
        if len(known) >= 2 and 1 <= len(new) <= 6 and new[-1] - new[0] + 1 == len(new):
            score = (len(known), -len(new))
            if best is None or score > best[0]:
                best = (score, new, m[0])
    if best is None:
        return Cue()
    _, new, wh_word = best
    a, b = new[0], new[-1] + 1
    prefer_last = wh_word in ("谁", "哪个", "什么", "哪里", "哪儿", "什么地方")
    at = _span_head(answer, a, b, prefer_last=prefer_last)
    return Cue(at, "answer", .65)


def _given_new_focus(prompt_text, s):
    """De-accent given material from the previous turn and focus the new constituent."""
    if not prompt_text or len(s) < 3:
        return Cue()
    answer = s.rstrip("了呀啊呢的吧吗")
    if len(answer) < 3:
        return Cue()
    best = None
    for variant in (prompt_text, prompt_text.translate(_FLIP)):
        ref = variant.rstrip("了呀啊呢的吧吗？！。")
        known = set()
        content_hits = 0
        for match in SequenceMatcher(None, ref, answer, autojunk=False).get_matching_blocks():
            if match.size >= 2:
                known.update(range(match.b, match.b + match.size))
                content_hits += sum(1 for k in range(match.b, match.b + match.size) if answer[k] not in _WEAK_NEW)
            elif match.size == 1 and answer[match.b] not in _WEAK_NEW and match.b > 0:
                known.add(match.b)
                content_hits += 1
        # Recognize leading perspective-matched subject pronoun only if backed by a content hit.
        if content_hits >= 1 and ref and answer[0] in ref[:4] and answer[0] in "我你他她它这那":
            known.add(0)
        if len(known) < 2 or content_hits < 1:
            continue
        new = [i for i in range(len(answer)) if i not in known]
        # Drop leading function/pronoun words from the candidate new span when followed by real content.
        core = [i for i in new if answer[i] not in _WEAK_NEW]
        if not core:
            continue
        # Require a reasonably compact new region (not an unrelated sentence).
        if core[-1] - core[0] + 1 > 4:
            continue
        cand_a, cand_b = core[0], core[-1] + 1
        score = (content_hits, len(known), -(cand_b - cand_a))
        if best is None or score > best[0]:
            best = (score, cand_a, cand_b)
    if best is None:
        return Cue()
    _, a, b = best
    at = _span_head(answer, a, b, prefer_last=False)
    return Cue(at, "info", .62)


def respond(prompt: Prompt,parts):
    """Infer only the first response, without overriding a scripted voice or event."""
    first = next((x for x in parts if isinstance(x,Line)),None)
    if first is None or not prompt.act:
        return Reply(gap_ms=180)
    length = next((i+1 for i,c in enumerate(first.breaks) if c),len(first.marks))
    s = "".join(m.char for m in first.marks[:length])
    if any(isinstance(x,Event) and x.kind!="pause" for x in parts[:parts.index(first)]):
        return Reply("event",gap_ms=165)
    cue = Cue()
    if "？" in prompt.edge:
        cue = _answer_focus(prompt.text, s)
    if cue.index < 0 and prompt.text:
        cue = _given_new_focus(prompt.text, s)
    d0 = first.marks[0].direction
    if d0.styles or d0.action:
        keep_cue = Cue() if d0.styles == ("neutral",) else cue
        return Reply("directed", (), keep_cue, gap_ms=210)
    short = bool(_SHORT.fullmatch(s))
    surprise = "？" in first.breaks[length-1] and s in ("真的","真的吗","啊","是吗","什么")
    if prompt.act=="alert":
        if re.match("^(原来|是只|没事了|还好|不用怕|别怕|吓死|没什么)",s):
            return Reply("relieve",(("relief",.73),("gentle",.16)),gap_ms=340)
        if short or s.startswith(("我也","别动","小声","快看","好像","没听","外面")):
            return Reply("listen",(("tense",.47),("hush",.51)),gap_ms=365)
    if prompt.act=="hurt" and (short or s.startswith(("我在","我会","还有我","不走","我不走","我陪","别怕","我懂"))):
        return Reply("reassure",(("gentle",.81),("sad",.10)),gap_ms=415)
    if prompt.act=="safe" and (short or s.startswith(("还好","太好","那就","吓死"))):
        return Reply("release",(("relief",.79),("smile",.13)),gap_ms=245)
    if prompt.act=="joy":
        if surprise:
            return Reply("share_surprise",(("happy",.46),("surprised",.55)),gap_ms=120)
        if short or s.startswith(("太好","我就知道","恭喜","好棒","我也")):
            return Reply("share_joy",(("happy",.59),("smile",.32)),gap_ms=135)
    if prompt.act=="conflict" and (short or s.startswith(("我没","对不起","别生气"))):
        return Reply("hesitate",(("hesitant",.46),("tense",.29)),gap_ms=465)
    if "？" in prompt.edge:
        if short and s in _READY and "…" not in first.breaks[length-1] and "？" not in first.breaks[length-1]:
            return Reply("affirm",(("serious",.31),("gentle",.18)),gap_ms=145)
        if cue.index>=0:
            return Reply("answer",(),cue,195)
        if s.startswith(("我想想","可能","那个","不太","让我想","我不知")) or "…" in first.breaks[length-1]:
            return Reply("consider",(("thinking",.61),("hesitant",.17)),gap_ms=440)
    if prompt.act in ("tell","incomplete") and short and s in _READY and not surprise:
        return Reply("acknowledge",(("gentle",.36),("serious",.12)),gap_ms=180)
    if cue.index >= 0:
        return Reply("follow", (), cue, 200)
    return Reply("independent")
