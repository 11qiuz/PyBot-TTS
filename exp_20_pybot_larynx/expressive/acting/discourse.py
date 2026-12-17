"""Mandarin information focus and conversational repairs without lexical audio templates."""
from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
import re


@dataclass(frozen=True)
class Cue:
    index: int = -1
    action: str = ""
    strength: float = 0.
    correct: bool = False
    searching: bool = False


_CORR_MARKERS = ("不对","不","不是","说错了","我的意思是","我是说","等一下","更正一下")
_POLARITY_NEG = re.compile("不是|没说|不要|别拿|别用|别")
_POLARITY_POS = re.compile("而是|只是说|只是|是|要|得|换|用|拿|选|先")
_WEAK_DIFF = set("的得地了着过吗呢呀啊吧在把被跟和从对向给")


def _diff_focus(other, s, *, strip_prefix=0):
    """Find the contrasting or corrected span in s relative to a parallel clause."""
    if not other or len(s) <= strip_prefix:
        return -1
    target = s[strip_prefix:]
    known = set()
    for m in SequenceMatcher(None, other, target, autojunk=False).get_matching_blocks():
        edge = (m.b == 0 and m.a <= 2) or (m.a == 0 and m.b <= 2) or (
            m.a + m.size == len(other) and m.b + m.size == len(target))
        if m.size >= 2 or (m.size == 1 and edge):
            known.update(range(m.b, m.b + m.size))
    if len(known) < 2:
        return -1
    new = [i for i in range(len(target)) if i not in known]
    if not new:
        return -1
    # Prefer non-function new syllables if available; otherwise keep the first new syllable
    # (e.g. contrastive pronoun 我 vs 他 in 别告诉他，先告诉我).
    core = [i for i in new if target[i] not in _WEAK_DIFF]
    pick = core if core else new
    if len(pick) > 4:
        return -1
    return strip_prefix + pick[0]


def _strip_polarity(text):
    m = re.match("^(?:我|你|他|她|这|那)?(?:不是|没说|不要|别拿|别用|而是|只是说|只是|是|要|先)?(?:在)?", text)
    return m.end() if m else 0


def cue_for(s,edge,before,following):
    """Return a semantic nucleus relative to one spoken clause."""
    previous = before[-9:]
    if not s:
        return Cue()
    correct = previous.endswith(_CORR_MARKERS) and (
        s.startswith(("是","应该","我")) or previous.endswith(("我是说","不对","说错了","不是"))
    )
    searching = (s in _CORR_MARKERS and bool(following)) or bool(
        re.match("^(那个|嗯|这个嘛|让我想|我想想|怎么说|呃)",s))
    if correct:
        # Strip the correction marker from the end of `before` to recover the prior clause.
        prior = before
        for tok in sorted(_CORR_MARKERS, key=len, reverse=True):
            if prior.endswith(tok):
                prior = prior[:-len(tok)]
                break
        prefix = re.match("^(?:我说的|我想说的|我说|应该是|应当是|是|应该|在)?",s)[0]
        diff_idx = _diff_focus(prior[-16:], s, strip_prefix=len(prefix))
        if diff_idx >= 0:
            return Cue(diff_idx,"correction",.58,True)
        if len(prefix)<len(s):
            return Cue(len(prefix),"correction",.55,True)
    contrast_lead = bool(
        (s.startswith(("不是","不要","别拿","别用","选","要","拿")) and
         following.startswith(("是","而是","要","得","换","用","拿","选")))
        or (_POLARITY_NEG.search(s[:5]) and following and _POLARITY_POS.search(following[:6]))
    )
    contrast_follow = bool(
        (previous.startswith(("不是","不要","别拿","别用","选","要","拿")) and
         s.startswith(("是","而是","要","得","换","用","拿","选")))
        or (before and _POLARITY_NEG.search(before[-12:]) and _POLARITY_POS.search(s[:6]))
    )
    if contrast_lead or contrast_follow:
        other = following[:16] if contrast_lead else before[-16:]
        p_end = _strip_polarity(s)
        diff_idx = _diff_focus(other, s, strip_prefix=p_end)
        if diff_idx >= 0:
            return Cue(diff_idx,"contrast",.58,contrast_follow)
        # If there's a clear contrastive introducer like 我只是说 / 而是 / 不是, focus what follows.
        intro = re.match("^(?:[我你他她]?)(?:不是在|不是|没说|不要|别拿|别用|而是|只是说|只是|是在|是|要|拿|用|选|换)", s)
        if intro and intro.end() < len(s):
            return Cue(intro.end(),"contrast",.55,contrast_follow)
        marker = re.search("这|那|左|右|上|下|前|后|早|晚|红|蓝|大|小|新|旧|一|二|三|四",s)
        if marker:
            return Cue(marker.start(),"contrast",.58,s.startswith(("而是","是")))
    if "？" in edge:
        m = re.search("为什么|怎么|哪里|哪儿|哪个|几时|几点|多少|什么时候|什么|谁|哪|几",s)
        if m:
            return Cue(m.start()+(1 if m[0]=="为什么" else 0),"ask",.35)
        m = re.search("听(?:得|不)?(?:见|到)|看(?:得|不)?(?:见|到)|能不能|要不要|可不可以|还记得|真的",s)
        if m:
            return Cue(m.start(),"verify",.34)
    if searching:
        return Cue(0,"search",.12,False,True)
    if s.startswith(("够了","住手","放开","停下","走开","别动","安静","小心","快跑","嘘")):
        return Cue(0,"command",.36)
    if s.startswith(("其实","原来","幸好","还好","终于","看来","总算")) and len(s)>3:
        # A discovery normally accents the content after the discourse marker.
        i = len(s)-1
        while i>2 and s[i] in "了吗呀啊的呢吧啦着":
            i -= 1
        return Cue(i,"discovery",.21)
    return Cue()
