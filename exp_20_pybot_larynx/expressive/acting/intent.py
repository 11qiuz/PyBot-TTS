"""Intent, short emotional memory and the syllable-level performance score."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
import re

import numpy as np

from .actions import BACKGROUND, Point, choose, inflect
from .base import NeutralLine
from .script import Line
from .phrasing import PhraseShape, phrase_shape
from .rhythm import organize, realize_beat
from .discourse import Cue, cue_for
from .reply import Reply


@dataclass(frozen=True)
class ActorState:
    """An immutable, caller-owned state. Pass it to the next turn of this actor only."""
    residual: tuple[tuple[str,float], ...] = ()
    air: float = 1.
    after: str = ""
    step: int = 0

    def __post_init__(self):
        if not 0.<=self.air<=1. or type(self.step) is not int or self.step<0:
            raise ValueError("Invalid breath budget or step")
        if (not isinstance(self.residual,tuple)
                or any(k not in TARGETS or not 0.<=v<=3. for k,v in self.residual)):
            raise ValueError("Invalid emotional memory")


@dataclass(frozen=True)
class Target:
    # A register target relative to the speaker, a speech rate and a breath budget.
    pitch: float = 0.
    level: float = 0.
    rate: float = 0.       # positive shortens the vowel
    hold: float = 0.       # pause elasticity
    # Independent gestures allow e.g. tight phonation and leaking air at different stages.
    press: float = 0.
    leak: float = 0.
    smile: float = 0.
    jaw: float = 0.
    shake: float = 0.
    sob: float = 0.
    hush: float = 0.
    whisper: float = 0.
    accent: float = 0.
    slope: float = 0.      # pitch movement over a phrase
    delay: float = 0.
    laugh: float = 0.
    rough: float = 0.


# Targets describe different actions. They are not sent directly to the vocoder.
TARGETS = {
    "neutral": Target(),
    "soft": Target(-.56,-5.43,-.039,.11,-.37,.135,.03,-.12,accent=.56,slope=-.39),
    "loud": Target(2.12,5.06,-.012,.05,.61,.026,.06,.56,accent=1.08,slope=-.62,rough=.16),
    "happy": Target(2.47,1.42,.049,-.08, .14,.09,1.,.39,accent=1.21,slope=.76,laugh=.17),
    "smile": Target(.85,.28,.025,-.04, .04,.14,.95,.12,accent=.78,laugh=.21),
    "playful": Target(1.86,.65,.06,-.08, .08,.10,.88,.23,accent=1.23,slope=1.15,laugh=.23),
    "stifle": Target(.85,-1.15,-.020,.16, .16,.28,.92,-.08,shake=.18,accent=.72,laugh=.72),
    "excited": Target(3.65,2.44,.14,-.23, .48,.04,.65,.63,accent=1.43,slope=1.52),
    "angry": Target(1.45,3.55,.065,-.15, .86,0.,-.18,.52,accent=1.57,slope=-2.18,rough=.34),
    "shout": Target(2.35,4.24,.02,-.23, 1.,0.,-.14,1.,accent=1.62,slope=-1.66,rough=.34),
    "suppressed": Target(-1.64,-1.18,-.085,.10, .65,.09,-.22,-.22,
                         shake=.12,accent=.83,slope=-.78,rough=.36),
    "serious": Target(-1.11,.36,-.05,.12, .35,.025,-.09,-.18,accent=.58,slope=-.65),
    "surprised": Target(3.07,1.67,-.035,.05, .18,.17,.08,.67,accent=1.28,slope=-1.64),
    "tense": Target(1.76,-.82,.066,.22, .27,.30,0.,-.19,shake=.76,accent=.95,slope=1.18),
    "fearful": Target(1.50,-1.81,.055,.37, .12,.56,0.,-.15,shake=1.28,accent=1.25,slope=1.15),
    "trembling": Target(1.27,-1.48,-.05,.27, .08,.41,0.,-.12,shake=1.51,accent=.7),
    "sad": Target(-1.86,-2.09,-.154,.38,-.31,.32,-.24,-.23,
                  shake=.29,accent=.64,slope=-2.02,rough=.27),
    "aggrieved": Target(1.55,-1.26,-.185,.27,-.04,.24,-.29,-.08,
                         shake=.26,accent=.81,slope=-.85),
    "disgust": Target(-1.12,-.48,-.04,.15,.27,.055,-.57,-.35,
                      accent=.57,slope=-.92,rough=.32),
    "restrained": Target(.95,-2.18,-.163,.69,.24,.38,-.22,-.20,
                         shake=.72,sob=.95,accent=.93,slope=-1.54,rough=.28),
    "choked": Target(1.15,-1.45,-.178,.59,.20,.42,-.29,-.10,
                      shake=.78,sob=1.05,accent=1.,slope=-1.51,rough=.30),
    "cry": Target(1.45,-.85,-.220,.55,.04,.54,-.22,.22,
                  shake=.85,sob=1.08,accent=1.11,slope=-2.43),
    "gentle": Target(-.63,-1.40,-.073,.15,-.25,.30,.21,.10,accent=.55,slope=-.53),
    "low": Target(-2.40,-3.70,-.085,.18,.15,.20,-.07,-.39,accent=.54,slope=-.52,rough=.35),
    "hush": Target(-1.23,-5.25,-.073,.24,-.36,.56,0.,-.24,hush=.93,accent=.54,slope=-.60),
    "airy": Target(-.32,-3.60,-.05,.14,-.52,.98,0.,.05,hush=.27,accent=.48),
    "whisper": Target(0.,-7.,-.11,.28,-.60,1.,0.,-.06,hush=.90,whisper=1.,accent=.68),
    "relief": Target(-.57,-1.54,-.04,.22,-.32,.40,.30,.24,accent=.71,slope=-1.46),
    "resigned": Target(-1.34,-1.84,-.105,.31,-.11,.33,-.12,-.08,accent=.58,slope=-2.15,rough=.21),
    "tired": Target(-2.05,-3.15,-.19,.38,-.28,.52,-.15,-.26,accent=.34,slope=-2.25,rough=.38),
    "sleepy": Target(-2.12,-3.54,-.245,.36,-.27,.49,0.,.33,accent=.26,slope=-1.4,rough=.30),
    "lazy": Target(-1.08,-1.84,-.183,.17,-.14,.22,.08,-.32,accent=.63,slope=-1.,rough=.17),
    "hesitant": Target(-.19,-.83,-.057,.48,-.10,.21,0.,-.07,shake=.14,accent=.57,delay=.88),
    "thinking": Target(-.84,-1.2,-.10,.47,-.07,.21,0.,-.07,accent=.48,delay=.76),
    "unfinished": Target(-.16,-1.47,-.04,.43,-.09,.35,0.,-.06,accent=.58,delay=.46,slope=-1.56),
    "stutter": Target(.49,-.94,.025,.05,.18,.18,0.,-.12,shake=.35,accent=.58,delay=.3),
    "repair": Target(.31,.24,.01,.12,.15,.08,accent=.98,delay=.27),
}

@dataclass(frozen=True)
class Beat:
    mix: tuple[tuple[str,float], ...]
    target: Target
    accent: float          # prominence of this syllable
    focus: float           # explicit emphasis
    post: float            # post-focus reduction
    phase: float           # local phrase clock 0..1
    head: bool
    tail: bool
    edge: str
    restart: bool
    truncate: bool
    shock: float           # rapid pressure attack
    pace: float
    pause_ms: float
    breath: bool
    air: float
    shape: PhraseShape
    action: Point = Point()

    def weight(self, *styles):
        return sum(v for k,v in self.mix if k in styles)


def _blend(a,b,fraction):
    return {k:(1-fraction)*a.get(k,0.) + fraction*b.get(k,0.)
            for k in sorted(a.keys() | b.keys())}


def _target(mix):
    return Target(**{k:sum(getattr(TARGETS[name],k)*v for name,v in mix.items())
                     for k in Target.__dataclass_fields__})


def _auto(s, edge, previous, after):
    """Conservative dialogue acts. A question alone does not imply surprise."""
    old = dict(previous)
    risk = sum(old.get(k,0.) for k in ("fearful","tense","hush"))
    if after in ("chuckle","laugh") or re.search("哈哈|笑死|逗你的|开玩笑",s):
        return {"smile":.74,"relief":.18}
    if after in ("sob","whimper","catch"):
        return {"restrained":.80}
    if after=="gasp":
        return {"surprised":.64,"tense":.23}
    if after in ("sigh","exhale"):
        return {"resigned":.58}
    if re.search("别怕|不用怕|别着急|放心吧|没关系|慢慢来|别哭|没事的|我陪你|晚安|别生气|别担心|不用害怕|别害怕",s):
        return {"gentle":.74}
    if re.search("原来|还好|幸好|总算|虚惊|终于放心|没事了|吓死我了",s) and (risk>.06 or "吓死我了" in s or "还好" in s):
        return {"relief":.82,"smile":.12}
    if re.search("救命|别过来|怎么办|糟糕|好害怕|发抖|好可怕|好恐怖",s):
        return {"fearful":.81}
    if re.search("小声|嘘|轻点|别出声|别告诉|悄悄|别让.+听见",s):
        return {"hush":.88}
    if re.search("你听|听见|听到|脚步声|外面好像|好像有|有动静|有人在|不对劲|谁在",s) and (
            "？" in edge or risk>.08 or re.search("动静|不对劲|脚步声",s)):
        return {"tense":.70, "hush":.18}
    if s.startswith(("等等","等一下")) and "…" in edge:
        return {"hush":.55,"tense":.32}
    if re.search("我没事|真的没事|没哭",s) and ("…" in edge or old.get("restrained",0)>.08):
        return {"restrained":.61,"hesitant":.19}
    if re.search("不是不开心|也不是不高兴|不是不喜欢",s):
        return {"hesitant":.43}
    if re.search("不开心|不高兴|开心不起来",s):
        return {"sad":.43,"hesitant":.16}
    if re.search("不生气|不难过|没生气|不害怕|不可怕|不紧张|不用担心|不伤心|不担心|没什么可怕",s):
        return {"gentle":.30}
    if re.search("好委屈|我委屈|冤枉我|怎么可以这样对我|我又没做错",s):
        return {"aggrieved":.77}
    if re.search("真恶心|好恶心|太恶心|真讨厌|好讨厌|受不了这个味|太难闻|太臭",s):
        return {"disgust":.74}
    if re.search("够了|闭嘴|受够|凭什么|怎么敢|气死|给我出去|别再说了|不可理喻",s):
        return {"angry":.88} if "！" in edge else {"suppressed":.72}
    if re.search("太好了|太棒|成功了|做到了|万岁|赢了|终于找到",s):
        return {"excited":.75,"happy":.2}
    if re.search("真好|高兴|开心|恭喜|真棒|喜欢|谢谢你|好消息",s):
        return {"happy":.67}
    if re.search("对不起|想你了|再见了|好难过|伤心|遗憾|难受|好想你",s):
        return {"sad":.65}
    if re.search("好困|睡着|累死|好累|没力气|撑不住",s):
        return {"tired":.72}
    if re.search("算了|没办法|随便吧|又是这样|唉",s):
        return {"resigned":.70}
    if re.search("没想到|竟然|居然|怎么会|真的吗|不会吧|天哪|^咦",s) or (
            "？" in edge and ("！" in edge or s in ("什么","真的","啊"))):
        return {"surprised":.67}
    if re.search("^(等等|不对|不|我是说|应该是|我的意思是|说错了)$",s):
        return {"repair":.62}
    if re.search("^(嗯|那个|呃|让我想想|怎么说|我想|这个嘛)",s) or "…" in edge:
        return {"hesitant":.5}
    if "～" in edge:
        return {"playful":.53}
    if "！" in edge:
        return {"excited":.37}
    return {}


def _accent(units,marks):
    """Choose a content word nucleus. Keep one primary beat and short anticipation."""
    n = len(units)
    focus = np.asarray([m.focus for m in marks])
    score = np.array([.32 if not u.get("is_func_word") else .02 for u in units])
    for i,u in enumerate(units):
        score[i] += .32*(u["tone"]!=5) + .17*u.get("is_word_final",True) + .3*(i+1)/n
        ch = marks[i].char
        score[i] += .25*(ch in "真太就别最又才再还要没不都") - .34*(u["tone"]==5)
        score[i] -= .4*(ch in "我你他她它这那您" and i<n-1 and n>2)
        score[i] += .23*(ch in "等听想找怕看走留叫问说爱恨记忘错放停懂")
        score[i] -= .31*(i>0 and i<n-1 and marks[i-1].char+ch in ("这里","那里","这个","那个","我们","你们","他们"))
        if i+1<n and ch+marks[i+1].char in ("听到","听见","看见","看到","找到","没事","好像","真的","害怕","吓死"):
            score[i] += .35
    if np.any(focus):
        a = np.flatnonzero(focus)
        head = int(a[-1])
        if len(a) >= 2:
            span = "".join(marks[k].char for k in a)
            if (span in ("那边","这边","那里","这里","不能","不要","别走","别碰","关上","打开","放下",
                         "一起","告诉","真的","过来","回来","慢点","快点","还没","没有")
                    or marks[a[-1]].char in "上下来去完起掉里边儿着呢了吗呀啊吧"):
                head = int(a[0])
        return np.where(focus>0, .80+.10*focus, .1), int(a[-1]), head
    nucleus = int(score.argmax())
    # A longer phrase can have an earlier counterbeat.
    distance = np.arange(n)-nucleus
    accent = np.exp(-.5*((distance+.14)/.82)**2)
    if nucleus>=5:
        early = np.argmax(score[:nucleus-3])
        accent += .62*np.exp(-.5*((np.arange(n)-early)/.93)**2)
    return np.clip(accent,0,1), -1, -1


def _phrases(line):
    start = 0
    for i,mark in enumerate(line.marks):
        if (line.breaks[i] or i+1==len(line.marks)
                or line.marks[i+1].group!=mark.group):
            yield start,i+1
            start = i+1


def _gap(punct, base, t, repeated):
    if repeated:
        return 105.
    if "—" in punct:
        return 185. + 70*t.delay
    if "…" in punct:
        return 343. + 195*t.delay + 275*t.sob + 37*t.hush
    if any(p in punct for p in "。！？；"):
        base = 245. if "？" in punct else 213. if "！" in punct else 280.
    return float(np.clip(base*(1+t.hold),0.,850.))


def plan_beats(line: Line, base: NeutralLine, state: ActorState, *,
               intensity: float, stability: float, seed: int, rhythm: bool=True, actions: bool=True,
               reply: Reply | None=None):
    """Schedule overlapping actions using independent direction and prosodic clocks."""
    count = len(line.marks)
    if len(base.spans)!=count or len(base.units)!=count:
        raise ValueError("One timing span and one unit are required for each Mandarin syllable")
    beats = []
    rng = np.random.default_rng(seed)
    memory = dict(state.residual)
    recent = state.after
    air = state.air
    text = "".join(m.char for m in line.marks)
    prev_mark = None
    for a,b in _phrases(line):
        sentence, edge = text[a:b],line.breaks[b-1]
        marks = line.marks[a:b]
        d = marks[0].direction
        explicit = bool(d.styles)
        region = (line.marks[a].group != prev_mark)
        if region and d.reset:
            memory.clear()
            recent = ""
        cue = cue_for(sentence,edge,text[:a],text[b:])
        response = reply.kind if a==0 and reply and not d.action else ""
        action = choose(marks,base.units[a:b],sentence,edge,text[:a],text[b:],response,
                        enabled=bool(actions and intensity*d.weight>0.))
        if explicit:
            styles = {k:1./len(d.styles) for k in d.styles if k!="neutral"}
        else:
            inference = sentence
            if sentence in ("啊","哎","噢","哦") and b<count and line.marks[b].group == marks[0].group:
                inference += text[b:b+6]
            styles = _auto(inference,edge,memory.items(),recent)
            if a==0 and reply and recent not in ("laugh","chuckle","sob","whimper","gasp","catch"):
                if reply.mix:
                    styles = dict(reply.mix)
                    if cue.searching and reply.kind not in ("consider","hesitate"):
                        cue = Cue()
            if not styles and cue.action in ("contrast","correction"):
                styles = {"repair":.51}
            elif not styles and cue.searching:
                styles = {"thinking":.48}
        if (a==0 and reply and recent not in ("laugh","chuckle","sob","whimper","gasp","catch")
                and 0<=reply.cue.index<len(marks) and d.styles!=("neutral",)):
            cue = reply.cue
        if action.kind and not explicit and (d.action or not styles):
            styles = dict(BACKGROUND[action.kind])
        # A previous gesture can leave a residue across a clause without a new instruction.
        if not styles and not explicit and memory:
            styles = {k:v*.58 for k,v in memory.items()}
            strength = 1.
        else:
            strength = intensity * d.weight
        if recent in ("chuckle","laugh") and styles and "neutral" not in d.styles:
            # Keep the laugh in the first few syllables even when an earlier tag
            # is still in force. The effect diminishes with syllable count.
            styles = _blend(styles,{"smile":.8,"stifle":.2},.40)
        if not styles and (d.swell or d.accel or d.rate):
            styles = {"serious":.28}
            strength = intensity * d.weight
        start = memory
        accents, last_focus, focus_head = _accent(base.units[a:b],marks)
        use_info = (rhythm and d.styles!=("neutral",) and last_focus<0
                    and cue.index>=0 and intensity>0.)
        selected = last_focus>=0 or (use_info and cue.action in ("answer","info","contrast","correction"))
        centre = focus_head if last_focus>=0 else cue.index if selected else action.index
        if action.kind and not selected:
            use_info = False
            accents *= .32
            accents[centre] = 1.
        if use_info:
            accents *= .42
            accents[cue.index] = 1.
            if cue.action in ("answer","info","contrast","correction"):
                last_focus = cue.index
        focus_end = last_focus
        if (use_info and last_focus>=0 and last_focus+1<b-a
                and not base.units[a+last_focus].get("is_word_final",False)
                and base.units[a+last_focus+1]["tone"]!=5):
            # Keep the companion syllable of a multi-character answer word inside the focus span.
            focus_end = last_focus+1
        story_flow = bool(rhythm and not explicit and not styles and d.styles!=("neutral",)
                          and b-a>=4 and intensity>0.)
        groups = organize(base.units[a:b],marks,accents,styles) if (rhythm and (styles or story_flow)) else None
        for j,i in enumerate(range(a,b)):
            m = line.marks[i]
            u = (j/(b-a-1)) if b-a>1 else .5
            clock = m.progress
            amount = strength
            if d.swell:
                amount *= .22 + .95*(clock if d.swell>0 else 1.-clock)
            desired = {k:float(v*amount) for k,v in styles.items()}
            if recent in ("chuckle","laugh") and desired and "whisper" not in desired:
                sustain = math.exp(-.42*j)
                desired = _blend(desired,{"smile":.66*amount,"stifle":.52*amount},.78*sustain)
            # A true whisper is a categorical source switch. Do not leave periodic
            # residue after the instruction, or spread whispering to the next line.
            if "whisper" in desired and intensity*d.weight>0:
                desired["whisper"] = max(.75,desired["whisper"])
            if d.transition:
                u0 = marks[0].prior_progress
                prev = u0*u0*(3.-2.*u0)
                alpha = (clock*clock*(3.-2.*clock)-prev)/max(1.e-10,1.-prev)
            elif d.burst or d.styles==("neutral",) or not start or "whisper" in desired or recent:
                alpha = 1.
            else:
                alpha = 1. - (.48 if region else .25)*math.exp(-1.25*j)
            mix = _blend(start,desired,alpha)
            mix = {k:v for k,v in mix.items() if v>.018}
            t = _target(mix)
            if d.transition and 0. < alpha < 1. and start:
                # Physiological channels need not evolve on one identical linear slider:
                # rising vocal-fold tension leads slightly, while breath release leads on de-escalation.
                t0, t1 = _target(start), _target(desired)
                a_press = alpha ** (.76 if t1.press > t0.press else 1.24)
                a_leak = alpha ** (.76 if (t1.leak > t0.leak and t1.press < t0.press) else 1.15)
                t = replace(
                    t,
                    press=(1. - a_press) * t0.press + a_press * t1.press,
                    leak=(1. - a_leak) * t0.leak + a_leak * t1.leak,
                )
            # A repeated pronoun across a long ellipsis can start a new clause.
            # Only a cut, a short isolated repetition or an explicit stutter clips.
            repeated = (i+1<count and m.char==line.marks[i+1].char
                        and (line.breaks[i] in ("—","、")
                             or (line.breaks[i] in ("…","，")
                                 and (b-a==1 or t.delay>.76 or "stutter" in mix))))
            restart = bool(i and (("—" in line.breaks[i-1]) or
                           (rhythm and j==0 and cue.correct and d.styles!=("neutral",)) or
                           (beats[-1].truncate and line.marks[i-1].char==m.char) or
                           (j==0 and sentence.startswith(("我是说","应该是","不对")))))
            head = (i==0 or bool(line.breaks[i-1]))
            tail = bool(line.breaks[i]) or i==count-1
            trunc = repeated or "—" in line.breaks[i] or (
                tail and "unfinished" in mix and "…" not in line.breaks[i])
            shock = float(d.burst)*math.exp(-4.6*clock) if mix else 0.
            shock += mix.get("surprised",0.) * math.exp(-1.35*j)
            shock += .55*mix.get("shout",0.) * math.exp(-.75*j)
            accent = float(accents[j])
            if groups is not None and last_focus<0:
                accent = groups[j].stress
            focus = .5*m.focus
            if use_info and cue.index==j:
                focus = min(.80,cue.strength*1.22*intensity*d.weight)
            upcoming = accents[j+1] if j+1<len(accents) else 0.
            shape = phrase_shape(mix,base.units[i],accent,upcoming,u,head,tail,line.breaks[i])
            if not mix and selected and d.styles!=("neutral",):
                in_answer_word = (focus_end>last_focus>=0 and last_focus<j<=focus_end)
                if in_answer_word:
                    # Carry focal prominence onto the companion syllable of a 2-char answer word.
                    shape = replace(shape,gain=shape.gain+1.15,register=shape.register+.85,
                                    lengthen=shape.lengthen+.075)
                elif not focus:
                    # Conversational figure-ground compression for untagged Q&A / given-info
                    # clauses: speed up and soften background words around the answer word.
                    u_i = base.units[i]
                    weak_bg = float(u_i["tone"]==5 or u_i.get("is_func_word",False)
                                    or m.char in "你我他她它这那把在跟被给的得了着过吗呢呀啊吧")
                    bg = (.65 + .35*weak_bg)*(1. if j<centre else .68)
                    shape = replace(shape,gain=shape.gain-1.80*bg,speed=shape.speed+.105*bg,
                                    register=shape.register-.62*bg)
            elif story_flow and not mix and groups is not None:
                # Natural conversational storytelling cadence on untagged mode="auto" prose
                # (explicit mode="neutral" stays bit-exact): reduce function words, lift
                # metrical heads, and add gentle pre-boundary phrasing elasticity.
                u_i = base.units[i]
                g = groups[j]
                weak = bool(u_i["tone"]==5 or u_i.get("is_func_word",False)
                            or m.char in "了着过的得地和跟在把被给又也很就都但而还只这那一个有里面")
                decl = .42*(.5-u) if (b-a>=6 and "？" not in edge) else 0.
                if weak and not tail:
                    shape = replace(shape,gain=shape.gain-1.85,speed=shape.speed+.120,
                                    register=shape.register-.50+decl,loss=shape.loss+.18)
                elif g.stress>.68:
                    lift = (g.stress-.64)*2.35
                    shape = replace(shape,gain=shape.gain+.72*lift,lengthen=shape.lengthen+.052*lift,
                                    register=shape.register+.52*lift+decl)
                elif decl:
                    shape = replace(shape,register=shape.register+decl)
                if g.boundary:
                    b_ext = .085 if b-a>=7 else .070
                    shape = replace(shape,lengthen=shape.lengthen+b_ext,loss=shape.loss+.26,
                                    register=shape.register-.26)
                if tail and b-a>=4:
                    if u_i["tone"]==5 or m.char in "了的呢吧吗呀啊":
                        shape = replace(shape,lengthen=shape.lengthen+.035,loss=shape.loss+.44,
                                        gain=shape.gain-1.15,register=shape.register-.45)
                    else:
                        shape = replace(shape,lengthen=shape.lengthen+.065,loss=shape.loss+.32,
                                        gain=shape.gain-.75)
            pace = t.rate + shape.speed + intensity*(.18*d.rate+.38*d.accel*(clock-.5))
            pace += .048*t.accent*(1.-accent)*float(base.units[i]["is_func_word"])
            added_gap = 0.
            if groups is not None:
                shape,pace,added_gap = realize_beat(mix,groups[j],u,shape,pace,last_focus>=0)
            point = Point()
            if action.kind:
                scale = action.strength*min(1.24,intensity*d.weight)
                if d.swell or d.transition:
                    scale *= min(1.,amount/max(strength,.001))*(alpha if d.transition else 1.)
                point = Point(action.kind,action.source,j-centre,scale,selected)
                shape,pace = inflect(shape,pace,point,tail,base.units[i]["tone"]==5)
                if not selected and j==centre:
                    accent = 1.
            if mix or story_flow:
                pace += float(rng.normal(0., (.028 if mix else .018)*(1.-stability)))
            gap = _gap(line.breaks[i],base.spans[i].pause_after_ms,t,repeated)
            if not line.breaks[i] and not (i+1<count and m.focus and line.marks[i+1].focus):
                gap = max(gap,added_gap)
            if t.delay>.38 and head and b-a>2 and not line.breaks[i] and m.char in "我嗯呃这那":
                gap = max(gap,135.*t.delay)
            # Air and inhalations are planned on the complete retimed utterance.
            post = 0. if focus_end<0 or j<=focus_end else math.exp(-.28*(j-focus_end-1))
            beats.append(Beat(tuple(sorted(mix.items())),t,accent,focus,post,
                              u,head,tail,line.breaks[i],restart,trunc,shock,
                              float(np.clip(pace,-.48,.46)),gap,False,air,shape,point))
            memory = {k:v for k,v in mix.items() if k!="whisper"}
        recent = ""
        prev_mark = marks[-1].group
    return beats, ActorState(tuple(sorted(memory.items())),air,"",state.step+1)
