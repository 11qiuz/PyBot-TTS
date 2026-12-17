"""Short conversational responses allow larger gestures than lexical syllables."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Reaction:
    strength: float
    ms: int
    # Knots at opening, early nucleus, sustained pressure, release and loss of voice.
    pitch: tuple
    db: tuple
    press: tuple
    leak: tuple
    jaw: tuple
    whisper_tail: float = 0.


def reaction(s,b):
    """Only act on isolated interjections, never on a name or a sentence-final particle."""
    if not (b.head and b.tail and b.mix and s.hanzi in "啊哦噢咦唉哎呀嗯呃哇哈欸哼"):
        return None
    if b.weight("whisper") or b.truncate:
        return None
    options = {
        "startle":b.weight("surprised"),
        "fear":b.weight("fearful","tense"),
        "relax":b.weight("relief"),
        "tired":b.weight("resigned","tired","sad","sleepy","lazy"),
        "search":b.weight("thinking","hesitant","unfinished","repair"),
        "open":b.weight("playful","excited","happy","smile","stifle"),
        "command":b.weight("angry","shout","suppressed"),
        "confirm":b.weight("serious","gentle"),
        "ache":b.weight("restrained","choked","cry","aggrieved"),
        "scoff":b.weight("disgust"),
    }
    kind = max(options,key=options.get)
    f = min(1.,options[kind]*1.33)
    if f<.31:
        return None
    question = "？" in b.edge
    if s.hanzi in "嗯哼" and not question:
        # Listening is often a short, closed acknowledgment. Keep the higher,
        # longer alarm trajectory for an open-mouth startle.
        if kind=="fear" and b.weight("hush")>.18:
            return Reaction(min(1.,f+.31),212,(-2.38,-.58,.85,.38,-.23),
                (-7.2,-1.6,-.82,-2.76,-6.64),(.15,.33,.12,-.08,-.19),
                (.65,.33,.28,.46,.63),(-.38,-.44,-.58,-.67,-.70))
        if kind=="open":
            return Reaction(f,278,(-1.08,1.28,4.36,3.89,2.41),
                (-3.66,.76,.97,-1.22,-4.53),(.02,.36,.31,.12,-.08),
                (.23,.14,.06,.17,.30),(-.43,-.33,-.26,-.40,-.52))
        if kind=="confirm" and b.weight("serious")>.18:
            f = min(1.,f+.42)
        if kind=="scoff":
            # Crisp disgusted/dismissive nasal scoff ("哼!"): quick tight onset -> downward drop -> breathy nose release.
            return Reaction(min(1.,f+.22),195,(1.35,2.10,.15,-2.65,-4.40),
                (-1.2,1.65,.65,-2.45,-7.6),(.38,.62,.42,-.10,-.32),
                (.16,.22,.46,.78,.96),(-.36,-.44,-.52,-.58,-.62),.24)
    if kind=="scoff":
        return Reaction(f,220,(.95,1.65,-.35,-2.85,-4.35),
            (-1.8,1.15,.25,-2.85,-7.4),(.32,.52,.34,-.12,-.30),
            (.20,.26,.48,.76,.94),(-.32,-.40,-.48,-.54,-.58),.20)
    if kind=="confirm":
        gentle = b.weight("gentle")>b.weight("serious")
        return Reaction(f,375 if gentle else 218,
            (-1.86,-.91,-.35,-1.74,-3.42) if gentle else (-.87,1.17,1.52,-.45,-2.04),
            (-3.31,-.55,.15,-1.1,-4.24),(-.07,.17,.11,-.07,-.25),
            (.2,.16,.12,.27,.53),(-.2,-.33,-.25,-.43,-.58))
    if kind=="startle":
        return Reaction(f,235,(-.6,4.2,7.5,8.3,7.6) if question else (1.1,6.1,7.4,6.3,4.5),
            (-10.,.2,1.1,-1.6,-10.),(.1,.4,.54,.22,-.09),
            (.82,.31,.19,.34,.76),(.06,.58,.94,.85,.52))
    if kind=="fear":
        return Reaction(f,392,(1.35,6.85,7.63,6.26,4.6),
            (-9.,.57,.24,-.83,-8.1),(.14,.45,.63,.44,-.05),
            (.7,.29,.28,.45,.83),(.05,.62,.84,.79,.29))
    if kind=="relax":
        return Reaction(f,502,(1.13,3.62,1.36,-2.97,-6.03),
            (-1.67,.15,-.15,-3.29,-8.),(.18,.02,-.21,-.4,-.58),
            (.54,.24,.41,.79,1.12),(.21,.78,.94,.51,.15),.18)
    if kind=="tired":
        return Reaction(f,514,(-.49,.61,-.86,-4.58,-7.04),
            (-4.,.14,-1.,-3.18,-7.4),(-.05,.02,-.16,-.42,-.51),
            (.32,.28,.44,.66,1.01),(.24,.78,.75,.11,-.11),.13)
    if kind=="search":
        return Reaction(f,480 if s.hanzi in "嗯呃" else 396,
            (-3.64,-1.78,-1.83,-.42,1.17) if question else (-2.58,-.95,-1.94,-2.1,-2.32),
            (-3.15,-.13,.74,-.29,-3.16),(-.04,-.22,-.09,.11,.15),
            (.18,.12,.09,.17,.32),(-.28,-.19,-.28,-.43,-.6))
    if kind=="open":
        return Reaction(f,342,(1.24,4.66,6.05,4.85,1.45),
            (-2.04,.7,1.4,-1.,-5.45),(.18,.33,.47,.31,.16),
            (.41,.20,.08,.27,.68),(.35,.81,.98,.92,.41))
    if kind=="command":
        return Reaction(f,366,(4.,7.44,6.14,3.2,1.07),
            (-.52,1.7,1.2,-1.,-5.4),(.7,1.,.86,.72,.37),
            (.24,.04,.06,.11,.37),(.47,1.,.92,.86,.43))
    return Reaction(f,507,(1.7,4.41,6.03,4.98,2.33),
        (-5.,-.83,.64,-1.95,-6.22),(.12,.22,.34,.29,.06),
        (.52,.18,.27,.34,.83),(-.11,.46,.64,.38,-.14))


_KNOTS = (0.,.17,.49,.76,1.)
_PAIRS = frozenset(("哎呀","哎哟","天哪","哇塞","哦哟","喔哟","啊呀","咦呀"))


def realize_reactions(motion,st):
    spans,beats = motion.spans,motion.beats
    n_syl = len(spans)
    for i,(s,b) in enumerate(zip(spans,beats)):
        r = reaction(s,b)
        if r is not None:
            sl = slice(s.split_fr,s.end_fr)
            u = np.linspace(0.,1.,s.end_fr-s.split_fr)
            w = r.strength
            def curve(y):
                return np.interp(u,_KNOTS,y)
            local = st[sl]+motion.pitch_st[sl]
            keep = .41 if b.target.sob else .21
            local -= np.median(local)
            desired = curve(r.pitch) + keep*local
            motion.pitch_st[sl] += w*(desired-st[sl]-motion.pitch_st[sl])
            motion.level_db[sl] += w*curve(r.db)
            for name in ("press","leak","jaw"):
                track = getattr(motion,name)
                track[sl] += w*(curve(getattr(r,name))-track[sl])
            if r.whisper_tail and w>.57:
                motion.let_go[sl] = u>(1.-r.whisper_tail*w)
            continue
        # Cohesive 2-character conversational exclamations ("哎呀", "天哪", "哎哟", etc.):
        # bind the opening exclamation and its trailing particle into one natural gesture.
        if (i+1<n_syl and b.head and beats[i+1].tail and not b.tail and b.mix
                and not b.weight("whisper") and not b.truncate
                and spans[i+1].start_fr==s.end_fr
                and s.hanzi+spans[i+1].hanzi in _PAIRS):
            s2,b2 = spans[i+1],beats[i+1]
            sl1 = slice(s.split_fr,s.end_fr)
            sl2 = slice(s2.split_fr,s2.end_fr)
            u1 = np.linspace(0.,1.,max(1,s.end_fr-s.split_fr))
            u2 = np.linspace(0.,1.,max(1,s2.end_fr-s2.split_fr))
            shock = b.weight("surprised","fearful","tense")
            warm = b.weight("happy","playful","smile","excited","gentle","relief")
            w = min(1.,max(shock,warm)*1.15)
            if w < .28:
                continue
            # Lower-pitched speakers require a moderated upward excursion so exclamations stay chesty, not strained.
            low_v = float(np.clip((190. - motion.reference_hz) / 70., 0., 1.))
            up_scale = 1. - .34 * low_v
            if shock >= warm:
                # Startled open lift on first char ("天") cascading smoothly into falling breathy particle ("哪").
                motion.pitch_st[sl1] += w*up_scale*(1.35*np.sin(np.pi*u1)**.8 + .65*u1)
                motion.level_db[sl1] += w*(1.15*np.sin(np.pi*u1))
                motion.jaw[sl1] += w*.28*np.sin(np.pi*u1)
                motion.pitch_st[sl2] += w*(.45*up_scale - 2.45*u2**1.25)
                motion.level_db[sl2] += w*(.35 - 3.6*u2**1.5)
                motion.leak[sl2] += w*.32*u2**1.2
            else:
                # Warm playful/happy scoop ("哎~呀"): connected rise across seam into relaxed smiling fall.
                motion.pitch_st[sl1] += w*(-.55 + 1.45*up_scale*u1**1.1)
                motion.level_db[sl1] += w*(.45 + .85*u1)
                motion.smile[sl1] += w*.22
                motion.pitch_st[sl2] += w*(.85*up_scale - 2.30*u2**1.35)
                motion.level_db[sl2] += w*(.65 - 2.85*u2**1.55)
                motion.leak[sl2] += w*.18*u2**1.3
                motion.smile[sl2] += w*.25
