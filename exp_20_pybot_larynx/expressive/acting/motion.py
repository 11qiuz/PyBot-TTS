"""Timing, phrase register and tone-preserving movement over a syllable clock."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np
from scipy.linalg import solveh_banded
from scipy.ndimage import gaussian_filter1d

from exp_20_pybot_larynx import HOP, SR
from exp_20_pybot_larynx.arbiter import OBSTRUENT_MANNERS, SyllableSpan, classify_onset_manner
from exp_20_pybot_larynx.larynx.synth import LarynxControl, retime

from .base import NeutralLine
from .intent import Beat
from .interjections import reaction, realize_reactions
from .gestures import carry_effort, protect_lexical_trend

# Centered, shrunk paired contrasts from Chang et al. (2023), S4, CC BY 4.0.
# https://doi.org/10.1371/journal.pone.0283635.s004
# Prepared by tools/expressive_research/mandarin_stats.py. Each row gives a
# register change in semitones and a change in log relative range for T1..T4.
_INTERACTIONS = {
    "angry": ((-.4331,.0264),(.5433,.0115),(.3112,.0268),(-.4214,-.0647)),
    "fearful": ((-.6415,.0398),(.3587,-.0048),(.6427,.0580),(-.3599,-.0930)),
    "happy": ((-.2084,.0367),(-.0989,.0256),(.3327,.0408),(-.0254,-.1030)),
    "cry": ((-.6580,.0126),(.2802,.0008),(.8010,.0636),(-.4232,-.0770)),
}


@dataclass
class Motion:
    """The retimed neutral track and independent control increments, one per 5 ms."""
    neutral: LarynxControl
    spans: list[SyllableSpan]
    beats: list[Beat]
    positions: np.ndarray
    active: np.ndarray
    pitch_st: np.ndarray
    level_db: np.ndarray
    press: np.ndarray
    leak: np.ndarray
    jaw: np.ndarray
    smile: np.ndarray
    shake: np.ndarray
    catch: np.ndarray
    whisper: np.ndarray
    rough: np.ndarray
    let_go: np.ndarray
    support: np.ndarray
    bands_db: np.ndarray
    projection: np.ndarray
    reference_hz: float


def _counts(s, beat, ctrl, log_duration=0.):
    # Avoid erasing short releases or turning a sibilant into a time-stretched hiss.
    on = s.split_fr - s.start_fr
    n = s.end_fr - s.split_fr
    mask = ctrl.voiced[s.split_fr:s.end_fr]
    stop = np.flatnonzero(mask)
    tail = n-1-stop[-1] if len(stop) else 0
    body = n - tail
    t = beat.target
    elastic = .30 if classify_onset_manner(s.onset) in OBSTRUENT_MANNERS else .72
    onset = round(on*math.exp(elastic*(-beat.pace+.04*t.press+.04*beat.focus)))
    onset = max(min(on,3),onset)
    # Prominence is mainly vowel length. Exhalation and restart affect different edges.
    delta = -.95*beat.pace + .18*beat.focus + .062*t.accent*(beat.accent-.32)
    delta += .24*float(beat.head)*t.delay + .20*float("…" in beat.edge)
    delta += .14*beat.weight("relief")*float(beat.head) + .08*t.sob*float(beat.tail)
    delta += .12*beat.weight("lazy","sleepy")*float(beat.tail)
    delta += beat.shape.lengthen + log_duration
    if beat.restart:
        delta += .045
    new_body = int(np.clip(round(body*math.exp(delta)), min(body,10), max(body,97)))
    response = reaction(s,beat)
    if s.hanzi=="嘘" and beat.head and beat.tail and beat.weight("hush","whisper","low")>.3:
        new_body = max(new_body,round(112+21*beat.focus)-onset-tail)
    if response:
        desired = np.clip(round(response.ms/5)-onset-tail,15,111)
        new_body = round(new_body+response.strength*(desired-new_body))
    if beat.truncate:
        # A false start should not sound like a complete, carefully repeated word.
        new_body = min(new_body, max(7, round(.42*body)),18)
        tail = 0
    return onset, new_body, int(tail)


def schedule(base, beats, counts):
    """Use independent onset, rime and pause maps. No interpolation across voiced boundaries."""
    pos, spans, active = [], [], []
    cursor = 0
    for i,(s,beat) in enumerate(zip(base.spans,beats)):
        on,body,tail = counts[i]
        if on:
            pos.append(np.linspace(s.start_fr,s.split_fr-1,on))
        edge = s.end_fr-tail-1
        if beat.truncate:
            edge = min(edge,s.split_fr+body-1)
        g = np.linspace(0.,1.,body)
        if not beat.truncate and body>edge-s.split_fr+1 and (beat.mix or beat.focus):
            # Stretch the relatively stable vowel core. Keep transitions faster.
            amount = min(.54, (body-(edge-s.split_fr+1))/body*1.26)
            g = g + amount*np.sin(2*np.pi*g)/(2*np.pi)
        pos.append(s.split_fr+(edge-s.split_fr)*g)
        if tail:
            pos.append(np.arange(s.end_fr-tail,s.end_fr))
        n = on+body+tail
        gap = round(beat.pause_ms/5) if i+1<len(beats) else 0
        spans.append(replace(s,start_fr=cursor,split_fr=cursor+on,end_fr=cursor+n,
                             pause_after_ms=gap*5.))
        active.append(np.ones(n,bool))
        cursor += n
        if gap:
            pos.append(np.full(gap, s.end_fr-1))
            active.append(np.zeros(gap,bool))
            cursor += gap
    pos, active = np.concatenate(pos), np.concatenate(active)
    out = retime(base.ctrl,pos,cursor*HOP)
    exact = pos == np.floor(pos)
    out.f0_hz[exact] = base.ctrl.f0_hz[pos[exact].astype(int)]
    out.voiced[~active] = False
    out.f0_hz[~active] = 0.
    out.log_env[~active] = -16.
    out.bap[~active] = .99
    out.rd[~active] = 1.
    out.jitter_frac[~active] = out.shimmer_frac[~active] = out.glottal_tilt_db_per_oct[~active] = 0.
    return out,spans,pos,active


def _interaction(beat,tone):
    if not 1<=tone<=4:
        return 0.,0.
    total = np.zeros(2)
    for k,v in beat.mix:
        if k in _INTERACTIONS:
            total += np.array(_INTERACTIONS[k][tone-1])*v
    return total


def _register(s,b):
    t = b.target
    shift, spread = _interaction(b,s.tone)
    # Avoid adding a second full question contour to the Mandarin frontend.
    q = 1. if "？" in b.edge else 0.
    accent = t.accent*(b.accent-.42)
    pitch = t.pitch + shift + .93*accent + t.slope*(b.phase-.37) + b.shock*1.85
    pitch += 2.28*b.focus - .56*b.post + .85*float(b.restart)
    pitch += .72*q - .84*float("…" in b.edge)
    pitch += b.weight("relief")*(.86 if b.head else -.25)
    pitch += b.weight("thinking","hesitant")*(.78 if b.head else .08)
    # Pitch range around a syllable's own center, never a clause-wide pitch pivot.
    stretch = np.exp(spread)+.07*b.focus+.035*accent-.03*b.post+b.shape.expand
    return pitch + b.shape.register, float(np.clip(stretch,.81,1.25))


def _runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False,mask,False]))
    for a,b in edges.reshape(-1,2):
        yield slice(a,b)


def _regularize(st,voice,anchors):
    """Minimum-curvature voiced transitions with high fidelity inside tone-bearing nuclei.

    For every voiced run solve (W + lambda * D2.T D2) x = W target.
    The diagonal is large inside a lexical tone but small at an open seam.
    """
    new = st.copy()
    for q in _runs(voice):
        y = st[q]
        n = len(y)
        if n < 4:
            continue
        weights = anchors[q]
        band = np.zeros((3,n))
        band[0] = weights
        bend = 3.25
        band[0,:-2] += bend
        band[0,1:-1] += 4*bend
        band[0,2:] += bend
        band[1,:-2] -= 2*bend
        band[1,1:-1] -= 2*bend
        band[2,:-2] += bend
        new[q] = solveh_banded(band,weights*y,lower=True,check_finite=False)
    return new


def _smooth(x, sigma=1.6):
    return gaussian_filter1d(x,sigma,mode="nearest")


def _noise(n,rng,sigma):
    # Expected unit variance for Gaussian-smoothed white noise even in short utterances.
    return _smooth(rng.normal(size=n+96),sigma)[48:-48]*math.sqrt(2*math.sqrt(math.pi)*sigma)


def make_motion(base: NeutralLine, beats: list[Beat], reference_hz: float, *,
                seed: int, stability: float, joint: bool=True, inflection: str="off",
                coordination: bool=True, air: float=1., auto_breath: bool=True,
                landmarks: bool=True, projection: bool=True) -> Motion:
    if len(base.spans)!=len(beats) or not len(beats):
        raise ValueError("Need one beat per syllable")
    from .inflection import prepare,apply_shape
    inflections = prepare(base,beats,inflection)
    from .respiration import budget
    if projection:
        from .projection import pace
        beats = pace(beats)
    counts = [_counts(s,b,base.ctrl,d[3] if d is not None else 0.)
              for s,b,d in zip(base.spans,beats,inflections if inflections is not None else [None]*len(beats))]
    beats = budget(base,beats,counts,air,auto_breath)
    ctrl,spans,pos,active = schedule(base,beats,counts)
    n = len(pos)
    rng = np.random.default_rng(seed)
    out = Motion(ctrl,spans,beats,pos,active,*(np.zeros(n) for _ in range(12)),np.zeros((n,3)),np.zeros(n),reference_hz)
    v = ctrl.voiced
    st = 12*np.log2(np.where(v,ctrl.f0_hz,reference_hz)/reference_hz)
    anchor = np.full(n, .54)
    rate = np.clip(5.8+.94*_noise(n,rng,13.),3.6,8.3)
    phase = np.cumsum(rate*(2*np.pi*HOP/SR)) + rng.uniform(0,2*np.pi)
    tremolo = np.sin(phase) + .32*np.sin(phase*.68 + .45)
    ripple = _noise(n,rng,5.)
    drift = _noise(n,rng,19.)
    last_catch = -180
    previous = 0.
    prev_t = (0.,0.,0.,0.,0.)
    for i,(s,b) in enumerate(zip(spans,beats)):
        t = b.target
        a,sp,end = s.start_fr,s.split_fr,s.end_fr
        sl = slice(a,end)
        frame = np.arange(a,end)
        on = frame<sp
        u = np.clip((frame-sp+.5)/(end-sp),0.,1.)
        center = np.exp(-.5*((u-.43)/.28)**2)
        early = np.exp(-.5*((u-.19)/.21)**2)
        release = np.clip((u-.60)/.40,0,1)**1.4
        bridge = np.clip((frame-a+1)/max(1,sp-a+1),0,1)
        bridge = bridge**2*(3-2*bridge)
        # Smooth physiological state targets across contiguous syllable boundaries
        # to remove per-character template steps during continuous emotional shifts.
        seam_len = max(6, min(14, end - a))
        state_bridge = np.clip((frame - a + 1) / seam_len, 0., 1.)
        state_bridge = state_bridge**2 * (3. - 2.*state_bridge)
        register, stretch = _register(s,b)
        if i==0 or spans[i-1].end_fr<a:
            previous = register
            prev_t = (t.press,t.leak,t.jaw,t.smile,t.rough)
        reg = previous+(register-previous)*bridge
        t_press = prev_t[0]+(t.press-prev_t[0])*state_bridge
        t_leak = prev_t[1]+(t.leak-prev_t[1])*state_bridge
        t_jaw = prev_t[2]+(t.jaw-prev_t[2])*state_bridge
        t_smile = prev_t[3]+(t.smile-prev_t[3])*state_bridge
        t_rough = prev_t[4]+(t.rough-prev_t[4])*state_bridge
        previous = register
        prev_t = (t.press,t.leak,t.jaw,t.smile,t.rough)
        nucleus = (~on) & v[sl]
        if nucleus.any():
            local = st[sl] - st[sl][nucleus].mean()
            reg += (stretch-1.)*np.where(nucleus,local,0.)
        # Only neutral tones have room for a large terminal scoop.
        if s.tone in (0,5):
            if "？" in b.edge:
                reg += 1.60*(u**1.8-.27)
            elif "～" in b.edge:
                reg += 1.16*(2*u-1.)
        anchor[sl] += np.where(nucleus,8.5*np.minimum(1.,np.minimum(u,1-u)/.19),0.)
        weight = min(1.,sum(x for _,x in b.mix)+b.focus+.4*b.post)
        shape = b.shape
        support = np.exp(-.5*((u-.55)/.265)**2)
        reg += shape.lift*(support-.58) + shape.attack*.24*(early-.42)
        out.pitch_st[sl] = reg + weight*(1.-stability)*(.24*drift[sl]+.13*ripple[sl])
        # A gesture changes pressure, aperture, periodicity and effort on the same clock.
        dynamic = t.accent*(b.accent-.4)
        punch = .72*dynamic + .64*b.focus + .90*b.shock
        chord = .46*center + .54*early
        drive = punch*(.34+.66*chord)
        relax = (.54+.46*float(b.tail))*release
        tension = t_press+.35*drive-.11*t_leak*relax+shape.pressure
        tension = np.clip(tension+.19*shape.attack*early-.21*shape.loss*relax,-.95,1.35)
        leak = t_leak*(.81+.19*(1.-center)) + .13*weight*relax
        leak += b.weight("relief")*(.32*float(b.head)*early + .15*relax)
        leak += .34*shape.loss*relax
        # A stalled cry has a high approach, an asymmetric closure and a
        # breathy, lower re-entry. Leave space before and after each closure.
        catch = np.zeros_like(u)
        if (t.sob>.15 and nucleus.sum()>=21 and sp-last_catch>121
                and (b.tail or b.accent>.82 or b.head and b.weight("cry","choked")>.6)):
            peak = rng.uniform(.50,.62)
            size = min(1.,(nucleus.sum()-13)/20)
            distance = (u-peak)*(end-sp)
            edge_guard = np.sin(np.pi*np.clip(u,0.,1.))**.35
            catch = t.sob*size*edge_guard*np.exp(-.5*(distance/np.where(distance<0,2.55,3.45))**2)
            escape = size*t.sob*edge_guard*np.exp(-.5*((distance-5.5)/3.7)**2)
            approach = size*t.sob*edge_guard*np.exp(-.5*((distance+4.2)/3.6)**2)
            leak += .47*escape
            tension += .68*catch+.21*approach-.24*escape
            out.pitch_st[sl] += 2.27*approach-1.36*escape
            last_catch = sp
        # Suppressed laughter pulses occur mainly on prominent/boundary syllables
        # with gentle irregular breathy bursts rather than a 6 Hz rotary chopper.
        giggle_gate = np.clip(.25 + .75*max(b.accent,b.focus,float(b.head or b.tail)),0.,1.)
        giggle_wave = np.maximum(0.,np.sin(.68*phase[sl]+.3*drift[sl]))**1.4
        laughter = t.laugh*giggle_gate*(.35+.65*center)*giggle_wave
        shake = t.shake*(.18+.48*center+.54*release)*np.clip(.85+.35*drift[sl],.25,1.40)
        shake *= 1.18-.48*stability
        # Organic fragile voice tremor without robotic 6 Hz sinusoidal opera vibrato.
        out.pitch_st[sl] += (.44+.22*t.sob)*shake*tremolo[sl] + .72*laughter + .58*catch
        out.press[sl] = tension
        out.leak[sl] = leak + .26*laughter
        out.shake[sl] = shake
        out.catch[sl] = catch
        out.rough[sl] = t_rough*(.50+.50*center)+.52*catch
        out.whisper[sl] = float(t.whisper>.45)
        out.smile[sl] = t_smile*(.73+.27*center)
        out.jaw[sl] = (t_jaw+.19*drive)*(.27+.73*center)
        level = t.level + 1.65*drive + 1.23*b.focus - .85*b.post
        level += (.46*dynamic+.40*b.focus+.38*b.shock)*early
        level += shape.gain + shape.attack*(1.58*early-.47) + shape.lift*(1.48*support-.75)
        level -= 1.66*shape.loss*release
        level -= (.39*(1.-b.air)+.40*b.phase)*weight
        level -= relax*(weight*float(b.tail)*.54+1.6*t.leak+1.7*float("…" in b.edge))
        level -= 8.5*catch + 2.5*laughter + 1.05*shake*np.sin(phase[sl]-.75)
        if b.pause_ms>=20 and i+1<len(spans) and base.spans[i].pause_after_ms<20 and not b.truncate:
            # An intentional mid-phrase gap needs a coordinated release.
            taper = np.clip((frame-(end-8.))/7.,0.,1.)
            level -= 16.*taper**1.8
            out.leak[sl] += .28*taper
        if i and beats[i-1].pause_ms>=20 and base.spans[i-1].pause_after_ms<20:
            # Leave voiceless releases alone. Soften only a vowel re-entry.
            level -= 7.6*(np.clip((a+5-frame)/5.,0.,1.)**1.5)*v[sl]
        if b.truncate:
            level -= 1.18 + 15.*np.clip((u-.70)/.30,0,1)
        if b.tail and b.weight("unfinished")>.28:
            withdraw = b.weight("unfinished")*np.clip((u-.28)/.72,0.,1.)
            level -= 16.*withdraw**1.7
            out.leak[sl] += .67*withdraw
            out.let_go[sl] = withdraw>.74
        if b.restart:
            level += .93*early
        if b.head and t.delay:
            level -= 1.38*t.delay
        level += .18*(1.-stability)*weight*drift[sl]
        level[on] *= .69 if t.level<0 else .62
        out.level_db[sl] = level
    carry_effort(out,base)
    if coordination:
        from .support import coordinate
        coordinate(out,reference_hz)
    if projection:
        from .projection import effort
        effort(out)
    if any(b.action.kind for b in beats):
        from .action_motion import realize as act
        act(out)
    if joint and any(b.mix or b.focus for b in beats):
        from .joint import vary_contours
        vary_contours(out,base)
    if inflections is not None:
        apply_shape(out,inflections)
    protect_lexical_trend(st,out.pitch_st,v,spans)
    if landmarks:
        from .lexical import project
        project(base,out,st,inflections)
    # Very high register plus an already high lexical tone can hit the same
    # hard ceiling for an entire vowel. Move the whole gesture down together.
    for s,b in zip(spans,beats):
        if not b.mix and not b.focus:
            continue
        idx = np.flatnonzero(v[s.split_fr:s.end_fr])+s.split_fr
        if not len(idx):
            continue
        limit = min(10.,12.*math.log2(397./reference_hz))
        limit += min(1.35,b.weight("shout","cry")+.37*b.focus)
        over = np.percentile(st[idx]+out.pitch_st[idx],88)-limit+1.35
        if over>0.:
            sl = slice(s.start_fr,s.end_fr)
            out.pitch_st[sl] -= over-1.35*math.tanh(over/1.35)
    realize_reactions(out,st)
    # A bound on the register is smooth near the limits, preserving the direction of motion.
    target = _regularize(st+out.pitch_st,v,anchor)
    lo = max(-14.5,12*np.log2(68./reference_hz))
    hi = min(12.5,12*np.log2(442./reference_hz))
    knee = min(2.25, (hi-lo)/4.)
    target = np.where(target>hi-knee,hi-knee+knee*np.tanh((target-hi+knee)/knee),target)
    target = np.where(target<lo+knee,lo+knee+knee*np.tanh((target-lo-knee)/knee),target)
    out.pitch_st = np.where(v,target-st,0.)
    for attr in ("level_db","press","leak","shake","catch","rough","smile","jaw"):
        amount = _smooth(getattr(out,attr),1.25 if attr in ("level_db","catch") else 2.1)
        setattr(out,attr,np.where(active,amount,0.))
    return out
