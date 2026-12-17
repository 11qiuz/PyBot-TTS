"""Compile Mandarin speech, breathing and nonverbal events to a shared control timeline."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from exp_20_pybot_larynx import HOP, SR
from exp_20_pybot_larynx.acoustics.knowledge_stage7 import DEFAULT_UV_LEVEL_BOOST_DB_S7
from exp_20_pybot_larynx.arbiter import SyllableSpan
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2

from .base import NeutralLine, Stage7Voice
from .continuity import connect
from .contact import articulate
from .events import Resonances, event_control, silence
from .intent import ActorState, Beat, plan_beats
from .motion import Motion, make_motion
from .phonation import DB, realize
from .script import Event, Line, parse_script
from .reply import Reply

_TRACKS = ("f0_hz","voiced","log_env","bap","glottal_tilt_db_per_oct","jitter_frac","shimmer_frac","rd")


@dataclass(frozen=True)
class Options:
    intensity: float = .9
    stability: float = .55
    auto_breath: bool = True
    seed: int = 800
    spectral: bool = True
    source: bool = True
    renderer: str = "v2"
    calibration: bool = True
    joint: bool = True
    rhythm: bool = True
    inflection: str = "off"
    coordination: bool = True
    landmarks: bool = True
    articulation: str = "off"
    projection: bool = True
    actions: bool = True
    headroom_db: float = 0.

    def __post_init__(self):
        if not (0.<=self.intensity<=1.5 and 0.<=self.stability<=1.):
            raise ValueError("intensity must be in [0,1.5] and stability in [0,1]")
        if type(self.seed) is not int or self.seed<0:
            raise ValueError("Nonnegative integer seed required")
        if not 0.<=self.headroom_db<=24.:
            raise ValueError("Headroom must be in [0,24] dB")
        if self.renderer not in ("v2","pulse","flow"):
            raise ValueError("Use v2, pulse or flow")
        if self.inflection not in ("off","expand","context"):
            raise ValueError("Invalid inflection model")
        if self.articulation not in ("off","source","bands","full"):
            raise ValueError("Invalid articulation model")


@dataclass(frozen=True)
class TimedEvent:
    kind: str
    start_fr: int
    end_fr: int
    automatic: bool = False


@dataclass
class Delivery:
    line: Line
    base: NeutralLine
    motion: Motion
    offset: int
    seed: int


@dataclass
class Performance:
    ctrl: LarynxControl
    deliveries: list[Delivery]
    events: list[TimedEvent]
    state: ActorState
    options: Options
    raw_peak: float | None = None
    output_gain: float = 1.
    bz_reference: bool = False

    @property
    def spans(self):
        spans = []
        for line in self.deliveries:
            off = line.offset
            for s in line.motion.spans:
                spans.append(replace(s,index=len(spans),start_fr=off+s.start_fr,
                                     split_fr=off+s.split_fr,end_fr=off+s.end_fr))
        for i in range(len(spans)-1):
            spans[i].pause_after_ms = 5.*(spans[i+1].start_fr-spans[i].end_fr)
        return spans

    def timeline(self):
        rows = []
        for line in self.deliveries:
            for s,b in zip(line.motion.spans,line.motion.beats):
                rows.append({"char":s.hanzi,"tone":s.tone,"start_ms":(s.start_fr+line.offset)*5,
                    "vowel_ms":(s.split_fr+line.offset)*5,"end_ms":(s.end_fr+line.offset)*5,
                    "mixture":{k:round(float(a),4) for k,a in b.mix},
                    "action":b.action.kind,"action_source":b.action.source,
                    "nucleus":bool(b.action.kind and b.action.distance==0),
                    "focus":b.focus, "accent":round(b.accent,3),"air":round(b.air,3)})
        for event in self.events:
            rows.append({"event":event.kind,"start_ms":event.start_fr*5,
                         "end_ms":event.end_fr*5,"automatic":event.automatic})
        return sorted(rows,key=lambda item:item["start_ms"])


def _dominant(state):
    return max(state.residual,key=lambda pair:pair[1],default=("neutral",0.))[0]


def _put(dest, pos, part):
    for k in _TRACKS:
        getattr(dest,k)[pos:pos+len(part.voiced)] = getattr(part,k)


def _join(parts):
    if len(parts)==1:
        return parts[0]
    fields = {k:np.concatenate([getattr(p,k) for p in parts]) for k in _TRACKS}
    return LarynxControl(**fields,n_samples=len(fields["voiced"])*HOP)


def _short_pause(ctrl, motion, events, offset, resonances, opts, seed):
    for i,(s,b) in enumerate(zip(motion.spans[:-1],motion.beats[:-1])):
        gap = motion.spans[i+1].start_fr - s.end_fr
        if not gap:
            continue
        kind = None
        if b.breath:
            kind = "catch" if b.target.sob>.4 else "refill"
        elif (opts.auto_breath and gap>=24 and s.hanzi in "啊唉哎"
              and b.weight("relief","resigned")>.34):
            kind = "exhale"
        if kind is None or gap<20:
            continue
        count = min(gap-5,54 if kind=="catch" else 39 if kind=="exhale" else 55)
        start = s.end_fr + (0 if kind=="exhale" else round((.67 if kind=="catch" else .55)*(gap-count)))
        breath = event_control(kind,resonances,seed=seed+23*i+4,intensity=opts.intensity*.72,
                               duration_ms=count*5,air=b.air)
        _put(ctrl,start,breath)
        events.append(TimedEvent(kind,offset+start,offset+start+count,True))


def perform_line(line: Line, base: NeutralLine, state: ActorState, opts: Options, *,
                 reply: Reply | None=None):
    """Reusable neutral-control adapter. No speaker conversion or audio is needed here."""
    seed = opts.seed+104729*state.step
    beats,next_state = plan_beats(line,base,state,intensity=opts.intensity,stability=opts.stability,
                                  seed=seed,rhythm=opts.rhythm,actions=opts.actions,reply=reply)
    if opts.calibration:
        from .calibration import calibrate
        base = calibrate(base)
    # Estimate the input register from the neutral planner (the utterance median
    # is a poor estimate for a one-syllable question or high lexical tone).
    motion = make_motion(base,beats,base.reference_hz,seed=seed+7,stability=opts.stability,joint=opts.joint,
                         inflection=opts.inflection if opts.calibration else 'off',
                         coordination=opts.coordination,air=state.air,auto_breath=opts.auto_breath,
                         landmarks=opts.landmarks,projection=opts.projection)
    beats = motion.beats
    next_state = replace(next_state,air=beats[-1].air)
    active = any(b.action.kind or b.mix or b.focus or b.truncate or b.restart or b.breath or b.edge in ("…","—","～","？","？！")
                 for b in beats)
    if opts.calibration and base.bz_reference and opts.inflection!="off":
        active = True
    if active:
        ctrl = realize(motion,spectral=opts.spectral,source=opts.source)
    else:
        motion.pitch_st.fill(0.)
        motion.level_db.fill(0.)
        if len(motion.positions)==len(base.ctrl.voiced) and all(
                a.start_fr==b.start_fr and a.end_fr==b.end_fr for a,b in zip(base.spans,motion.spans)):
            motion.neutral = base.ctrl
        ctrl = motion.neutral.copy()
    return ctrl,motion,next_state


class Actor:
    """Stateless Mandarin actor. Keep independent ActorState values for different roles."""

    def __init__(self,voice: Stage7Voice | None = None):
        self.voice = voice or Stage7Voice.load()
        self.resonances = Resonances.from_knowledge(self.voice.kb)

    def plan(self,text: str, *, mode="auto", state: ActorState | None=None,
             options: Options | None=None) -> Performance:
        opts = options or Options()
        state = state or ActorState()
        return self._plan_parts(parse_script(text,mode=mode),state,opts)

    def _plan_parts(self,script,state,opts,reply=None):
        parts, deliveries, events = [], [], []
        cursor = 0

        def insert(kind,ms=0.,weight=1.,automatic=False):
            nonlocal state,cursor
            part = event_control(kind,self.resonances,seed=opts.seed+104729*state.step+19,
                                 intensity=opts.intensity*weight,duration_ms=ms,
                                 air=state.air,context=_dominant(state))
            n = len(part.voiced)
            events.append(TimedEvent(kind,cursor,cursor+n,automatic))
            parts.append(part)
            cursor += n
            if kind=="pause":
                decay = np.exp(-n/200.)
                residue = tuple((k,float(v*decay)) for k,v in state.residual if v*decay>.018)
                state = replace(state,residual=residue)
            else:
                inhale = kind in ("breath","refill","gasp","catch","sob","whimper")
                air = float(np.clip(state.air+(.73 if inhale else -n/1150),0.,1.))
                state = replace(state,after=kind,air=air,step=state.step+1)

        for idx,part in enumerate(script):
            following = script[idx+1] if idx+1<len(script) else None
            if isinstance(part,Event):
                insert(part.kind,part.duration_ms,part.weight)
                if part.kind not in ("pause","laugh","chuckle") and isinstance(following,Line):
                    insert("pause",45. if part.kind in ("breath","catch","gasp","refill") else 70.,
                           automatic=True)
                continue
            base = self.voice.plan(part)
            # A short in-breath before a clause is preferable to splitting a
            # two-word unit such as 原来是只猫. Use only the next breath group.
            demand = 0.
            for unit, edge in zip(base.units,part.breaks):
                demand += unit["duration_ms"] / 5400.
                if edge and demand>.24:
                    break
            reserve = min(.46,max(.20,demand+.085))
            if opts.auto_breath and state.air<reserve and state.after not in (
                    "breath","refill","gasp","catch","sob","whimper","laugh","chuckle"):
                # Use part of the existing phrase break for the intake.
                if events and events[-1].kind=="pause" and events[-1].automatic and events[-1].end_fr==cursor:
                    prior = events[-1]
                    old_len = prior.end_fr-prior.start_fr
                    new_len = min(old_len,max(8,round(old_len*.30)))
                    cursor -= old_len-new_len
                    parts[-1] = silence(new_len)
                    events[-1] = replace(prior,end_fr=cursor)
                insert("refill",weight=.67,automatic=True)
                insert("pause",40.,automatic=True)
            seed = opts.seed+104729*state.step
            ctrl,motion,state = perform_line(part,base,state,opts,reply=reply)
            reply = None
            if opts.source:
                articulate(ctrl,motion,self.resonances)
                if opts.renderer=="flow" and base.bz_reference:
                    from .flow import settling
                    settling(ctrl,motion,seed=seed,stability=opts.stability)
            if opts.calibration and base.bz_reference and opts.articulation!="off":
                from .release import release
                release(ctrl,motion,opts)
            _short_pause(ctrl,motion,events,cursor,self.resonances,opts,seed)
            deliveries.append(Delivery(part,base,motion,cursor,seed))
            parts.append(ctrl)
            cursor += len(ctrl.voiced)
            if following is not None and not (isinstance(following,Event) and following.kind=="pause"):
                ms = motion.beats[-1].pause_ms
                if isinstance(following,Event):
                    ms = min(112.,ms*.40) if ms else 40.
                if ms>=20:
                    insert("pause",ms,automatic=True)
        performance = Performance(_join(parts),deliveries,sorted(events,key=lambda e:e.start_fr),state,opts,
                                  bz_reference=self.voice.bz_reference)
        if opts.source and events:
            connect(performance)
        return performance

    def synthesize(self,performance: Performance) -> np.ndarray:
        if performance.options.renderer in ("pulse","flow"):
            from .pulse import synthesize_pulses
            y = synthesize_pulses(performance,self.voice.phase,seed=performance.options.seed)
        else:
            y = synthesize_larynx_v2(performance.ctrl,coherent_phasor=self.voice.phase,
                                      uv_level_boost_db=DEFAULT_UV_LEVEL_BOOST_DB_S7,
                                      seed=performance.options.seed)
        peak = float(np.max(abs(y)))
        if not np.isfinite(peak):
            raise ArithmeticError("Invalid sound pressure")
        performance.raw_peak = peak
        performance.output_gain = min(10.**(-performance.options.headroom_db/20.),
                                      .97/peak if peak>.97 else 1.)
        if peak<1.e-5:
            return np.zeros_like(y)
        if performance.output_gain<1.:
            y = performance.output_gain*y
        return y

    def render(self,text: str, *, mode="auto", state=None, options=None) -> tuple[np.ndarray,Performance]:
        performance = self.plan(text,mode=mode,state=state,options=options)
        return self.synthesize(performance),performance
