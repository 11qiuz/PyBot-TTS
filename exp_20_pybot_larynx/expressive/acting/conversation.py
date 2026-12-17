"""Role-local emotional continuity and turn-taking on the 5 ms control clock."""
from __future__ import annotations

from dataclasses import dataclass, replace
from collections.abc import Iterable, Mapping
from math import exp, isfinite

import numpy as np

from exp_20_pybot_larynx import HOP
from .intent import ActorState
from .render import Actor, Options, Performance
from .reply import Prompt, heard, respond, Reply
from .script import Event, parse_script


@dataclass(frozen=True)
class Turn:
    role: str
    text: str
    mode: str = "auto"
    gap_ms: float | None = None    # Extra space before this turn, rounded to the nearest frame
    options: Options | None = None

    def __post_init__(self):
        if not isinstance(self.role,str) or not self.role.strip():
            raise ValueError("A turn needs a role")
        if self.gap_ms is not None and not (isfinite(self.gap_ms) and 0<=self.gap_ms<=60000):
            raise ValueError("Turn gap must be between 0 and 60000 ms")


@dataclass(frozen=True)
class RoleState:
    role: str
    state: ActorState
    end_fr: int


@dataclass(frozen=True)
class SceneState:
    """Small, immutable checkpoint. No waveforms or acoustic arrays are retained."""
    roles: tuple[RoleState,...] = ()
    cursor: int = 0
    previous: str = ""
    prompt: Prompt = Prompt()

    def for_role(self,role):
        return next((r for r in self.roles if r.role==role),RoleState(role,ActorState(),0))


def _rest(own,start,listening):
    """Recover privately while listening. A brief gap does not imply a full breath."""
    dt = .005*(start-own.end_fr)
    if dt<=0:
        return own.state
    decay = exp(-dt/4.2)
    mix = tuple((k,v*decay) for k,v in own.state.residual if v*decay>.018)
    air = own.state.air
    if listening and dt>.28:
        air += (1.-air)*(1.-exp(-1.9*(dt-.28)))
    return replace(own.state,residual=mix,air=air,after=own.state.after if dt<.85 else "")


@dataclass
class Take:
    turn: Turn
    performance: Performance
    reply: Reply
    before: ActorState
    gap_fr: int
    start_fr: int
    state: SceneState

    @property
    def end_fr(self):
        return self.state.cursor

    def timeline(self):
        entries = self.performance.timeline()
        for item in entries:
            for key in ("start_ms","vowel_ms","end_ms"):
                if key in item:
                    item[key] += 5*self.start_fr
        return {"role":self.turn.role,"start_ms":5*self.start_fr,"end_ms":5*self.end_fr,
                "gap_ms":5*self.gap_fr,"reply":self.reply.kind,"act":self.state.prompt.act,
                "air_in":round(self.before.air,4),"air_out":round(self.performance.state.air,4),
                "items":entries}


class Conversation:
    """Immutable input states allow alternate takes, multi-role casts and incremental rendering."""

    def __init__(self,cast: Mapping[str,Actor], *, options: Options | None=None):
        if not cast:
            raise ValueError("An empty cast has no voices")
        self.cast = dict(cast)
        self.options = options or Options()

    def plan_turn(self,turn: Turn, state: SceneState | None=None) -> Take:
        if turn.role not in self.cast:
            raise ValueError(f"Unknown role {turn.role!r}")
        old = state or SceneState()
        own = old.for_role(turn.role)
        options = turn.options or self.options
        parts = parse_script(turn.text,mode=turn.mode)
        listening = bool(old.previous and old.previous!=turn.role)
        response = respond(old.prompt,parts) if listening else Reply("continue" if old.previous else "")
        padded = old.prompt.padded or isinstance(parts[0],Event) and parts[0].kind=="pause"
        if turn.gap_ms is not None:
            gap = round(turn.gap_ms/5)
        elif not old.previous or padded:
            gap = 0
        elif not listening:
            gap = 66 if "…" in old.prompt.edge else 45
        else:
            gap = round(response.gap_ms/5)
        start = old.cursor+gap
        before = _rest(own,start,listening)
        p = self.cast[turn.role]._plan_parts(parts,before,options,response)
        end = start+len(p.ctrl.voiced)
        roles = tuple(r for r in old.roles if r.role!=turn.role)+(RoleState(turn.role,p.state,end),)
        return Take(turn,p,response,before,gap,start,SceneState(roles,end,turn.role,heard(p)))

    def render_turn(self,turn: Turn, state: SceneState | None=None) -> tuple[np.ndarray,Take]:
        """The returned audio includes the preceding gap. Take timestamps are absolute."""
        take = self.plan_turn(turn,state)
        y = self.cast[turn.role].synthesize(take.performance)
        return (np.pad(y,(HOP*take.gap_fr,0)) if take.gap_fr else y),take

    def render(self,turns: Iterable[Turn], *, state: SceneState | None=None) -> tuple[np.ndarray,list[Take]]:
        audio,takes = [],[]
        for turn in turns:
            y,take = self.render_turn(turn,state)
            audio.append(y)
            takes.append(take)
            state = take.state
        if not audio:
            raise ValueError("No turns")
        return np.concatenate(audio),takes
