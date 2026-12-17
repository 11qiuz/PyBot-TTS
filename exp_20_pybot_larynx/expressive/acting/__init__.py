"""Opt-in, non-neural Mandarin performance synthesis. The Stage 8 API is unchanged."""
from .base import NeutralLine, Stage7Voice
from .intent import ActorState
from .conversation import Conversation, SceneState, Take, Turn
from .render import Actor, Options, Performance, perform_line
from .script import Event, Line, parse_script

__all__ = ("Actor", "ActorState", "Conversation", "SceneState", "Take", "Turn", "Event", "Line", "NeutralLine", "Options",
           "Performance", "Stage7Voice", "parse_script", "perform_line")
