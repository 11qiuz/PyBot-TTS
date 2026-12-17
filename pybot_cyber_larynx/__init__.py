"""PyBot Unified Cyber Larynx v4 — Zero-NN Physical Vocal Cord for Speech, Cloning, Acting, and Singing."""
from .core import (
    CyberLarynx,
    ExcitationState,
    NaturalV3Config,
    NaturalV4Config,
    RenderConfig,
    RenderResult,
    apply_f0_adaptive_hpf,
    build_blended_d4c_ap_513,
    render_natural_singing_harmonic,
    render_natural_v4_harmonic,
    synthesize_cyber_larynx,
)
from .clone import (
    CloneEngine,
    CyberV3SpeakConfig,
    CyberV4SpeakConfig,
    VoiceIdentity,
    analyze_coherence_d4c_bap6,
    preset_v3_config,
)
from .acting import ActingEngine, default_e25_options
from .singing import SingingEngine, built_in_score, default_singer_params
from .studio import CyberLarynxStudio
from .dialogue import DialogueVoice
from .spoken import SpokenVoice

__all__ = [
    "CyberLarynx",
    "CyberLarynxStudio",
    "DialogueVoice",
    "SpokenVoice",
    "CyberV3SpeakConfig",
    "CyberV4SpeakConfig",
    "ExcitationState",
    "NaturalV3Config",
    "NaturalV4Config",
    "RenderConfig",
    "RenderResult",
    "VoiceIdentity",
    "CloneEngine",
    "ActingEngine",
    "SingingEngine",
    "analyze_coherence_d4c_bap6",
    "apply_f0_adaptive_hpf",
    "build_blended_d4c_ap_513",
    "preset_v3_config",
    "render_natural_singing_harmonic",
    "render_natural_v4_harmonic",
    "synthesize_cyber_larynx",
    "default_e25_options",
    "built_in_score",
    "default_singer_params",
]
