"""Unified PyBot Cyber Larynx Studio Facade (`pybot_cyber_larynx.studio` — CyberLarynx v4).

One single zero-NN entry point unifying all three capabilities on ONE physical vocal cord
(`CyberLarynx v4`: Natural-v4 + Timbre-v5 + Prosody-v4 + CrossModal-v4):
  studio = CyberLarynxStudio()
  v = studio.enroll("welt", wav_paths)       # or studio.enroll_dev("welt")
  r_speak = studio.speak("今天天气不错。", voice=v, preset="max_likeness")
  r_act, _ = studio.act("[委屈]求求你别走，[轻笑]开玩笑的啦。", voice=v)
  r_sing, _ = studio.sing("river", voice=v)
"""
from __future__ import annotations

from pathlib import Path

from exp_20_pybot_larynx.larynx.synth import LarynxControl

from .acting import ActingEngine
from .clone import CloneEngine, CyberV3SpeakConfig, CyberV4SpeakConfig, VoiceIdentity
from .core import CyberLarynx, ExcitationState, NaturalV3Config, NaturalV4Config, RenderConfig, RenderResult
from .singing import SingingEngine


class CyberLarynxStudio:
    """Unified zero-NN Cyber Larynx v4 studio: Speak, Clone, Act, and Sing on one vocal cord."""

    def __init__(
        self,
        render_cfg: RenderConfig | None = None,
        speak_cfg: CyberV3SpeakConfig | None = None,
        nat_cfg_act: NaturalV3Config | None = None,
        speak_nat_cfg: NaturalV4Config | None = None,
        v4_cfg: CyberV4SpeakConfig | None = None,
    ):
        self.speak_cfg = speak_cfg or CyberV3SpeakConfig()
        self.v4_cfg = v4_cfg or CyberV4SpeakConfig()
        act_cfg = render_cfg or RenderConfig(
            mode="auto",
            wide_glottal=True,
            natural_v3=True,
            natural_v4=True,
            nat_cfg=nat_cfg_act,
            nat_v4_cfg=None if nat_cfg_act is not None else NaturalV4Config.for_acting(),
        )
        speak_render_cfg = RenderConfig(
            mode="harmonic",
            seed=act_cfg.seed,
            wide_glottal=act_cfg.wide_glottal,
            natural_v3=act_cfg.natural_v3,
            natural_v4=act_cfg.natural_v4,
            nat_v4_cfg=speak_nat_cfg or NaturalV4Config.for_speech(),
            auto_poles=act_cfg.auto_poles,
            dispersion_weight=act_cfg.dispersion_weight,
            anti_overpress=act_cfg.anti_overpress,
            source_shape=act_cfg.source_shape,
            partial_motion=act_cfg.partial_motion,
            closure_micro=act_cfg.closure_micro,
            expressive_v2=act_cfg.expressive_v2,
            fry=act_cfg.fry,
            target_rms=act_cfg.target_rms,
            peak_limit=act_cfg.peak_limit,
            normalize=act_cfg.normalize,
        )
        self.larynx = CyberLarynx(act_cfg)
        self._speak_larynx = CyberLarynx(speak_render_cfg)
        self.clone_engine = CloneEngine(self._speak_larynx, speak_cfg=self.speak_cfg, v4_cfg=self.v4_cfg)
        self.acting_engine = ActingEngine(larynx=self.larynx, clone_engine=self.clone_engine)
        self.singing_engine = SingingEngine(larynx=self.larynx, clone_engine=self.clone_engine)

    def enroll(self, name: str, wav_paths: list[str | Path]) -> VoiceIdentity:
        """Enroll any speaker from 15-60s of reference audio (zero-NN)."""
        return self.clone_engine.enroll_wavs(name, wav_paths)

    def enroll_dev(self, name: str) -> VoiceIdentity:
        """Enroll one of the 4 dev speakers (`welt`, `ssb0073`, `ssb0005`, `sparkle`)."""
        return self.clone_engine.enroll_dev_speaker(name)

    def speak(
        self,
        text: str,
        *,
        voice: VoiceIdentity,
        preset: str = "max_likeness",
        seed_idx: int = 0,
        render_mode: str | None = None,
    ) -> RenderResult:
        """Read in `voice`. v4 stays the default. Optional speech presets are
        clear_speech (R4), natural_speech (R5) and connected_speech (R5.1).
        """
        return self.clone_engine.speak(voice, text, preset=preset, seed_idx=seed_idx, render_mode=render_mode)

    def act(
        self,
        script_text: str,
        *,
        voice: VoiceIdentity | None = None,
        mode: str = "auto",
        state=None,
        options=None,
        render_mode: str | None = None,
        timbre_strength: float | None = None,
        edge_viterbi_mix: float | None = None,
    ):
        """Perform expressive/emotional Mandarin dialogue & paralinguistics (`[委屈/轻笑/叹气/耳语]`)."""
        return self.acting_engine.act(
            script_text,
            voice=voice,
            mode=mode,
            state=state,
            options=options,
            render_mode=render_mode,
            timbre_strength=timbre_strength,
            edge_viterbi_mix=edge_viterbi_mix,
        )

    def sing(
        self,
        score,
        *,
        voice: VoiceIdentity | None = None,
        persona_id: str | None = None,
        params=None,
        expression=None,
        style=None,
        transpose_st: float | None = None,
        timbre_strength: float | None = None,
        edge_viterbi_mix: float | None = None,
        seed: int = 2026,
    ):
        """Sing a score (`'river'|'light'|'fast'`, shorthand text, or `SongScore`) in native or cloned voice."""
        return self.singing_engine.sing(
            score,
            voice=voice,
            persona_id=persona_id,
            params=params,
            expression=expression,
            style=style,
            transpose_st=transpose_st,
            timbre_strength=timbre_strength,
            edge_viterbi_mix=edge_viterbi_mix,
            seed=seed,
        )

    def render_control(
        self,
        ctrl: LarynxControl,
        *,
        mode: str | None = None,
        seed: int | None = None,
        excitation: ExcitationState | None = None,
    ) -> RenderResult:
        """Directly synthesize any 24 kHz / 5 ms / 513-bin `LarynxControl` through the unified vocal cord."""
        return self.larynx.render(ctrl, mode=mode, seed=seed, excitation=excitation)
