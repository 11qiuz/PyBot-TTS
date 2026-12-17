"""Opt-in Mandarin voice conversion. Keep enrollment and the planner instance-local."""

from __future__ import annotations

from pathlib import Path
from threading import RLock

import numpy as np

from .._cycles import render_spoken
from ..clone import CloneEngine, VoiceIdentity
from ..core import RenderResult
from ._consonants import balance
from ._planner import SpeechPlanner
from ._hush import hush
from ._reader import _utterance
from ._timing import map_spans
from ._timbre import calibrate

PRESETS = ("calibrated_speech", "hushed_speech", "connected_speech")


class _Take:
    """Retrieve the actual syllable timeline used during voice conversion."""

    def __init__(self, planner):
        self.planner = planner
        self.reading = None

    def plan(self, text, rate=1.0):
        self.reading = self.planner.plan(text, rate)
        return self.reading


class MandarinCloner:
    """Speak with a local enrollment. R5.1 can be auditioned on the same instance."""

    def __init__(self):
        self._lock = RLock()
        self._engine = CloneEngine()
        self._planner = SpeechPlanner(self._engine.sys30.sys21.events.p)
        self._dev = set()

    def enroll_dev(self, name: str) -> VoiceIdentity:
        with self._lock:
            if name in self._engine._cache and name not in self._dev:
                raise ValueError("这个名称已用于本地参考音频。")
            identity = self._engine.enroll_dev_speaker(name)
            self._dev.add(name)
            return identity

    def enroll(self, name: str, wav_paths: list[str | Path]) -> VoiceIdentity:
        if not isinstance(name, str) or not name.strip() or not wav_paths:
            raise ValueError("请输入名称并指定至少一份参考 WAV。")
        with self._lock:
            if name in self._dev:
                raise ValueError("请为本地参考音频选择一个未被示例声音使用的名称。")
            return self._engine.enroll_wavs(name, wav_paths)

    def speak(
        self,
        text: str,
        *,
        voice: VoiceIdentity,
        preset: str = "calibrated_speech",
        seed_idx: int = 0,
    ) -> RenderResult:
        text, seed_idx = _utterance(text, seed_idx)
        if preset not in PRESETS:
            raise ValueError("未识别的语音预设。")
        if "[" in text or "]" in text:
            raise ValueError("拼音标注只用于原生单人朗读。")
        with self._lock:
            if (
                not isinstance(voice, VoiceIdentity)
                or self._engine._cache.get(voice.name) is not voice
            ):
                raise ValueError("请使用当前实例最近一次登记的同名声音。")
            return self._speak(voice, text, preset, seed_idx)

    def _speak(self, voice, text, preset, seed_idx):
        engine = self._engine
        if preset == "connected_speech":
            return engine.speak(voice, text, preset=preset, seed_idx=seed_idx)
        # Only this engine sees the modified scorer. Restore the old planner
        # even if synthesis failed, and never retain the user's utterance.
        take = _Take(self._planner)
        original = engine._speech_planner
        try:
            engine._speech_planner = take
            base = engine.speak(voice, text, preset="connected_speech", seed_idx=seed_idx)
        finally:
            engine._speech_planner = original
        if base.meta.get("fallback"):
            base.meta["requested_preset"] = preset
            return base
        reading = take.reading
        control = base.ctrl
        spans = map_spans(reading.spans, reading.control.voiced, control.voiced)
        profile = engine._v4_profiles[voice.name].connected
        calibrate(control, base.wav, profile)
        v = control.voiced
        control.rd[v] = np.clip(control.rd[v], 0.61, 1.76)
        balance(control, reading.units, spans)
        if preset == "hushed_speech":
            control = hush(control, text, first_span=spans[0])
        audio = render_spoken(control, engine.larynx.cfg, 2026 + seed_idx)
        audio.meta.update(base.meta)
        audio.meta.update(
            engine="cyber_larynx_r5_2",
            preset=preset,
            cloned=True,
            syllables=len(reading.units),
        )
        return audio
