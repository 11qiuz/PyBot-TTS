"""Small read-only adapter to the frozen Mandarin planner, knowledge base and six acoustic rules."""
from __future__ import annotations

from dataclasses import dataclass
import re

import numpy as np

from exp_20_pybot_larynx import HOP, N_BINS, REPO_ROOT
from exp_20_pybot_larynx.acoustics.knowledge import normalize_of
from exp_20_pybot_larynx.acoustics.knowledge_stage7 import (
    AcousticKnowledgeStage7, build_stage7_control,
)
from exp_20_pybot_larynx.arbiter import (
    Arbiter, OBSTRUENT_MANNERS, SyllableSpan, build_utterance_context, classify_onset_manner,
)
from exp_20_pybot_larynx.frontend.prosody_rules import (
    _CF0_VOICED_ST, _CF0_VOICELESS_ST, _catmull_rom_7pt,
)
from exp_20_pybot_larynx.frontend.prosody_stage7 import predict_prosody_stage7
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.rules import default_stage5_rules

from .script import Line


@dataclass
class NeutralLine:
    ctrl: LarynxControl
    spans: list[SyllableSpan]
    units: list[dict]
    medoids: list[int]
    reference_hz: float
    bz_reference: bool = False


# The legacy G2P often reads a classifier as zhǐ. Borrow the homophone before
# predicting the tone trajectory. Do not touch "只有", "只是", "只好", etc.
_CLASSIFIER = re.compile(r"(?<=[一二三四五六七八九十两几这那每各是有来着])只(?=[猫狗鸟兔鸡鸭鹅羊牛猪马虎熊鼠狐狸猴鹿狼手脚眼耳鞋杯船蝴蜻蝉])")


def _neutral_frames(unit, reference_hz, previous):
    """Reproduce the Stage 8 neutral clock without waveform rendering or emotional edits."""
    o, f = normalize_of(unit["onset"],unit["final"])
    manner = classify_onset_manner(o)
    n = max(3,round(unit["duration_ms"]/5))
    on = min(n-2,max(1,round(unit["onset_ms"]/5))) if o else 0
    st = _catmull_rom_7pt(np.linspace(0,1,n-on), np.asarray(unit["f0_7pt_st"]))
    if on and n-on >= 3:
        k = min(5,n-on)
        if manner in ("nasal","liquid"):
            magnitude = _CF0_VOICED_ST
        else:
            magnitude = _CF0_VOICELESS_ST * (.25 if manner in ("stop_unasp","affr_unasp") else 1.)
        st[:k] += magnitude * np.exp(-np.arange(k)*5./12.)
    f0 = np.empty(n)
    f0[on:] = np.clip(reference_hz * (2.**(st/12.)),60.,480.)
    if on:
        f0[:on] = f0[on]
        if manner in ("nasal","liquid") and previous:
            f0[:on] = np.linspace(.65*previous+.35*f0[on],f0[on],on,endpoint=False)
        if manner in OBSTRUENT_MANNERS:
            f0[:max(1,min(on,round(unit["onset_uv_frac"]*on)))] = 0.
    tail = {2:1,3:2,4:4}.get(unit["prosodic_break"],0)
    if tail and n-on>=8:
        f0[-min(tail,n-on-6):] = 0.
    return o,f,on,f0


class Stage7Voice:
    """Only the phase array is read from the v15 file, never its raw cycle banks."""

    def __init__(self, knowledge: AcousticKnowledgeStage7, phase: np.ndarray | None = None, *,
                 bz_reference: bool = False):
        self.bz_reference = bz_reference
        self.kb = knowledge
        self.f0 = float(knowledge.speaker_f0_med_hz)
        self.phase = None if phase is None else np.array(phase,complex,copy=True)
        if self.phase is not None and (self.phase.shape != (N_BINS,) or not np.isfinite(self.phase).all()):
            raise ValueError("Expected a finite 513-bin speaker phasor")
        self.arbiter = Arbiter()
        self.rules = default_stage5_rules()

    @classmethod
    def load(cls):
        path = REPO_ROOT / "legacy/exp_v15_bznsyp_tts/bznsyp_speaker_assets.npz"
        with np.load(path,allow_pickle=False) as z:
            phase = z["gb_coherent_phasor"]
        return cls(AcousticKnowledgeStage7.load(),phase,bz_reference=True)

    def plan(self, line: Line, *, repair: bool = True) -> NeutralLine:
        text = line.text
        if repair:
            text = _CLASSIFIER.sub("支",text)
            # In long forward matches 说什么/做什么 the upstream normalizer
            # emits shi2/mo3. A word boundary keeps shen2/me5 together and
            # preserves the surrounding phrase clock, without a silence.
            text = re.sub(r"(?<=[说做])(?=什么)", " ", text)
        units = predict_prosody_stage7(text,self.kb)["units"]
        expected = re.findall(r"[\u3400-\u9fff]",text)
        if [u["hanzi"] for u in units] != expected or len(units)!=len(line.marks):
            raise ValueError("音节与原文不一致，停止合成以避免朗读错位")
        spans, chunks = [], []
        prev, cursor = None, 0
        for i,(u,m) in enumerate(zip(units,line.marks)):
            u["hanzi"] = m.char
            o,f,on,f0 = _neutral_frames(u,self.f0,prev)
            gap = u["pause_after_ms"] if i+1<len(units) else 0.
            spans.append(SyllableSpan(i,m.char,o,f,int(u["tone"]),cursor,cursor+on,
                                      cursor+len(f0),gap,int(u["prosodic_break"])))
            chunks.append(f0)
            cursor += len(f0)
            prev = f0[-1]
            if gap>=20:
                chunks.append(np.zeros(round(gap/5)))
                cursor += len(chunks[-1])
                prev = None
        all_f0 = np.concatenate(chunks)
        ctx = build_utterance_context("actor",cursor,spans,self.f0)
        base, info = build_stage7_control(ctx,all_f0,all_f0>0,self.kb,
                                        syl_gain_db=np.array([u["gain_db"] for u in units]))
        ctrl, trace = self.arbiter.apply(ctx,base,self.rules)
        errors = [m for m in trace["modules"] if m.get("error")]
        if errors:
            raise RuntimeError(errors)
        return NeutralLine(ctrl,spans,units,info["chosen_fin_medoids"],self.f0,self.bz_reference)
