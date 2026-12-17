"""Freeze Stage 8 as a directly runnable reference, without invoking its file-writing verifier."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import scipy

from exp_20_pybot_larynx import EXP_DIR, REPO_ROOT, SR
from exp_20_pybot_larynx.acoustics.knowledge_stage7 import (
    STAGE7_KNOWLEDGE_PATH, AcousticKnowledgeStage7,
)
from exp_20_pybot_larynx.arbiter import Arbiter
from exp_20_pybot_larynx.expressive import parse_expressive_text, render_expressive_utterance
from exp_20_pybot_larynx.frontend.prosody_stage7 import PROSODY_S7_TABLES_PATH
from exp_20_pybot_larynx.rules import default_stage5_rules
from . import OUT
from .measure import summary, write_report, write_wave

ANCHOR = "今天我们终于完成了这次非常重要的测试，真是让人难忘。"
MODES = ("neutral", "happy", "excited", "sad", "angry", "gentle", "surprised", "fearful", "whisper")
STORY = ("[小声] 等等……你听到了吗？", "[紧张，逐渐加快] 好像有什么东西在外面。",
         "[松了一口气] 啊，原来是只猫。", "[轻笑] 吓死我了。", "[强忍哭声] 我没事……真的。")
PHASE_PATH = REPO_ROOT / "legacy/exp_v15_bznsyp_tts/bznsyp_speaker_assets.npz"


def load_base():
    with np.load(PHASE_PATH, allow_pickle=False) as z:
        phase = z["gb_coherent_phasor"].copy()
    return AcousticKnowledgeStage7.load(), phase


class Baseline:
    def __init__(self, kb, phase):
        self.kb, self.phase = kb, phase
        self.arbiter, self.rules = Arbiter(), default_stage5_rules()

    def __call__(self, text, mood, seed=800, intensity=.85):
        y, meta = render_expressive_utterance(
            text, "E0", self.kb, arbiter=self.arbiter, rules=self.rules,
            coherent_phasor=self.phase, seed=seed, auto_breath=False,
            emotion_intensity=intensity, stability=.55, emotion_mode=mood,
        )
        errors = [m for t in meta["arbiter_traces"] for m in t["modules"] if m["error"]]
        if errors:
            raise ValueError(errors)
        return y, meta


def hashes():
    assets = [STAGE7_KNOWLEDGE_PATH, PROSODY_S7_TABLES_PATH, PHASE_PATH,
              EXP_DIR/"larynx/synth_v2.py", EXP_DIR/"larynx/synth.py",
              EXP_DIR/"acoustics/knowledge_stage7.py", EXP_DIR/"frontend/prosody_stage7.py",
              EXP_DIR/"frontend/prosody_rules.py",
              *sorted((EXP_DIR/"expressive").glob("*.py")),
              *sorted((EXP_DIR/"rules").glob("*.py")), *sorted((EXP_DIR/"rules").glob("*.npz"))]
    return {str(p.relative_to(REPO_ROOT).as_posix()): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in assets}


def main():
    old = Baseline(*load_base())
    results = {"engine":"Stage8", "seed":800, "anchor":ANCHOR, "assets":hashes(),
               "versions":[sys.version, np.__version__, scipy.__version__],
               "speaker_f0":old.kb.speaker_f0_med_hz, "modes":{}, "events":{}, "story":[]}
    for mode in MODES:
        y, meta = old(ANCHOR,mode)
        s = results["modes"][mode] = summary(y, meta["ctrl"])
        write_wave(OUT/"E0"/(mode+".wav"), y, .8)
        print(mode, *(f"{k}={s[k]:.3f}" for k in
              ("seconds","control_f0","wave_f0","peak","core_level_db","high_db","core_ac","control_bap_sat")))
    for label in ("呼吸","倒吸气","叹气","轻笑","大笑"):
        y, meta = old("["+("吸气" if label=="呼吸" else label)+"]","neutral")
        s = results["events"][label] = summary(y, meta["ctrl"])
        print(label,round(s["rms_db"],2),round(s["peak"],3))
    for text in STORY:
        parts = parse_expressive_text(text)
        y, meta = old(text,"auto")
        results["story"].append({"text":text,"actual_text":"".join(s.text for s in parts),
            "emotions":meta["detected_emotions"],"seconds":len(y)/SR})
    results["disallowed_runtime_modules"] = sorted(set(sys.modules) & {
        "torch","tensorflow","onnxruntime","torchaudio","speechbrain","transformers","whisper"})
    write_report("E0.json", results)


if __name__ == "__main__":
    main()
