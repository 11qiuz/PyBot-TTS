"""Integration and parity tests for the production `male_en_p4` pure-English male base."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np
import soundfile as sf

from exp_20_pybot_larynx import EXP_DIR, REPO_ROOT, SR
from exp_20_pybot_larynx.clone.profile import VoiceCloneProfile, extract_clone_profile_from_wavs, load_voiced_pool
from exp_20_pybot_larynx.clone.xling_profile import (
    MALE_EN_P4_PROFILE_PATH,
    load_base_source_profile,
    load_male_en_p4_source_profile,
)
from exp_20_pybot_larynx.multilingual.base_selector import MALE_BASE_ID
from exp_20_pybot_larynx.multilingual.ja_frontend import is_ja_frontend_ready
from exp_20_pybot_larynx.multilingual.ko_frontend import is_ko_frontend_ready
from exp_20_pybot_larynx.multilingual.renderer import (
    MALE_EN_P4_KB_PATH,
    synthesize_multilingual_native,
)
from exp_v5_eval.metrics import check_wav_sanity
from pybot_webui.engine import LarynxStudioEngine


class TestMaleEnP4Integration(unittest.TestCase):
    def test_pure_en_routes_to_male_en_p4_with_zero_fallbacks(self) -> None:
        self.assertTrue(MALE_EN_P4_KB_PATH.is_file())
        self.assertTrue(MALE_EN_P4_PROFILE_PATH.is_file())
        self.assertEqual(load_male_en_p4_source_profile().profile_id, "male_s16_en_p4")

        multidir = MALE_EN_P4_KB_PATH.parent
        male_prof = VoiceCloneProfile.from_json((multidir / "male_s16_zh_profile.json").read_text(encoding="utf-8"))
        male_prof.voiced_pool = load_voiced_pool(multidir / "male_s16_zh_pool.npz")

        for policy, tgt in (("male", None), ("auto", male_prof)):
            y, _, meta = synthesize_multilingual_native(
                "Good morning everyone, please proceed with the test.",
                base_policy=policy,
                target_profile=tgt,
                quality_tier="hq",
                xling_clone=True,
                target_enroll_lang="zh",
                seed=2026,
            )
            self.assertEqual(meta["base_id"], "male")
            self.assertEqual(meta["base_spec_id"], MALE_BASE_ID)
            self.assertEqual(meta["kb_variant"], "male_en_p4")
            self.assertTrue(np.all(np.isfinite(y)))
            self.assertTrue(check_wav_sanity(y, SR, expected_sr=SR)["ok"])
            for dp in meta.get("dp_stats", []):
                self.assertEqual(int(dp.get("hits", {}).get("fallback", 0)), 0)
            if tgt is not None:
                self.assertEqual(meta["clone"]["src_profile_id"], "male_s16_en_p4")

    def test_zh_ja_ko_and_codeswitch_stay_on_stage16_default(self) -> None:
        cases = [("zh", "今天天气真好。"), ("zh_en", "你好世界，welcome to PyBotTTS。")]
        if is_ja_frontend_ready():
            cases.append(("ja", "[ja]おはようございます。[/ja]"))
        if is_ko_frontend_ready():
            cases.append(("ko", "[ko]안녕하세요.[/ko]"))

        for tag, txt in cases:
            y, _, meta = synthesize_multilingual_native(txt, base_policy="male", seed=2026)
            self.assertEqual(meta["base_id"], "male", msg=tag)
            self.assertEqual(meta["kb_variant"], "default", msg=tag)
            self.assertTrue(check_wav_sanity(y, SR, expected_sr=SR)["ok"], msg=tag)

        self.assertEqual(load_base_source_profile("male", "en", use_male_en_p4=False).profile_id, "male_s16_en")

    def test_webui_unpatched_parity_with_blind_gate_f5_aew_500(self) -> None:
        gate_wav = EXP_DIR / "samples" / "en_nat_p4" / "blind_bdl" / "wavs" / "LJ020-0090" / "P4_f5_aew_500.wav"
        manifest_p = EXP_DIR / "samples" / "m14_naturalness" / "ruler" / "manifest.json"
        if not (gate_wav.is_file() and manifest_p.is_file()):
            self.skipTest("P4 blind WAV artifact not present")

        mf = json.loads(manifest_p.read_text(encoding="utf-8"))
        enroll_paths = [REPO_ROOT / p for p in mf["enrollment"]["bdl"]]
        tgt_prof = extract_clone_profile_from_wavs(enroll_paths, name="p4_parity_bdl", profile_id="p4_parity_bdl")

        eng = LarynxStudioEngine()
        eng.ensure_ready()
        with eng._clone_lock:
            eng._clone_profiles["p4_parity_bdl"] = tgt_prof

        rec = eng.synthesize_segment(
            "Active exercise in like circumstances tempts debility and disease.",
            {
                "engine_mode": "multilingual_s13",
                "quality_tier": "hq",
                "base_voice_policy": "male_s16",
                "deep_habit": False,
                "clone_profile_id": "p4_parity_bdl",
                "clone_f0": True,
                "clone_rate": False,
                "seed": 2026,
            },
        )
        self.assertEqual(rec.base_id, "male")
        self.assertEqual(rec.params["engine_mode"], "multilingual_s13")

        ref_w, ref_sr = sf.read(gate_wav, dtype="float64")
        self.assertEqual(ref_sr, SR)
        self.assertEqual(len(rec.samples), len(ref_w))
        self.assertTrue(check_wav_sanity(rec.samples, SR, expected_sr=SR)["ok"])
        corr = float(np.corrcoef(rec.samples.astype(np.float64), ref_w)[0, 1])
        # Pre-commit blind WAV (corr=0.99993, mel_lsd=0.08 dB, f0_mae=0.0021 st); >0.9999 catches any routing/HQ drift.
        self.assertGreater(corr, 0.9999)


if __name__ == "__main__":
    unittest.main()
