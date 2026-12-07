"""Integration and parity tests for the production `sf_en_p4` pure-English female base."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np
import soundfile as sf

from exp_20_pybot_larynx import EXP_DIR, SR
from exp_20_pybot_larynx.clone.profile import VoiceCloneProfile, extract_clone_profile_from_wavs, load_voiced_pool
from exp_20_pybot_larynx.clone.xling_profile import (
    SF_EN_P4_PROFILE_PATH,
    load_base_source_profile,
    load_sf_en_p4_source_profile,
)
from exp_20_pybot_larynx.multilingual.base_selector import SF_FEMALE_BASE_ID
from exp_20_pybot_larynx.multilingual.ja_frontend import is_ja_frontend_ready
from exp_20_pybot_larynx.multilingual.ko_frontend import is_ko_frontend_ready
from exp_20_pybot_larynx.multilingual.renderer import (
    SF_EN_P4_KB_PATH,
    synthesize_multilingual_native,
)
from exp_v5_eval.metrics import check_wav_sanity
from pybot_webui.engine import LarynxStudioEngine


class TestSfEnP4Integration(unittest.TestCase):
    def test_pure_en_routes_to_sf_en_p4_with_zero_fallbacks(self) -> None:
        self.assertTrue(SF_EN_P4_KB_PATH.is_file())
        self.assertTrue(SF_EN_P4_PROFILE_PATH.is_file())
        self.assertEqual(load_sf_en_p4_source_profile().profile_id, "sf_s13_en_p4")

        multidir = SF_EN_P4_KB_PATH.parent
        sf_prof = VoiceCloneProfile.from_json((multidir / "sf_s13_zh_profile.json").read_text(encoding="utf-8"))
        sf_prof.voiced_pool = load_voiced_pool(multidir / "sf_s13_zh_pool.npz")

        for policy, tgt in (("sf", None), ("sf_female_s15", sf_prof), ("auto", sf_prof)):
            y, _, meta = synthesize_multilingual_native(
                "Good morning everyone, please proceed with the test.",
                base_policy=policy,
                target_profile=tgt,
                quality_tier="hq",
                xling_clone=True,
                target_enroll_lang="zh",
                seed=2026,
            )
            self.assertEqual(meta["base_id"], "sf")
            self.assertEqual(meta["base_spec_id"], SF_FEMALE_BASE_ID)
            self.assertEqual(meta["kb_variant"], "sf_en_p4")
            self.assertTrue(np.all(np.isfinite(y)))
            self.assertTrue(check_wav_sanity(y, SR, expected_sr=SR)["ok"])
            for dp in meta.get("dp_stats", []):
                self.assertEqual(int(dp.get("hits", {}).get("fallback", 0)), 0)
            if tgt is not None:
                self.assertEqual(meta["clone"]["src_profile_id"], "sf_s13_en_p4")

    def test_zh_ja_ko_and_codeswitch_stay_on_stage15_default(self) -> None:
        cases = [("zh", "今天天气真好。"), ("zh_en", "你好世界，welcome to PyBotTTS。")]
        if is_ja_frontend_ready():
            cases.append(("ja", "[ja]おはようございます。[/ja]"))
        if is_ko_frontend_ready():
            cases.append(("ko", "[ko]안녕하세요.[/ko]"))

        for tag, txt in cases:
            y, _, meta = synthesize_multilingual_native(txt, base_policy="sf", seed=2026)
            self.assertEqual(meta["base_id"], "sf", msg=tag)
            self.assertEqual(meta["kb_variant"], "default", msg=tag)
            self.assertTrue(check_wav_sanity(y, SR, expected_sr=SR)["ok"], msg=tag)

        self.assertEqual(load_base_source_profile("sf", "en", use_sf_en_p4=False).profile_id, "sf_s13_en")

    def test_webui_unpatched_parity_with_blind_gate_f5_lnh_500(self) -> None:
        gate_wav = EXP_DIR / "samples" / "en_nat_p5_female" / "blind_clb" / "wavs" / "LJ020-0090" / "P5_f5_lnh_500.wav"
        enroll_mf = EXP_DIR / "samples" / "en_nat_p5_female" / "enroll" / "enroll_manifest.json"
        if not (gate_wav.is_file() and enroll_mf.is_file()):
            self.skipTest("P5 blind WAV or enrollment artifact not present")

        mf = json.loads(enroll_mf.read_text(encoding="utf-8"))
        enroll_paths = [Path(p) for p in mf["clb_paths"]]
        if not all(p.is_file() for p in enroll_paths):
            self.skipTest("P5 CLB enrollment WAVs not present")

        tgt_prof = extract_clone_profile_from_wavs(enroll_paths, name="p5_parity_clb", profile_id="p5_parity_clb")

        eng = LarynxStudioEngine()
        eng.ensure_ready()
        with eng._clone_lock:
            eng._clone_profiles["p5_parity_clb"] = tgt_prof

        rec = eng.synthesize_segment(
            "Active exercise in like circumstances tempts debility and disease.",
            {
                "engine_mode": "multilingual_s13",
                "quality_tier": "hq",
                "base_voice_policy": "female_sf",
                "deep_habit": False,
                "clone_profile_id": "p5_parity_clb",
                "clone_f0": True,
                "clone_rate": False,
                "seed": 2026,
            },
        )
        self.assertEqual(rec.base_id, "sf")
        self.assertEqual(rec.params["engine_mode"], "multilingual_s13")

        ref_w, ref_sr = sf.read(gate_wav, dtype="float64")
        self.assertEqual(ref_sr, SR)
        self.assertEqual(len(rec.samples), len(ref_w))
        corr = float(np.corrcoef(rec.samples.astype(np.float64), ref_w)[0, 1])
        self.assertGreater(corr, 0.99995)


if __name__ == "__main__":
    unittest.main()
