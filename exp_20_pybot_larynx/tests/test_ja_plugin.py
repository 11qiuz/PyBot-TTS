"""Stage 14 Japanese plugin, Stage 14 KB, routing, and zero-regression tests."""
from __future__ import annotations

import os
import unittest
from unittest.mock import patch

import numpy as np

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone import load_base_speaker_profile
from exp_20_pybot_larynx.clone.xling_profile import (
    SF_S13_JA_PROFILE_PATH,
    load_sf_s13_source_profile,
)
from exp_20_pybot_larynx.multilingual.ja_frontend import (
    PROSODY_JA_TABLES_PATH,
    JapaneseFrontend,
    clear_ja_prosody_cache,
    is_ja_frontend_ready,
    load_ja_prosody_tables,
)
from exp_20_pybot_larynx.multilingual.knowledge_ipa_native import (
    SF_NATIVE_JA_KB_PATH,
    SF_NATIVE_KB_PATH,
    get_default_multilingual_kb,
    get_sf_native_multilingual_kb,
)
from exp_20_pybot_larynx.multilingual.renderer import (
    register_default_frontends,
    synthesize_multilingual_native,
)
from exp_20_pybot_larynx.multilingual.schema import get_language_frontend
from exp_v5_eval.metrics import check_wav_sanity
from pybot_webui.splitter import detect_lang_tag, normalize_text_for_larynx


class TestJaPluginStage14(unittest.TestCase):
    def setUp(self) -> None:
        register_default_frontends()

    def tearDown(self) -> None:
        register_default_frontends()

    def test_ja_frontend_g2p_accent_and_duration_tables(self) -> None:
        self.assertTrue(is_ja_frontend_ready())
        self.assertTrue(PROSODY_JA_TABLES_PATH.is_file(), f"Missing {PROSODY_JA_TABLES_PATH}")
        with np.load(PROSODY_JA_TABLES_PATH, allow_pickle=False) as d:
            self.assertIn("phone_keys", d)
            self.assertIn("med_dur_ms", d)

        clear_ja_prosody_cache()
        dur_tbl = load_ja_prosody_tables(PROSODY_JA_TABLES_PATH)
        self.assertGreaterEqual(len(dur_tbl), 20)
        self.assertIn("ja:a", dur_tbl)
        self.assertIn("ja:ɴ", dur_tbl)
        self.assertIn("ja:cl", dur_tbl)

        fe = get_language_frontend("ja")
        self.assertIsInstance(fe, JapaneseFrontend)

        # Tokyo pitch accent & question rise contrast (compare final voiced mora frames; trailing /su/ can devoice)
        ev_stmt, f0_stmt, v_stmt = fe.plan_run("明日の会議は九時からです。", base_f0_hz=220.0, seed=2026)
        ev_ques, f0_ques, v_ques = fe.plan_run("明日の会議は何時からですか？", base_f0_hz=220.0, seed=2026)
        self.assertGreater(len(ev_stmt), 6)
        self.assertGreater(len(ev_ques), 6)
        stmt_vt = f0_stmt[v_stmt][-8:]
        ques_vt = f0_ques[v_ques][-8:]
        self.assertTrue(len(stmt_vt) > 0 and len(ques_vt) > 0)
        self.assertGreater(float(np.mean(ques_vt)), float(np.mean(stmt_vt)) + 15.0)

        # Geminate 'cl' & devoiced vowel handling
        ev_gem, f0_gem, v_gem = fe.plan_run("ちょっと待って、すき焼きを食べます。", base_f0_hz=220.0, seed=2027)
        self.assertEqual(len(f0_gem), len(v_gem))
        self.assertTrue(any(ev.is_pause for ev in ev_gem))

    def test_auto_kana_and_tag_routing_and_webui_splitter(self) -> None:
        from exp_20_pybot_larynx.multilingual.renderer import _parse_language_runs

        self.assertEqual(detect_lang_tag("こんにちは、東京駅です。"), "ja")
        self.assertEqual(detect_lang_tag("[ja]本日は晴天なり[/ja]"), "ja")
        self.assertEqual(normalize_text_for_larynx("今天去[ja]2026東京駅[/ja]坐车。"), "今天去[ja]2026東京駅[/ja]坐车。")
        _cleaned_txt, runs = _parse_language_runs("今天去[ja]東京駅[/ja]坐车。")
        self.assertIn(("ja", "東京駅"), [(lang, txt.strip()) for lang, txt in runs if isinstance(txt, str)])

        kb14 = get_default_multilingual_kb()
        self.assertIsNotNone(kb14)

        with patch("exp_20_pybot_larynx.multilingual.renderer.apply_clone_to_control") as mock_clone:
            y_ja, _c1, m_ja = synthesize_multilingual_native("こんにちは、いい天気ですね。", knowledge=kb14, seed=2026)
            y_mix, _c2, m_mix = synthesize_multilingual_native(
                "今天去東京駅，她笑着说了声[ja]ありがとう[/ja]。",
                knowledge=kb14,
                seed=2026,
            )
            self.assertEqual(mock_clone.call_count, 0)

        self.assertGreater(m_ja["n_phones_by_lang"].get("ja", 0), 0)
        self.assertGreater(m_mix["n_phones_by_lang"].get("zh", 0), 0)
        self.assertGreater(m_mix["n_phones_by_lang"].get("ja", 0), 0)
        self.assertTrue(check_wav_sanity(y_ja, SR, expected_sr=SR)["ok"])
        self.assertTrue(check_wav_sanity(y_mix, SR, expected_sr=SR)["ok"])

    def test_stage14_kb_coverage_and_zero_zh_en_regression(self) -> None:
        self.assertTrue(SF_NATIVE_JA_KB_PATH.is_file(), f"Missing {SF_NATIVE_JA_KB_PATH}")
        size_mb = os.path.getsize(SF_NATIVE_JA_KB_PATH) / (1024.0 * 1024.0)
        self.assertLess(size_mb, 55.0)
        with np.load(SF_NATIVE_JA_KB_PATH, allow_pickle=False) as d:
            self.assertIn("ctx_pns_cep", d)
            self.assertIn("ipa_shared_cep", d)

        kb13 = get_sf_native_multilingual_kb(SF_NATIVE_KB_PATH)
        kb14 = get_default_multilingual_kb()
        self.assertIsNotNone(kb13)
        self.assertIsNotNone(kb14)

        ja_probes = [
            "今日はいい天気ですね。",
            "東京から大阪まで新幹線で行きます。",
            "ちょっと待ってくださいね。",
            "すき焼きを食べましょう。",
            "この電車は渋谷に止まりますか？",
        ]
        fb_rates: list[float] = []
        for idx, txt in enumerate(ja_probes):
            y, _ctrl, meta = synthesize_multilingual_native(f"[ja]{txt}[/ja]", knowledge=kb14, seed=2026 + idx)
            self.assertTrue(check_wav_sanity(y, SR, expected_sr=SR)["ok"], txt)
            dp_rates = [float(d["ja_fallback_rate"]) for d in meta.get("dp_stats", []) if "ja_fallback_rate" in d]
            self.assertTrue(len(dp_rates) > 0, txt)
            fb_rates.extend(dp_rates)
        self.assertLess(float(np.mean(fb_rates)), 0.05)

        # Strict zero regression (< 0.05 dB Mel-LSD) on ZH and EN vs frozen Stage 13 KB
        zh_en_probes = [
            "今天天气真好，我们去公园散步吧。",
            "地铁刚过江的时候，手机信号突然变弱了。",
            "The morning train arrived right on time at the central station.",
            "She left her notebook on the wooden desk beside the open window.",
        ]
        for txt in zh_en_probes:
            y13, c13, _ = synthesize_multilingual_native(txt, knowledge=kb13, seed=2026)
            y14, c14, _ = synthesize_multilingual_native(txt, knowledge=kb14, seed=2026)
            self.assertEqual(len(y13), len(y14))
            lsd_db = float(np.mean(np.sqrt(np.mean((8.685889638065035 * (c13.log_env - c14.log_env)) ** 2, axis=1))))
            self.assertLess(lsd_db, 0.05, f"Stage 14 regressed on {txt}: {lsd_db:.4f} dB")

    def test_sf_s13_ja_profile_and_xling_clone_path(self) -> None:
        self.assertTrue(SF_S13_JA_PROFILE_PATH.is_file(), f"Missing {SF_S13_JA_PROFILE_PATH}")
        src_ja = load_sf_s13_source_profile("ja")
        self.assertEqual(src_ja.profile_id, "sf_s13_ja")

        kb14 = get_default_multilingual_kb()
        bz_prof = load_base_speaker_profile()
        y_cl, _c, meta = synthesize_multilingual_native(
            "[ja]新しい本を買いました。明日は図書館へ行きます。[/ja]",
            knowledge=kb14,
            target_profile=bz_prof,
            xling_clone=True,
            target_enroll_lang="zh",
            seed=2026,
        )
        self.assertGreater(meta["projections"], 0)
        self.assertTrue(check_wav_sanity(y_cl, SR, expected_sr=SR)["ok"])


if __name__ == "__main__":
    unittest.main()
