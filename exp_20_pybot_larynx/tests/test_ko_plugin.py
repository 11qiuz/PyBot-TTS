"""Stage 15 Korean plugin, Stage 15 KB, routing, and zero-regression tests."""
from __future__ import annotations

import os
import unittest
from unittest.mock import patch

import numpy as np

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone import load_base_speaker_profile
from exp_20_pybot_larynx.clone.xling_profile import (
    SF_S13_KO_POOL_PATH,
    SF_S13_KO_PROFILE_PATH,
    load_sf_s13_source_profile,
)
from exp_20_pybot_larynx.clone.profile import load_voiced_pool
from exp_20_pybot_larynx.multilingual.ko_frontend import (
    PROSODY_KO_TABLES_PATH,
    KoreanFrontend,
    clear_ko_prosody_cache,
    is_ko_frontend_ready,
    korean_text_to_phones,
    load_ko_prosody_tables,
)
from exp_20_pybot_larynx.multilingual.knowledge_ipa_native import (
    SF_NATIVE_JA_KB_PATH,
    SF_NATIVE_KO_KB_PATH,
    get_default_multilingual_kb,
    get_sf_native_multilingual_kb,
)
from exp_20_pybot_larynx.multilingual.renderer import (
    _parse_language_runs,
    register_default_frontends,
    synthesize_multilingual_native,
)
from exp_20_pybot_larynx.multilingual.schema import get_language_frontend
from exp_v5_eval.metrics import check_wav_sanity
from pybot_webui.splitter import detect_lang_tag, normalize_text_for_larynx


class TestKoPluginStage15(unittest.TestCase):
    def setUp(self) -> None:
        register_default_frontends()

    def tearDown(self) -> None:
        register_default_frontends()

    def test_ko_phonology_ktobi_and_duration_tables(self) -> None:
        self.assertTrue(is_ko_frontend_ready())
        self.assertTrue(PROSODY_KO_TABLES_PATH.is_file(), f"Missing {PROSODY_KO_TABLES_PATH}")
        with np.load(PROSODY_KO_TABLES_PATH, allow_pickle=False) as d:
            self.assertIn("phone_keys", d)
            self.assertIn("med_dur_ms", d)

        clear_ko_prosody_cache()
        dur_tbl = load_ko_prosody_tables(PROSODY_KO_TABLES_PATH)
        self.assertGreaterEqual(len(dur_tbl), 25)
        self.assertIn("ko:a", dur_tbl)
        self.assertIn("ko:k_coda", dur_tbl)

        def _seq(word: str) -> list[str]:
            return [p["allophone"] for p in korean_text_to_phones(word) if not p.get("is_pause", False)]

        self.assertEqual(_seq("같이"), ["k", "a", "tɕʰ", "i"])     # palatalization
        self.assertEqual(_seq("국물"), ["k", "u", "ŋ", "m", "u", "l"])  # nasalization
        self.assertEqual(_seq("신라"), ["ɕ", "i", "l", "l", "a"])       # liquidization + s->ɕ
        self.assertEqual(_seq("학교"), ["h", "a", "k_coda", "k͈", "j", "o"])  # tensification + coda
        self.assertEqual(_seq("좋다"), ["tɕ", "o", "tʰ", "a"])          # h aspiration
        self.assertEqual(_seq("읽고"), ["i", "k_coda", "k͈", "o"])      # double coda + tensification
        self.assertEqual(_seq("바다"), ["p", "a", "d", "a"])            # intervocalic voicing

        fe = get_language_frontend("ko")
        self.assertIsInstance(fe, KoreanFrontend)

        # K-ToBI statement drop vs question rise
        _ev_s, f0_s, v_s = fe.plan_run("오늘 날씨가 정말 좋네요.", base_f0_hz=220.0, seed=2026)
        _ev_q, f0_q, v_q = fe.plan_run("오늘 날씨가 정말 좋나요?", base_f0_hz=220.0, seed=2026)
        self.assertGreater(float(np.mean(f0_q[v_q][-6:])), float(np.mean(f0_s[v_s][-6:])) + 15.0)

        # Strong onset AP (카...) starts higher than lax onset AP (가...)
        _ev_lax, f0_lax, v_lax = fe.plan_run("가다", base_f0_hz=220.0, seed=2026)
        _ev_str, f0_str, v_str = fe.plan_run("카다", base_f0_hz=220.0, seed=2026)
        self.assertGreater(float(np.mean(f0_str[v_str][:6])), float(np.mean(f0_lax[v_lax][:6])) + 10.0)

    def test_auto_hangul_tag_routing_and_webui_splitter(self) -> None:
        self.assertEqual(detect_lang_tag("안녕하세요, 반갑습니다."), "ko")
        self.assertEqual(detect_lang_tag("[ko]오늘 날씨가 좋네요.[/ko]"), "ko")
        self.assertEqual(detect_lang_tag("今天学会了안녕하세요。"), "zh+ko")
        self.assertEqual(normalize_text_for_larynx("2026년 5월입니다."), "2026년 5월입니다.")

        _cleaned, runs = _parse_language_runs("今天去[ko]서울역[/ko]坐车。")
        self.assertIn(("ko", "서울역"), [(lang, txt.strip()) for lang, txt in runs if isinstance(txt, str)])

        kb15 = get_default_multilingual_kb()
        self.assertIsNotNone(kb15)

        with patch("exp_20_pybot_larynx.multilingual.renderer.apply_clone_to_control") as mock_clone:
            y_ko, _c1, m_ko = synthesize_multilingual_native("안녕하세요, 오늘 날씨가 정말 좋네요.", knowledge=kb15, seed=2026)
            y_mix, _c2, m_mix = synthesize_multilingual_native(
                "今天去서울역，她笑着说了声[ko]감사합니다[/ko]。",
                knowledge=kb15,
                seed=2026,
            )
            self.assertEqual(mock_clone.call_count, 0)

        self.assertGreater(m_ko["n_phones_by_lang"].get("ko", 0), 0)
        self.assertGreater(m_mix["n_phones_by_lang"].get("zh", 0), 0)
        self.assertGreater(m_mix["n_phones_by_lang"].get("ko", 0), 0)
        self.assertTrue(check_wav_sanity(y_ko, SR, expected_sr=SR)["ok"])
        self.assertTrue(check_wav_sanity(y_mix, SR, expected_sr=SR)["ok"])

    def test_stage15_kb_coverage_and_zero_zh_en_ja_regression(self) -> None:
        self.assertTrue(SF_NATIVE_KO_KB_PATH.is_file(), f"Missing {SF_NATIVE_KO_KB_PATH}")
        size_mb = os.path.getsize(SF_NATIVE_KO_KB_PATH) / (1024.0 * 1024.0)
        self.assertLess(size_mb, 75.0)
        with np.load(SF_NATIVE_KO_KB_PATH, allow_pickle=False) as d:
            self.assertIn("ctx_pns_cep", d)
            self.assertIn("ipa_shared_cep", d)

        kb14 = get_sf_native_multilingual_kb(SF_NATIVE_JA_KB_PATH)
        kb15 = get_default_multilingual_kb()
        self.assertIsNotNone(kb14)
        self.assertIsNotNone(kb15)

        ko_probes = [
            "오늘 날씨가 정말 좋네요.",
            "서울에서 부산까지 기차로 가요.",
            "잠시만 기다려 주세요.",
            "도서관에서 조용히 공부해요.",
            "이 지하철은 강남역에 서나요?",
        ]
        fb_rates: list[float] = []
        for idx, txt in enumerate(ko_probes):
            y, _ctrl, meta = synthesize_multilingual_native(f"[ko]{txt}[/ko]", knowledge=kb15, seed=2026 + idx)
            self.assertTrue(check_wav_sanity(y, SR, expected_sr=SR)["ok"], txt)
            dp_rates = [float(d["ko_fallback_rate"]) for d in meta.get("dp_stats", []) if "ko_fallback_rate" in d]
            self.assertTrue(len(dp_rates) > 0, txt)
            fb_rates.extend(dp_rates)
        self.assertLess(float(np.mean(fb_rates)), 0.05)

        probes = [
            "今天天气真好，我们去公园散步吧。",
            "地铁刚过江的时候，手机信号突然变弱了。",
            "The morning train arrived right on time at the central station.",
            "She left her notebook on the wooden desk beside the open window.",
            "[ja]東京から大阪まで新幹線で行きます。[/ja]",
            "[ja]明日の会議は何時からですか？[/ja]",
        ]
        for txt in probes:
            y14, c14, _ = synthesize_multilingual_native(txt, knowledge=kb14, seed=2026)
            y15, c15, _ = synthesize_multilingual_native(txt, knowledge=kb15, seed=2026)
            self.assertEqual(len(y14), len(y15))
            lsd_db = float(np.mean(np.sqrt(np.mean((8.685889638065035 * (c14.log_env - c15.log_env)) ** 2, axis=1))))
            self.assertLess(lsd_db, 0.05, f"Stage 15 regressed on {txt}: {lsd_db:.4f} dB")

    def test_sf_s13_ko_profile_and_xling_clone_path(self) -> None:
        self.assertTrue(SF_S13_KO_PROFILE_PATH.is_file(), f"Missing {SF_S13_KO_PROFILE_PATH}")
        self.assertTrue(SF_S13_KO_POOL_PATH.is_file(), f"Missing {SF_S13_KO_POOL_PATH}")
        src_ko = load_sf_s13_source_profile("ko")
        self.assertEqual(src_ko.profile_id, "sf_s13_ko")
        pool = load_voiced_pool(SF_S13_KO_POOL_PATH)
        self.assertIsNotNone(pool)
        self.assertGreater(len(pool["next_idx"]), 100)

        kb15 = get_default_multilingual_kb()
        bz_prof = load_base_speaker_profile()
        y_cl, _c, meta = synthesize_multilingual_native(
            "[ko]새로 산 책이 아주 재미있어요. 내일은 도서관에 가요.[/ko]",
            knowledge=kb15,
            target_profile=bz_prof,
            xling_clone=True,
            target_enroll_lang="zh",
            seed=2026,
        )
        self.assertGreater(meta["projections"], 0)
        self.assertTrue(check_wav_sanity(y_cl, SR, expected_sr=SR)["ok"])


if __name__ == "__main__":
    unittest.main()
