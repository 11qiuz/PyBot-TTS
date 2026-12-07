from dataclasses import replace
import unittest

import numpy as np

from exp_20_pybot_larynx import N_BAP
from exp_20_pybot_larynx.arbiter import NEPER_TO_DB
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.multilingual.schema import PhoneEvent
from exp_20_pybot_larynx.multilingual.vowel_hiatus import prepare_english_hiatus, preserve_english_hiatus


class TestEnglishHiatus(unittest.TestCase):
    def setUp(self):
        n = 64
        self.source = LarynxControl(np.full(n, 140.0), np.ones(n, bool), np.zeros((n, 9)),
                                    np.zeros((n, N_BAP)), n_fft=16)
        self.left = PhoneEvent("aɪ", "AY", "en", "en:AY", 0, 10, 30, word_id="w1", is_vowel=True)
        self.right = PhoneEvent("i", "IY", "en", "en:IY", 1, 30, 50, word_id="w1", is_vowel=True)
        self.events = [self.left, self.right]

    def test_level_dip_is_bounded_and_only_between_nuclei(self):
        self.source.log_env[[3, 29, 30, 56]] -= np.array([12, 15, 7, 11])[:, None] / NEPER_TO_DB
        out = prepare_english_hiatus(self.source, self.events)
        gain = (out.log_env - self.source.log_env) * NEPER_TO_DB
        expected = np.zeros(len(gain))
        expected[[29, 30]] = [9, 5]
        np.testing.assert_allclose(gain, np.broadcast_to(expected[:, None], gain.shape), atol=1e-10)
        np.testing.assert_array_equal(out.f0_hz, self.source.f0_hz)

    def test_fast_clone_shape_is_attenuated_without_erasing_native_movement(self):
        frames = np.arange(len(self.source.voiced))
        self.source.log_env[:, 3] = (-1.0) ** frames * 0.7
        clone = self.source.copy()
        clone.log_env[:, 3] += (-1.0) ** frames * 0.5 + 1.2
        before = clone.log_env.copy()
        out = preserve_english_hiatus(self.source, clone, self.events)
        np.testing.assert_array_equal(out.log_env[:10], before[:10])
        np.testing.assert_array_equal(out.log_env[50:], before[50:])
        np.testing.assert_array_equal(clone.log_env, before)
        np.testing.assert_array_equal(out.bap, clone.bap)
        np.testing.assert_array_equal(out.f0_hz, clone.f0_hz)
        # Frequency contrast cancels the gain used to keep per-frame filter power.
        moved = out.log_env[20:40] - self.source.log_env[20:40]
        contrast = moved[:, 3] - moved[:, 0]
        self.assertAlmostEqual(float(np.mean(contrast)), 1.2, places=5)
        self.assertAlmostEqual(float(np.ptp(contrast)), 0.5, delta=1e-4)
        weights = np.array([1] + [2] * 7 + [1])
        np.testing.assert_allclose(np.exp(2 * out.log_env) @ weights, np.exp(2 * before) @ weights)

    def test_skip_cross_word_unstressed_foreign_and_interrupted_vowels(self):
        for changes in ({"word_id": "w2"}, {"lang": "ja"}, {"prosody_tag": 0},
                        {"is_vowel": False}, {"start_fr": 31}):
            with self.subTest(**changes):
                events = [self.left, replace(self.right, **changes)]
                self.assertIs(preserve_english_hiatus(self.source, self.source, events), self.source)
        self.source.voiced[30] = False
        self.assertIs(preserve_english_hiatus(self.source, self.source, self.events), self.source)
        self.assertIs(prepare_english_hiatus(self.source, self.events), self.source)

    def test_renderer_defaults_to_original_and_fades_with_clone_strength(self):
        from exp_20_pybot_larynx.clone.xling_profile import apply_xling_clone_to_control, load_sf_s13_source_profile
        from exp_20_pybot_larynx.multilingual.renderer import (
            SF_EN_P4_KB_PATH, build_multilingual_native_utterance, get_coherent_phasor_for_base, synthesize_multilingual_native,
        )

        text = "The hyena."
        target = load_sf_s13_source_profile("en")
        args = dict(target_profile=target, xling_clone=True, target_enroll_lang="en")
        use_sf_en_p4 = SF_EN_P4_KB_PATH.is_file()
        native, meta = build_multilingual_native_utterance(text, return_events=True)
        original, _, _ = apply_xling_clone_to_control(
            native, meta["events"], target, strength=0.9, target_enroll_lang="en",
            base_coherent_phasor=get_coherent_phasor_for_base("sf", use_sf_en_p4=use_sf_en_p4),
            use_sf_en_p4=use_sf_en_p4,
        )
        _, default, _ = synthesize_multilingual_native(text, **args)
        np.testing.assert_array_equal(default.log_env, original.log_env)
        _, active, _ = synthesize_multilingual_native(text, protect_english_hiatus=True, **args)
        self.assertGreater(float(np.max(np.abs(active.log_env - default.log_env))), 0.01)
        for strength, tolerance in [(0.0, 0.0), (1e-5, 2e-5)]:
            with self.subTest(strength=strength):
                _, off, _ = synthesize_multilingual_native(text, clone_strength=strength, **args)
                _, on, _ = synthesize_multilingual_native(
                    text, clone_strength=strength, protect_english_hiatus=True, **args,
                )
                self.assertLessEqual(float(np.max(np.abs(on.log_env - off.log_env))), tolerance)
