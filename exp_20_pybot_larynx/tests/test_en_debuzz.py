"""Unit tests for Stage 13 English debuzzing, F0 smoothing, BAP, and seam level balance."""
from __future__ import annotations

import unittest

import numpy as np

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone import extract_clone_profile
from exp_20_pybot_larynx.multilingual import (
    DEFAULT_SEAM_PARAMS,
    synthesize_multilingual_native,
)
from exp_20_pybot_larynx.multilingual.schema import lookup_ipa_info, strip_allophone_suffix
from exp_v5_eval.metrics import check_wav_sanity


def _adjacent_df0_st(ctrl) -> np.ndarray:
    vm = np.asarray(ctrl.voiced, dtype=bool) & (np.asarray(ctrl.f0_hz, dtype=np.float64) > 40.0)
    idx_v = np.flatnonzero(vm)
    if len(idx_v) < 2:
        return np.zeros(0, dtype=np.float64)
    adj = idx_v[1:] == (idx_v[:-1] + 1)
    if not np.any(adj):
        return np.zeros(0, dtype=np.float64)
    return np.abs(12.0 * np.log2(ctrl.f0_hz[idx_v[1:][adj]] / ctrl.f0_hz[idx_v[:-1][adj]]))


class TestEnDebuzz(unittest.TestCase):
    def test_pure_en_f0_smooth_bap_and_no_voicing_holes(self) -> None:
        txt = "David bought a bright blue bicycle and rode down the gravel road behind the garden."
        wav, ctrl, meta = synthesize_multilingual_native(txt, return_events=True, seed=2026)
        self.assertTrue(check_wav_sanity(wav, SR, expected_sr=SR)["ok"])

        df0 = _adjacent_df0_st(ctrl)
        self.assertGreater(len(df0), 20)
        self.assertLessEqual(float(np.max(df0)), 0.92)
        self.assertEqual(int(np.sum(df0 > 1.0)), 0)

        n_fr = len(ctrl.voiced)
        voiced_phone_mask = np.zeros(n_fr, dtype=bool)
        for ev in meta["events"]:
            if ev.is_pause:
                continue
            pa = max(0, int(ev.start_fr))
            pb = min(n_fr, int(ev.end_fr))
            if pb > pa and lookup_ipa_info(strip_allophone_suffix(ev.ipa)).voiced:
                voiced_phone_mask[pa:pb] = True

        vm = np.asarray(ctrl.voiced, dtype=bool) & (np.asarray(ctrl.f0_hz, dtype=np.float64) > 40.0)
        inv_i = (~vm).astype(np.int8)
        dv = np.diff(np.pad(inv_i, (1, 1)))
        holes = [
            (int(s), int(e))
            for s, e in zip(np.flatnonzero(dv == 1), np.flatnonzero(dv == -1))
            if 1 <= (e - s) <= 2 and s > 0 and e < n_fr and vm[s - 1] and vm[e] and bool(np.all(voiced_phone_mask[s:e]))
        ]
        self.assertEqual(holes, [])

        bap_med = np.median(ctrl.bap[vm], axis=0)
        for band_idx, min_val in ((3, 0.72), (4, 0.84), (5, 0.90)):
            self.assertGreaterEqual(float(bap_med[band_idx]), min_val)

    def test_pure_zh_keeps_mandarin_bap_target(self) -> None:
        txt = "今天下午我们一起去公园散步，顺便喝杯咖啡吧。"
        wav, ctrl, _ = synthesize_multilingual_native(txt, seed=2026)
        self.assertTrue(check_wav_sanity(wav, SR, expected_sr=SR)["ok"])
        vm = np.asarray(ctrl.voiced, dtype=bool) & (np.asarray(ctrl.f0_hz, dtype=np.float64) > 40.0)
        bap_med = np.median(ctrl.bap[vm], axis=0)
        self.assertLess(float(bap_med[3]), 0.72)
        self.assertLess(float(bap_med[4]), 0.83)
        self.assertLess(float(bap_med[5]), 0.89)

    def test_code_switch_coffee_shop_level_balance(self) -> None:
        txt = "楼下新开的那家 coffee shop 味道还不错。"
        wav, ctrl, meta = synthesize_multilingual_native(
            txt, seam_params=DEFAULT_SEAM_PARAMS, return_events=True, seed=2026
        )
        self.assertTrue(check_wav_sanity(wav, SR, expected_sr=SR)["ok"])
        n_fr = len(ctrl.voiced)
        zh_db, en_db, en_open_db = [], [], []
        for ev in meta["events"]:
            if ev.is_pause:
                continue
            s = max(0, int(ev.start_fr))
            e = min(n_fr, int(ev.end_fr))
            vm = np.asarray(ctrl.voiced[s:e], dtype=bool)
            if not np.any(vm):
                continue
            fr_db = 10.0 * np.log10(np.mean(np.exp(2.0 * ctrl.log_env[s:e][vm]), axis=-1) + 1e-18)
            if ev.lang == "zh":
                zh_db.extend(fr_db.tolist())
            elif ev.lang == "en":
                en_db.extend(fr_db.tolist())
                if ev.phone_key == "en:ɑ":
                    en_open_db.extend(fr_db.tolist())
        self.assertTrue(zh_db and en_db and en_open_db)
        self.assertLessEqual(abs(float(np.percentile(en_db, 75)) - float(np.percentile(zh_db, 75))), 1.5)
        self.assertLessEqual(float(np.median(en_open_db)) - float(np.median(zh_db)), 3.0)
        self.assertLessEqual(float(np.max(en_open_db)) - float(np.max(zh_db)), 1.5)

    def test_cloned_xling_en_f0_continuity_and_sanity(self) -> None:
        refs = [
            synthesize_multilingual_native(s, seed=70 + i)[0]
            for i, s in enumerate(
                [
                    "今天天气真好，我们一起去公园散步。",
                    "声带激励和共鸣腔特性决定音色特征。",
                    "系统可以在本地稳定运行并保持自然度。",
                ]
            )
        ]
        tgt = extract_clone_profile(refs, name="debuzz_tgt", profile_id="debuzz_tgt", orig_sr_hint=SR)
        wav, ctrl, _ = synthesize_multilingual_native(
            "David bought a bright blue bicycle and rode down the gravel road behind the garden.",
            seam_params=DEFAULT_SEAM_PARAMS,
            target_profile=tgt,
            xling_clone=True,
            target_enroll_lang="zh",
            seed=412,
        )
        self.assertTrue(check_wav_sanity(wav, SR, expected_sr=SR)["ok"])
        df0 = _adjacent_df0_st(ctrl)
        self.assertGreater(len(df0), 20)
        self.assertLessEqual(float(np.max(df0)), 0.95)
        self.assertEqual(int(np.sum(df0 > 1.0)), 0)


if __name__ == "__main__":
    unittest.main()
