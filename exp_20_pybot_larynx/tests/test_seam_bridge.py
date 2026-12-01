"""Unit tests for Stage 13 cross-lingual seam bridging (P1a)."""
from __future__ import annotations

import unittest

import numpy as np

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.multilingual import (
    DEFAULT_SEAM_PARAMS,
    SeamParams,
    synthesize_multilingual_native,
)
from exp_v5_eval.metrics import check_wav_sanity
from tools.judge.seam_metrics import seam_metrics


def _run_level_gap_db(ctrl, events) -> float:
    zh_vals, en_vals = [], []
    n_fr = len(ctrl.voiced)
    for ev in events:
        if ev.is_pause:
            continue
        s = max(0, int(ev.start_fr))
        e = min(n_fr, int(ev.end_fr))
        if e <= s:
            continue
        vm = np.asarray(ctrl.voiced[s:e], dtype=bool)
        if not np.any(vm):
            continue
        fr_db = 10.0 * np.log10(np.mean(np.exp(2.0 * ctrl.log_env[s:e][vm]), axis=-1) + 1e-18)
        if ev.lang == "zh":
            zh_vals.extend(fr_db.tolist())
        elif ev.lang == "en":
            en_vals.extend(fr_db.tolist())
    return abs(float(np.median(zh_vals)) - float(np.median(en_vals)))


class TestSeamBridge(unittest.TestCase):
    def test_backward_compatibility_disabled(self) -> None:
        txt = "这个 API 的 latency 明显降低了。"
        w_none, c_none, _ = synthesize_multilingual_native(txt, seam_params=None, seed=101)
        w_off, c_off, _ = synthesize_multilingual_native(
            txt, seam_params=SeamParams(enabled=False), seed=101
        )
        self.assertTrue(np.allclose(w_none, w_off, atol=1e-12))
        self.assertTrue(np.allclose(c_none.f0_hz, c_off.f0_hz, atol=1e-12))
        self.assertTrue(np.allclose(c_none.log_env, c_off.log_env, atol=1e-12))

    def test_monolingual_bit_identity_under_default_seam_params(self) -> None:
        for idx, txt in enumerate(
            [
                "今天天气很适合出门散步。",
                "Local synthesis engines should never alter pure English controls.",
            ]
        ):
            w0, c0, _ = synthesize_multilingual_native(txt, seam_params=None, seed=200 + idx)
            w1, c1, _ = synthesize_multilingual_native(
                txt, seam_params=DEFAULT_SEAM_PARAMS, seed=200 + idx
            )
            self.assertEqual(float(np.max(np.abs(w0 - w1))), 0.0)
            self.assertEqual(float(np.max(np.abs(c0.f0_hz - c1.f0_hz))), 0.0)
            self.assertEqual(float(np.max(np.abs(c0.log_env - c1.log_env))), 0.0)

    def test_code_switch_reduces_gap_and_stays_clean(self) -> None:
        txt = "这个 API 的 latency 明显降低了百分之三十。"
        w0, c0, m0 = synthesize_multilingual_native(
            txt, seam_params=None, return_events=True, seed=303
        )
        w1, c1, m1 = synthesize_multilingual_native(
            txt, seam_params=DEFAULT_SEAM_PARAMS, return_events=True, seed=303
        )
        info = check_wav_sanity(w1, SR, expected_sr=SR)
        self.assertTrue(info["ok"], f"wav sanity failed: {info}")
        self.assertTrue(np.all(np.isfinite(w1)))
        self.assertTrue(np.all(np.isfinite(c1.log_env)))
        self.assertTrue(np.all(np.isfinite(c1.f0_hz)))

        gap0 = _run_level_gap_db(c0, m0["events"])
        gap1 = _run_level_gap_db(c1, m1["events"])
        self.assertLess(gap1, gap0 * 0.5)

        evs = [e for e in m1["events"] if not e.is_pause]
        sw = [float(b.start_fr) * 0.005 for a, b in zip(evs[:-1], evs[1:]) if a.lang != b.lang and int(b.start_fr) - int(a.end_fr) < 6]
        sm0 = seam_metrics(w0, SR, sw)
        sm1 = seam_metrics(w1, SR, sw)
        self.assertLess(sm1["seam_level_db_p90"], sm0["seam_level_db_p90"])
        if sm0["seam_f0_st_p90"] is not None and sm1["seam_f0_st_p90"] is not None:
            self.assertLessEqual(sm1["seam_f0_st_p90"], sm0["seam_f0_st_p90"])


if __name__ == "__main__":
    unittest.main()
