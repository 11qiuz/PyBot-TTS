"""Unit tests for pure-DSP cross-lingual seam metrics."""
from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.judge.seam_metrics import seam_metrics  # noqa: E402


class TestJudgeSeamMetrics(unittest.TestCase):
    def test_step_in_level_and_f0(self) -> None:
        sr = 24000
        t1 = np.arange(int(0.5 * sr), dtype=np.float64) / sr
        t2 = np.arange(int(0.5 * sr), dtype=np.float64) / sr
        f0_1 = 200.0
        f0_2 = f0_1 * (2.0 ** (2.0 / 12.0))  # +2 semitones
        # Amp ratio 2.0 -> +6.02 dB
        seg1 = 0.20 * np.sin(2.0 * math.pi * f0_1 * t1) + 0.05 * np.sin(4.0 * math.pi * f0_1 * t1)
        seg2 = 0.40 * np.sin(2.0 * math.pi * f0_2 * t2) + 0.10 * np.sin(4.0 * math.pi * f0_2 * t2)
        wav = np.concatenate([seg1, seg2])

        res = seam_metrics(wav, sr, [0.5])
        self.assertEqual(res["n_switches"], 1)
        self.assertAlmostEqual(res["level_jumps_db"][0], 6.0206, delta=1.0)
        self.assertAlmostEqual(res["f0_jumps_st"][0], 2.0, delta=0.5)
        self.assertGreater(res["seam_mcd_p90"], 0.0)

    def test_continuous_tone_small_jump(self) -> None:
        sr = 24000
        t = np.arange(sr, dtype=np.float64) / sr
        wav = 0.25 * np.sin(2.0 * math.pi * 220.0 * t)
        res = seam_metrics(wav, sr, [0.5])
        self.assertEqual(res["n_switches"], 1)
        self.assertLess(res["level_jumps_db"][0], 0.5)
        self.assertLess(res["f0_jumps_st"][0], 0.2)
        self.assertLess(res["mcd_jumps_db"][0], 0.5)


if __name__ == "__main__":
    unittest.main()
