"""Unit tests for the unvoiced quantile calibration in `uv_quantile`."""
from __future__ import annotations

import unittest

import numpy as np

from exp_20_pybot_larynx import N_FFT, SR
from exp_20_pybot_larynx.clone.uv_quantile import (
    HIGH_HZ,
    LOW_HZ,
    UnvoicedQuantiles,
    calibrate,
    frame_ratio_db,
    unvoiced_ratios,
)
from exp_20_pybot_larynx.larynx.synth import LarynxControl

HZ = np.fft.rfftfreq(N_FFT, 1.0 / SR)


def _synthetic_control(n_frames: int = 60) -> LarynxControl:
    """Alternating voiced and unvoiced frames with a broad, finite envelope."""
    rng = np.random.default_rng(7)
    env = -6.0 + 0.4 * rng.standard_normal((n_frames, len(HZ)))
    # Give fricative frames a strong high band so the ratio is well defined.
    env[::3, (HZ >= HIGH_HZ[0]) & (HZ < HIGH_HZ[1])] += 2.0
    voiced = np.zeros(n_frames, bool)
    voiced[1::3] = True
    f0 = np.where(voiced, 140.0, 0.0)
    bap = np.full((n_frames, 6), 0.4)
    return LarynxControl(f0_hz=f0, voiced=voiced, log_env=env, bap=bap, n_samples=n_frames * 240)


def _band_mean(env: np.ndarray, band: tuple[float, float]) -> np.ndarray:
    return np.exp(2.0 * env[:, (HZ >= band[0]) & (HZ < band[1])]).mean(axis=1)


class QuantileMapTests(unittest.TestCase):
    def test_delta_points_from_synthesis_to_target_distribution(self):
        rng = np.random.default_rng(11)
        synth = 18.0 + 4.0 * rng.standard_normal(400)   # too much high-band energy
        real = 8.0 + 3.0 * rng.standard_normal(400)
        quantiles = UnvoicedQuantiles.fit(synth, real)
        corrected = synth + quantiles.delta_db(synth)
        self.assertLess(float(np.median(corrected)), float(np.median(synth)))
        self.assertAlmostEqual(float(np.median(corrected)), float(np.median(real)), delta=1.5)

    def test_identical_distributions_need_no_change(self):
        rng = np.random.default_rng(13)
        values = 10.0 + 2.0 * rng.standard_normal(300)
        quantiles = UnvoicedQuantiles.fit(values, values)
        self.assertLess(float(np.max(np.abs(quantiles.delta_db(values)))), 1e-6)

    def test_round_trip_through_json(self):
        rng = np.random.default_rng(17)
        quantiles = UnvoicedQuantiles.fit(20.0 + rng.standard_normal(200), 12.0 + rng.standard_normal(200))
        restored = UnvoicedQuantiles.from_dict(quantiles.to_dict())
        probe = np.array([8.0, 14.0, 22.0])
        np.testing.assert_allclose(quantiles.delta_db(probe), restored.delta_db(probe))


class CalibrateTests(unittest.TestCase):
    def test_only_unvoiced_high_band_changes(self):
        ctrl = _synthetic_control()
        rng = np.random.default_rng(19)
        synth = unvoiced_ratios(ctrl.log_env, ctrl.voiced, HZ)
        real = synth - 7.0 + rng.standard_normal(synth.size)
        quantiles = UnvoicedQuantiles.fit(synth, real)
        out, diag = calibrate(ctrl, quantiles, strength=1.0)

        np.testing.assert_array_equal(out.voiced, ctrl.voiced)
        np.testing.assert_array_equal(out.f0_hz, ctrl.f0_hz)
        np.testing.assert_array_equal(out.bap, ctrl.bap)
        # Voiced frames are untouched, so the whole envelope stays bit-identical there.
        np.testing.assert_array_equal(out.log_env[ctrl.voiced], ctrl.log_env[ctrl.voiced])
        self.assertGreater(diag["changed_frames"], 0)

        # The taper removes the correction below 2.6 kHz: clear low band is preserved.
        low_before = _band_mean(ctrl.log_env[~ctrl.voiced], LOW_HZ)
        low_after = _band_mean(out.log_env[~ctrl.voiced], LOW_HZ)
        np.testing.assert_allclose(low_after, low_before, rtol=1e-9)
        # Fricative high band should follow the target's lower level.
        high_before = _band_mean(ctrl.log_env[~ctrl.voiced], HIGH_HZ)
        high_after = _band_mean(out.log_env[~ctrl.voiced], HIGH_HZ)
        self.assertLess(float(np.mean(high_after)), float(np.mean(high_before)))

    def test_zero_strength_is_identity(self):
        ctrl = _synthetic_control()
        rng = np.random.default_rng(23)
        synth = unvoiced_ratios(ctrl.log_env, ctrl.voiced, HZ)
        quantiles = UnvoicedQuantiles.fit(synth, synth - 9.0 + rng.standard_normal(synth.size))
        out, diag = calibrate(ctrl, quantiles, strength=0.0)
        np.testing.assert_array_equal(out.log_env, ctrl.log_env)
        self.assertEqual(diag["changed_frames"], 0)

    def test_calibration_is_deterministic(self):
        ctrl = _synthetic_control()
        rng = np.random.default_rng(29)
        synth = unvoiced_ratios(ctrl.log_env, ctrl.voiced, HZ)
        quantiles = UnvoicedQuantiles.fit(synth, synth - 5.0 + rng.standard_normal(synth.size))
        first, _ = calibrate(ctrl, quantiles, strength=0.6)
        second, _ = calibrate(ctrl, quantiles, strength=0.6)
        np.testing.assert_array_equal(first.log_env, second.log_env)

    def test_frame_ratio_matches_band_definition(self):
        env = np.zeros((3, len(HZ)))
        env[:, (HZ >= LOW_HZ[0]) & (HZ < LOW_HZ[1])] = np.log(0.5)
        env[:, (HZ >= HIGH_HZ[0]) & (HZ < HIGH_HZ[1])] = np.log(0.5)
        ratio = frame_ratio_db(env, HZ)
        width_low = int(np.count_nonzero((HZ >= LOW_HZ[0]) & (HZ < LOW_HZ[1])))
        width_high = int(np.count_nonzero((HZ >= HIGH_HZ[0]) & (HZ < HIGH_HZ[1])))
        np.testing.assert_allclose(ratio, 10.0 * np.log10(width_high / width_low), rtol=1e-12)


if __name__ == "__main__":
    unittest.main()
