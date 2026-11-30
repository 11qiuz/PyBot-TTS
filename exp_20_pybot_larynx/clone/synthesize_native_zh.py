"""Render unseen Mandarin text with the frozen BZNSYP native-voice calibration."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from exp_20_pybot_larynx import EXP_DIR, SR
from exp_20_pybot_larynx.clone.probe_zh_control_calibration import (
    change_controls,
    correction,
)
from exp_20_pybot_larynx.clone.probe_zh_spectral_calibration import apply_calibration
from pybot_webui import engine

PROFILE = EXP_DIR / "acoustics" / "native_zh_calibration.npz"


class NativeMandarinRenderer(engine.LarynxStudioEngine):
    """Reusable source- and output-calibrated renderer for the native Mandarin voice."""

    def __init__(self, profile=PROFILE):
        super().__init__()
        with np.load(profile, allow_pickle=False) as p:
            self._source = {
                k: p["source_" + k] for k in ("mean", "std", "centers", "coef")
            }
            self._source_gains = tuple(p["source_gains"].tolist())
            self._eq = {k: p["eq_" + k] for k in ("mean", "std", "centers", "local")}
            self._eq_gain = float(p["eq_gain"])

    def _render_larynx_v2(self, control, **kwargs):
        delta = correction(control, self._source)
        calibrated = change_controls(control, delta, *self._source_gains)
        return super()._render_larynx_v2(calibrated, **kwargs)

    def render(self, text):
        """Return 24 kHz mono samples for a native, uncloned Mandarin utterance."""
        clip = self.synthesize_segment(text)
        if not clip.n_zh or clip.n_en:
            raise ValueError("This calibrated voice requires Mandarin text.")
        wave = apply_calibration(
            clip.samples, self._eq, mode="local", strength=self._eq_gain
        )
        if not len(wave) or not np.isfinite(wave).all() or np.max(np.abs(wave)) <= 1e-6:
            raise ValueError("Synthesis returned invalid or silent audio.")
        # PCM16 export needs headroom even when a new text peaks higher after EQ.
        return wave / max(1.0, np.max(np.abs(wave)) / 0.98)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    samples = NativeMandarinRenderer().render(args.text)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(engine.encode_wav_bytes(samples, sr=SR))
    print(f"{args.out} ({len(samples) / SR:.2f} s, {SR} Hz, mono PCM16)")


if __name__ == "__main__":
    main()
