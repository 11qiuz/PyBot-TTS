"""Render the calibrated native LJSpeech English voice from text."""
from __future__ import annotations

import argparse
from pathlib import Path
import zlib

from exp_20_pybot_larynx import EXP_DIR
from exp_20_pybot_larynx.clone.lj_context_templates import fitted_context_control
from exp_20_pybot_larynx.clone.lj_spectral_calibration import Calibration, native_input
from exp_20_pybot_larynx.clone.probe_lj_spectral_calibration import normalized
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from pybot_webui.engine import encode_wav_bytes
from pybot_webui.splitter import detect_lang_tag


def render(text, seed=None):
    text = text.strip()
    if detect_lang_tag(text) != "en":
        raise ValueError("Expected English text for the native LJSpeech voice.")
    if seed is None:
        seed = zlib.crc32(text.encode("utf8"))
    control, plans = native_input(text, seed)
    model = Calibration.load(EXP_DIR / "samples" / "lj_spectral_calibration" / "context_model.npz")
    final = fitted_context_control(text, control, plans, model, strength=.7, level_strength=.7)
    return encode_wav_bytes(normalized(synthesize_larynx_v2(final, seed=seed)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    wav = render(args.text)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(wav)
