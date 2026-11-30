"""Generate English speech from text using a saved reader profile and phone calibration.

Example, from the repository root:
python -m exp_20_pybot_larynx.clone.synthesize_arctic_phone --speaker bdl --output demo.wav "What did you hear?"
"""

from __future__ import annotations

import argparse
import hashlib
from dataclasses import replace
from pathlib import Path
import zlib

from exp_20_pybot_larynx.clone import bilingual_id_common as data
from exp_20_pybot_larynx.clone.probe_arctic_phone import CASES, PhoneModel
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import load_json
from exp_20_pybot_larynx.clone.profile import VoiceCloneProfile
from pybot_webui import engine


def synthesize(text, speaker, model_dir=None, studio=None):
    """Return 24 kHz PCM16 WAV bytes. Only fitted profiles and synthesis assets are read."""
    if speaker not in data.SPEAKERS:
        raise ValueError(f"Unknown speaker {speaker!r}")
    if not text.strip():
        raise ValueError("Enter English text to synthesize")
    path = Path(model_dir) if model_dir else data.OUT.parent / "arctic_label_bank"
    choice = load_json(path / "locked.json")
    profile_file = path / f"{speaker}_n200.json"
    if not profile_file.is_file():
        profile_file = data.OUT / "profiles" / f"{speaker}_n200.json"
    profile_bytes = profile_file.read_bytes()
    profile = VoiceCloneProfile.from_json(profile_bytes.decode("utf8"))
    slot = "arctic_" + hashlib.sha256(profile_bytes).hexdigest()[:32]
    if studio is None:
        studio = engine.LarynxStudioEngine()
    studio.ensure_ready()
    # Two fitted readers can share a Studio without overwriting each other's profile.
    with studio._clone_lock:
        studio._clone_profiles.setdefault(slot, replace(profile, profile_id=slot))
    if choice.get("kind") == "published_labels":
        from exp_20_pybot_larynx.clone.probe_arctic_label_bank import OUTPUT_MODES, LabeledBank, generate

        selected = choice["selected"]
        bank = LabeledBank.load(path / f"test_{speaker}_bank.npz")
        if selected in OUTPUT_MODES:
            model = None
            output_model = PhoneModel.load(path / f"test_{speaker}_output.npz")
        else:
            model = PhoneModel.load(path / f"test_{speaker}_reg.npz")
            output_model = None

        def transform(control, spans):
            return generate(control, spans, model, bank, [selected], output_model)[selected]
    else:
        mode, source, strength = CASES[choice["selected"]]
        model = PhoneModel.load(path / f"test_{speaker}_{mode}.npz")

        def transform(control, spans):
            return model.apply(control, spans, source, strength)

    encoded = text.encode("utf8")
    clip = studio.synthesize_segment(
        text, {"seed": zlib.crc32(encoded) % 1_000_000, "clone_profile_id": slot},
        clip_id=hashlib.sha256(encoded).hexdigest()[:16], english_phone_transform=transform,
    )
    return clip.wav_bytes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("text")
    parser.add_argument("--speaker", choices=data.SPEAKERS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path)
    args = parser.parse_args()
    result = synthesize(args.text, args.speaker, args.model_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(result)
