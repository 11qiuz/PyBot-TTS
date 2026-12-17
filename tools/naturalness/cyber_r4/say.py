"""Write Mandarin narration or a local voice conversion to a 24 kHz WAV."""

from __future__ import annotations

import argparse
import os
import tempfile
import wave
from pathlib import Path

import numpy as np

from pybot_cyber_larynx.dialogue import DialogueVoice, STYLES

DEV_VOICES = ("welt", "ssb0073", "ssb0005", "sparkle")


def write_wave(path: Path, samples: np.ndarray, sr: int) -> None:
    """Atomically publish mono PCM24. Reject invalid floats before opening any file."""
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim != 1 or len(x) == 0 or not np.isfinite(x).all():
        raise ValueError("Expected a nonempty finite mono signal")
    if sr != 24000 or path.suffix.lower() != ".wav":
        raise ValueError("Use a .wav destination and the native 24 kHz sampling rate")
    pcm = np.rint(x * (1 << 23)).clip(-(1 << 23), (1 << 23) - 1).astype("<i4")
    packed = pcm.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".wav.tmp", delete=False) as file:
        tmp = Path(file.name)
    try:
        with wave.open(str(tmp), "wb") as stream:
            stream.setparams((1, 3, sr, 0, "NONE", "not compressed"))
            stream.writeframes(packed)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def main(
    argv=None, *, voice_factory=DialogueVoice, styles=STYLES, read=None,
    presets=("clear_speech", "max_likeness"),
) -> None:
    """Run one edition of the local CLI. The first style and preset are its defaults."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("text", help="Mandarin text with punctuation")
    p.add_argument("-o", "--output", type=Path, required=True)
    p.add_argument(
        "--style",
        choices=(*styles, "exchange"),
        help="Native narrator only. For exchange, put each turn on a new line.",
    )
    p.add_argument("--rate", type=float, help="Native narrator only, higher means faster")
    voice = p.add_mutually_exclusive_group()
    voice.add_argument("--dev-voice", choices=DEV_VOICES, help="Reproduce a DEV voice locally")
    voice.add_argument(
        "--reference",
        type=Path,
        action="append",
        help="One or more reference WAVs. Repeat the flag for each file.",
    )
    p.add_argument(
        "--preset",
        choices=presets,
        help=f"Clone only, defaults to {presets[0]} here",
    )
    p.add_argument("--seed", type=int, default=2026)
    args = p.parse_args(argv)
    if args.seed < 0:
        p.error("Use a nonnegative seed")
    if not args.text.strip() or not any(c.isalnum() for c in args.text):
        p.error("Enter a Mandarin sentence")
    path = args.output.resolve()
    refs = [file.resolve() for file in (args.reference or [])]
    if path in refs:
        p.error("Output must be different from the reference")
    if any(not f.is_file() or f.suffix.lower() != ".wav" for f in refs):
        p.error("Check the paths to the reference WAV files")
    clone = bool(args.dev_voice or refs)
    if clone and (args.style or args.rate is not None):
        p.error("The clone uses the enrollment's own speaking rate and style")
    if not clone and args.preset:
        p.error("Select a reference or DEV voice to use a cloning preset")
    try:
        if clone:
            from pybot_cyber_larynx import CyberLarynxStudio

            studio = CyberLarynxStudio()
            identity = studio.enroll("reference", refs) if refs else studio.enroll_dev(args.dev_voice)
            result = studio.speak(
                args.text.strip(),
                voice=identity,
                seed_idx=args.seed - 2026,
                preset=args.preset or presets[0],
            )
        else:
            result = (read or narrate)(
                voice_factory(),
                args.text,
                style=args.style or styles[0],
                rate=1.0 if args.rate is None else args.rate,
                seed=args.seed,
            )
        write_wave(path, result.wav, result.sr)
    except (ValueError, OSError) as exc:
        p.error(str(exc))
    print(f"{result.meta['engine']}  {result.duration_s:.2f} s  {path}")


def narrate(voice, text, *, style, rate=1.0, seed=2026):
    if style == "exchange":
        from pybot_cyber_larynx.exchange import read_exchange

        return read_exchange(voice, text, rate=rate, seed=seed)
    return voice.speak(text, style=style, rate=rate, seed=seed)


if __name__ == "__main__":
    main()
