"""Read Mandarin with the R5 reader or a local reference. All audio stays local."""

from __future__ import annotations

import argparse
import sys

from pybot_cyber_larynx.spoken import STYLES, SpokenVoice
from pybot_cyber_larynx.scene import read_scene
from tools.naturalness.cyber_r4 import say as cli
from . import readings

PRESETS = ("natural_speech", "connected_speech", "clear_speech", "max_likeness")


def narrate(voice, text, *, style="soft", rate=1.0, seed=2026):
    if style == "exchange":
        if "[" in text or "]" in text:
            raise ValueError("拼音标注只用于原生单人朗读。")
        return read_scene(voice, text, rate=rate, seed=seed)
    return readings.read(voice, text, style=style, rate=rate, seed=seed)


def _check_markup(argv):
    """Check only the script, never a directory or a WAV name containing brackets."""
    if not any("[" in arg or "]" in arg for arg in argv):
        return
    # Mirror the option names for positional parsing, including argparse abbreviations.
    # Leave help and all value validation to the shared CLI.
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("text", nargs="?")
    p.add_argument("-o", "--output")
    for option in ("style", "rate", "preset", "seed", "reference", "dev-voice"):
        p.add_argument("--" + option)
    args, _ = p.parse_known_args(argv)
    if args.reference is not None or args.dev_voice is not None:
        if args.text and ("[" in args.text or "]" in args.text):
            raise SystemExit("拼音标注只用于原生单人朗读。")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not {"-h", "--help"}.intersection(argv):
        _check_markup(argv)
    cli.main(argv, voice_factory=SpokenVoice, styles=STYLES, read=narrate, presets=PRESETS)


if __name__ == "__main__":
    main()
