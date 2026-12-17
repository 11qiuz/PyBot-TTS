"""Opt-in Mandarin speech. This package leaves earlier, recorded voices intact."""

from ._reader import MandarinReader, STYLES
from ._voice import MandarinCloner, PRESETS

__all__ = ["MandarinReader", "MandarinCloner", "STYLES", "PRESETS"]
