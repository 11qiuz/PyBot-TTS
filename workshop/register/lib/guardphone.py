"""Five-clip registration. Guardphone."""

from __future__ import annotations


from common import *

from dataclasses import dataclass

@dataclass
class Text:
    group: str
    spans: np.ndarray
    words: list
