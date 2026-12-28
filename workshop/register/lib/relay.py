"""Five-clip registration. Relay."""

from __future__ import annotations
import words

from common import *

from dataclasses import dataclass

@dataclass
class Pattern:
    p: words.Plan
    local: np.ndarray
    arc: np.ndarray
    trace: list

class Motions:
    pass
