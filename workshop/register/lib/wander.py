"""Five-clip registration. Wander."""

from __future__ import annotations


from common import *

from cells import overlap

def add_pulses(k, imp, n):
    if not len(k):
        return np.zeros(n)
    low = min(0, int(k.min()))
    high = max(n, int(k.max()) + 1)
    return overlap(k - low, imp, high - low)[-low:n - low]
