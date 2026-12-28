"""Five-clip registration. Reading."""

from __future__ import annotations


from lab import *

from anchor import normalize

from decoder import limits

from dataclasses import replace

def pauses(a, p):
    if not hasattr(a, 'gap'):
        gaps = a.S[1:, 0] - a.S[:-1, 2]
        keep = (gaps >= 13) & (gaps <= 126) & (a.src[1:] == a.src[:-1])
        typical = np.median(gaps[keep]) * 5.0 if np.sum(keep) >= 10 else 185.0
        a.gap = np.clip(typical, 110.0, 360.0)
    out = [dict(w) for w in p.words]
    for w in out[:-1]:
        if limits(w):
            factor = 1.52 if w['punct_after'] in ('。', '？', '！', '!', '?', '；') else 1.0
            w['pause_after_ms'] = max(w['pause_after_ms'], a.gap * factor)
    return replace(p, words=out)
