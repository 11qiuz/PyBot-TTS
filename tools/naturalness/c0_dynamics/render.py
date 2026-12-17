"""Phase and excitation are always produced by the frozen speech renderer."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .control import clean, validate


@lru_cache(maxsize=1)
def configuration():
    from pybot_cyber_larynx.core import NaturalV4Config, RenderConfig

    return RenderConfig(
        mode="harmonic",
        wide_glottal=True,
        natural_v3=True,
        natural_v4=True,
        nat_v4_cfg=NaturalV4Config.for_speech(),
    )


def speech(c, seed):
    from pybot_cyber_larynx._cycles import render_spoken

    validate(c)
    result = render_spoken(c, configuration(), int(seed))
    clean()
    if (
        result.sr != 24000
        or result.wav.shape != (c.n_samples,)
        or not np.isfinite(result.wav).all()
    ):
        raise ValueError("Invalid rendering")
    return result.wav
