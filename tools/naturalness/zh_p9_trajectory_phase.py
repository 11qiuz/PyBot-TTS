"""One average phase curve per voice. No frame phase, excitation or PCM is retained."""
from __future__ import annotations

import numpy as np

from exp_20_pybot_larynx import N_FFT, SR
from exp_20_pybot_larynx.clone.profile import _extract_chest_glottal_phasor_32


def contribution(wave, frames, limit=24):
    """Use the pitch and voicing already extracted in the same 5 ms analysis."""
    voiced = frames[:, 0] > 50.
    if np.count_nonzero(voiced) < 3:
        return np.zeros(32, np.complex128)
    # The harmonic analyzer multiplies voiced aperiodicity by 0.5. The
    # phase estimator uses the original scale when selecting stable cycles.
    bap = frames[:, 2:8].astype(float)
    bap[voiced] *= 2.
    vector, n = _extract_chest_glottal_phasor_32(
        wave, frames[:, 0], voiced, np.clip(bap, .005, .99), max_frames=limit
    )
    return vector * n


def average(parts):
    """Energy-independent circular average, with the same high rolloff as P7."""
    total = np.sum(np.stack(parts), axis=0)
    if total.shape != (32,) or not np.isfinite(total).all():
        raise ValueError("Invalid phase statistics")
    means = np.divide(total, np.abs(total), out=np.ones(32, complex), where=np.abs(total) > 1e-8)
    freq = np.fft.rfftfreq(N_FFT, 1. / SR)
    ph = np.interp(freq, np.linspace(0., 3000., 32), means, right=1.)
    w = .5 + .5 * np.cos(np.pi * np.clip((freq - 2400.) / 600., 0., 1.))
    ph = 1. + w * (ph - 1.)
    return np.divide(ph, np.abs(ph), out=np.ones_like(ph), where=np.abs(ph) > 1e-8)
