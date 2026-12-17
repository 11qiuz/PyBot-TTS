"""Measured harmonic phase and settling of the native Mandarin glottal source.

The excess phase is a three-parameter fit to aggregate harmonic statistics.
It is neither a sampled pulse nor a waveform extracted from a recording.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .phonation import DB


def excess(h):
    """Extra phase on positive frequencies. The inverse real FFT supplies conjugates."""
    # fit by tools.expressive_research.phase_prior, polarity handled separately
    slow = 1./(1.+np.exp((5.65-h)/.58))
    # Omit weakly concentrated high harmonics from fitting. The residual
    # becomes a smooth, bounded phase tilt rather than a per-bin phase table.
    phi = .8155+.2348*np.exp(-.5*((h-2.)/.43)**2)+.3619*slow
    # Relative to H1, H2 is too weak and H4 too strong on a reliable rime.
    # Fill the missing curvature locally, suppressing it above the fifth partial.
    correction = (1.22*np.exp(-.5*((h-2.)/.43)**2)-
                  1.25*np.exp(-.5*((h-4.)/.56)**2))
    return DB*correction+1j*phi*np.clip(h/.88,0.,1.)


def settling(ctrl,motion,*,seed,stability):
    """Stabilise pitch and level away from entry, weak phonation and arrest."""
    support = np.zeros(len(ctrl.voiced))
    for s,b in zip(motion.spans,motion.beats):
        if b.truncate:
            continue
        a,z = s.split_fr,s.end_fr
        grid = np.arange(z-a)
        # Settle during the first 30 ms. Relax this constraint before release.
        support[a:z] = np.clip(np.minimum((grid+1)/6.,(z-a-grid)/5.),0.,1.)
    v = ctrl.voiced
    if not np.any(v):
        return
    support = gaussian_filter1d(support,1.6,mode="constant")[v]
    irregular = np.clip(motion.rough[v]+.49*motion.shake[v]+1.1*motion.catch[v],0.,1.)
    strength = support*(1.-.75*irregular)
    steady = np.clip((.239-ctrl.bap[v,1])/.125,-1.,.82)
    # A central set of regular cycles is flanked by transient, less periodic
    # motion. Do not force it at weak entries or a constricted release.
    core = np.zeros(len(ctrl.voiced))
    resolving = np.ones(len(ctrl.voiced))
    for s in motion.spans:
        a,z = s.split_fr,s.end_fr
        if s.prosodic_break>=3:
            resolving[a:z] = np.linspace(.77,.14,z-a)
        core[a:z] = np.sin(np.pi*(np.arange(z-a)+.5)/(z-a))**2
    center = core[v]
    rel = 2.*center-1.
    ctrl.jitter_frac[v] *= 1.-strength*(.30+.14*np.maximum(0.,steady)+.26*center)
    ctrl.shimmer_frac[v] *= 1.-strength*(.64+.06*np.maximum(0.,steady)+.25*center)
    change = (steady[:,None]*[.62,.95,1.55,2.22,3.45,3.78]
              +rel[:,None]*[.40,1.25,1.72,1.65,1.78,1.46]
              -np.array([.72,1.28,1.42,2.15,.82,.70]))
    # A syllable need not remain in exactly the same vibratory regime.
    # A single slow process links cycle variability to the turbulent fraction
    # in different bands. It does not move the intended F0 or vowel energy.
    rng = np.random.default_rng(seed+43177)
    z = gaussian_filter1d(rng.normal(size=len(v)+120),10.)[60:-60]*5.954
    z = np.clip(z[v],-1.85,1.85)*(1.-stability)
    weight = strength*(1.-.52*np.clip(motion.leak[v],0.,1.))*resolving[v]
    unstable = np.exp(.89*z-.27)
    ctrl.shimmer_frac[v] = np.clip(ctrl.shimmer_frac[v]*(1.+weight*(unstable-1.)),.003,.125)
    ctrl.jitter_frac[v] = np.clip(ctrl.jitter_frac[v]*(1.+.73*weight*(unstable-1.)),.0008,.032)
    change = change*strength[:,None]
    change += weight[:,None]*(np.array([.05,-1.03,-1.35,-1.51,-.85,-.65])
                         -z[:,None]*[5.1,7.4,9.1,10.4,11.1,10.4])
    p = ctrl.bap[v]**2
    p /= p+(1.-p)*np.exp(change*2.*DB)
    ctrl.bap[v] = np.sqrt(np.clip(p,.000025,.99))
