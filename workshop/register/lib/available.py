"""Five-clip registration. Available."""

from __future__ import annotations


from scipy.special import expit

def method(k, *, mode='shaped', dispersion=0.0, air=0.0, floor=29.0, drift=0.0017):
    amount = float(expit((k.hz - 201.0) / 33.0))
    if mode == 'shaped':
        return dict(mixed=1.0, spread=0.115 + dispersion, early=0.28, air=0.43 - 0.375 * amount + air, low=floor, scatter=drift)
    if mode == 'clear':
        return dict(mixed=1.0, corner=1.15, band=0.36, spread=0.075 + dispersion, early=0.19, air=0.18 - 0.14 * amount + air, low=floor, scatter=drift)
    if mode == 'disperse':
        return dict(spread=0.48 + dispersion, early=0.28, gate=0.52, air=0.25 - 0.19 * amount + air, low=floor, scatter=drift)
    if mode == 'plain':
        return dict(air=air, low=floor, scatter=0.001)
    raise ValueError(mode)
