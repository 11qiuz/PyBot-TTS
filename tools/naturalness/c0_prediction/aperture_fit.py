"""Smooth real high-frequency amplitude control with no phase or recorded excitation input."""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix

from ..c0_dynamics.control import HOP
from ..c0_dynamics.feedback import normalize
from ..c0_dynamics.pulsation import SHAPING
from .cycle_labels import locations
from .cycle_space import Projection


@dataclass(frozen=True)
class Settings:
    variation: float = 1.0
    energy: float = 0.25
    ridge: float = 0.0006
    smooth: float = 0.0018
    step: int = 12
    steps: int = 24
    limit: float = 0.85


def interpolate(n, spacing):
    pos = np.arange(n) / spacing
    j = pos.astype(int)
    a = pos - j
    return csr_matrix(
        (np.r_[1.0 - a, a], (np.tile(np.arange(n), 2), np.r_[j, j + 1])), shape=(n, int(j[-1]) + 2)
    )


class Gain:
    """Inputs are the fixed synthesized anchor and two rotation-invariant scalar requests."""

    def __init__(self, c, origin, generated):
        if generated.ndim != 1 or not np.isfinite(generated).all():
            raise ValueError("Invalid synthetic anchor")
        self.y = generated
        self.high = np.convolve(generated, SHAPING, mode="same")
        self.cells = Projection(c, locations(c), origin, len(generated))
        self.level = interpolate(len(generated), 2 * HOP)
        self.baseline = self.level.T @ (self.high**2) + 1.0e-12

    def objective(self, m, d, cfg):
        n = self.cells.shape[0]
        if (
            m.shape != (n,)
            or d.shape != (n,)
            or not np.all(np.isfinite([m, d]))
            or np.any(m < 0.0)
            or np.any(d < 0.0)
            or np.any(m > 1.0)
            or np.any(d > 1.0)
            or min(cfg.variation, cfg.energy, cfg.ridge, cfg.smooth) < 0.0
        ):
            raise ValueError("Expected two nonnegative scalar controls per active frame")
        A = interpolate(len(self.y), cfg.step)

        def cost(x):
            u = self.high * np.exp(A @ x)
            wave = self.y + (u - self.high)
            val, dy = self.cells.evaluate(wave, m, d, 1.0, cfg.variation)
            power = self.level.T @ (u * u) + 1.0e-12
            delta = 0.5 * np.log(power / self.baseline)
            val += 0.5 * cfg.energy * (delta @ delta)
            g = A.T @ (dy * u + cfg.energy * (self.level @ (delta / power)) * (u * u))
            change = np.diff(x)
            val += 0.5 * (cfg.ridge * (x @ x) + cfg.smooth * (change @ change))
            g += cfg.ridge * x
            g[:-1] -= cfg.smooth * change
            g[1:] += cfg.smooth * change
            return float(val), g

        return cost, A

    def solve(self, m, d, cfg=Settings()):
        cost, A = self.objective(m, d, cfg)
        result = minimize(
            cost,
            np.zeros(A.shape[1]),
            jac=True,
            method="L-BFGS-B",
            bounds=[(-cfg.limit, cfg.limit)] * A.shape[1],
            options=dict(maxiter=cfg.steps, maxcor=7, gtol=1.0e-7, ftol=1.0e-10),
        )
        if result.status not in (0, 1) or not np.isfinite(result.fun):
            raise ValueError("Gain fit failed")
        wave = self.y + self.high * np.expm1(A @ result.x)
        return normalize(wave)
