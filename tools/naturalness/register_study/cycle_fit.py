"""Small analytic phase law from higher moments on the original short enrollments."""

from __future__ import annotations
import argparse
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from ..c0_dynamics.control import stream, clean
from ..c0_dynamics.corpus import read, save
from ..c0_dynamics.excitation import prepare
from . import cyclic as cy, corpus, open_controls, pulse_form as pf, arrow, mod_test, calibrate


@dataclass(frozen=True)
class Data:
    train: cy.Train
    goal: np.ndarray
    mass: np.ndarray
    ids: list
    hz: float


def samples(sp):
    items = corpus.rows("enroll", sp)
    hz = calibrate.load(sp).hz if sp in calibrate.SPEAKERS else 185.0
    if sp not in calibrate.SPEAKERS:
        hz = float(
            np.median(
                [
                    np.median(open_controls.load(r).f0_hz[open_controls.load(r).voiced])
                    for r in items
                ]
            )
        )
    blocks = []
    y = []
    w = []
    for r in items:
        c = open_controls.load(r)
        q = pf.build(prepare(c, r["seed"]))
        s = arrow.choose(c)
        if len(s.ix) > 46:
            take = np.rint(np.linspace(0, len(s.ix) - 1, 46)).astype(int)
            s = arrow.Sites(s.ix[take], s.period[take], s.rms[take])
        ids = np.argmin(abs(s.ix[:, None] - q.at[None, :]), axis=1)
        z = cy.observation(q, ids, hz)
        if not np.isfinite(z.increment).all():
            raise ValueError("Invalid increments")
        blocks.append(z)
        y.append(cy.target(corpus.reference(r), s))
        w.append(np.full(len(ids), 1.0 / len(ids) / len(items)))
    return Data(cy.join(blocks), np.vstack(y), np.concatenate(w), [r["uid"] for r in items], hz)


def penalty(features, target, weight, mode):
    # The population mean and spread are compared in addition to sitewise loss.
    d = cy.D
    scale = np.r_[np.full(d, 0.135), np.full(d, 0.43), 0.26, 0.47]
    groups = np.r_[np.full(d, 0.38 / d), np.full(d, 0.23 / d), 0.20, 0.19]
    if mode == "direction":
        groups = np.r_[np.full(d, 1.0 / d), np.zeros(d + 2)]
    if mode == "third":
        groups = np.r_[np.zeros(d), np.full(d, 0.70 / d), 0.0, 0.30]
    w = weight[:, None]
    val = features / scale
    goal = target / scale

    def moments(z):
        m = np.sum(w * z, 0)
        u = z - m
        std = np.sqrt(np.sum(w * u * u, 0) + 0.01)
        return m, u, std

    m, v, s = moments(val)
    g, u, r = moments(goal)
    a = 0.56
    b = 0.25
    c = 0.19
    loss = groups @ (a * np.sum(w * (val - goal) ** 2, 0) + b * (m - g) ** 2 + c * (s - r) ** 2)
    grad = 2.0 * (groups / scale) * w * (a * (val - goal) + b * (m - g) + c * (s - r) * v / s)
    return float(loss), grad


def objective(data, mode):
    center = np.zeros((cy.NF, cy.NC))
    center[0] = cy.BASE
    weight = np.array([1.0, 0.60, 0.46])[:, None] * cy.SCALE
    if mode == "constant":
        weight[1:] = 0.0
    if mode == "pitch":
        weight[2:] = 0.0

    def coeff(x):
        return center + weight * x.reshape(weight.shape)

    def function(x):
        obs, back = cy.evaluate_form(data.train, coeff(x))
        loss, g = penalty(obs, data.goal, data.mass, mode)
        regular = 0.010
        return loss + regular * (x @ x), (weight * back(g)).ravel() + 2.0 * regular * x

    return function, coeff, weight


def audit(data):
    rng = np.random.default_rng(163070)
    results = {}
    for mode in ("context", "constant", "direction"):
        f, coef, w = objective(data, mode)
        x = rng.normal(size=w.size) * 0.27
        r = rng.normal(size=x.shape)
        h = 2.0e-6
        actual = f(x)[1] @ r
        numerical = (f(x + h * r)[0] - f(x - h * r)[0]) / (2 * h)
        if not np.isclose(actual, numerical, atol=1.0e-7, rtol=1.0e-6):
            raise ValueError("Incorrect directional gradient")
        results[mode] = float(abs(actual - numerical))
    return results


def fit_one(data, mode):
    fn, params, weight = objective(data, mode)
    center = np.zeros(weight.size)
    best = None
    for start in (cy.BASE, pf.FORMS["no_lf"].params, pf.FORMS["minimum"].params):
        x = center.copy()
        x[:4] = (start - cy.BASE) / weight[0]
        bounds = [(-1.95, 1.95), (-1.88, 1.88), (-1.4, 1.15), (-1.7, 1.45)] + [(-1.1, 1.1)] * 8
        opt = minimize(
            fn,
            x,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options=dict(maxiter=120, gtol=1.0e-7, ftol=1.0e-11),
        )
        if np.isfinite(opt.fun) and (best is None or opt.fun < best.fun):
            best = opt
    if best is None or best.fun > fn(center)[0] + 1.0e-7:
        raise ValueError("Failed fit")
    return dict(
        parameters=params(best.x).tolist(),
        initial=float(fn(center)[0]),
        loss=float(best.fun),
        success=bool(best.success),
        reason=str(best.message),
        steps=int(best.nit),
    )


def fit(sp):
    data = samples(sp)
    check = audit(data)
    fits = {}
    for m in cy.MODES:
        q = fit_one(data, m)
        print(sp, m, q["success"], round(q["loss"], 4), np.round(q["parameters"][0], 3), flush=True)
        fits[m] = q
    clean()
    return dict(sp=sp, ids=data.ids, n=len(data.goal), hz=data.hz, gradient=check, models=fits)


def create(workers):
    data = {z["sp"]: z for z in stream(fit, list(mod_test.VOICES), workers)}
    if not cy.PROFILE.exists():
        save(cy.PROFILE, data)
    if read(cy.PROFILE) != data:
        raise ValueError("Calibration changed")
    cy.load()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=1)
    create(p.parse_args().workers)
