"""Known targets for a paired spectral operator. No speech files or synthesis."""

from __future__ import annotations

import numpy as np
from . import transport
from .corpus import DOCS
from ..c0_dynamics.corpus import read, save


def simulate(n=8192):
    rng = np.random.default_rng(16122026)
    d = transport.D
    rows = []
    f = np.zeros((n, transport.CONTEXT))
    w = np.ones(n)
    r = np.eye(d)
    a = 0.44
    for k in range(0, d, 2):
        r[k : k + 2, k : k + 2] = [[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]
    for truth, b in (("identity", np.eye(d)), ("rotation", r), ("contraction", 0.68 * np.eye(d))):
        x0 = rng.normal(size=(n, d))
        new = rng.normal(size=(n, d))
        for sigma in (0.0, 0.4, 0.9):
            x = x0 + sigma * rng.normal(size=(n, d))
            y = x0 @ b + sigma * rng.normal(size=(n, d))
            for method, theta in (("source", 0.0), ("midpoint", 0.5)):
                field = transport.fit(x, y, f, w, theta)
                mapped = new + field.step(new, f)
                back = mapped + field.step(mapped, f, -1)
                rows.append(
                    dict(
                        truth=truth,
                        noise=sigma,
                        method=method,
                        fit=float(np.mean((x + field.step(x, f) - y) ** 2) ** 0.5),
                        error=float(np.mean((mapped - new @ b) ** 2) ** 0.5),
                        relative_spread=float(np.std(mapped) / np.std(new @ b)),
                        reversal=float(np.max(abs(back - new))),
                    )
                )
    return rows


def run():
    rows = simulate()
    path = DOCS / "synthetic-check.json"
    if not path.exists():
        save(path, rows)
    if read(path) != rows:
        raise ValueError("Changed analytic controls")
    if max(r["reversal"] for r in rows if r["method"] == "midpoint") > 1.0e-10:
        raise ValueError("Core not reversible")
    for r in rows:
        print(
            r["truth"],
            r["noise"],
            r["method"],
            *[round(r[k], 4) for k in ("error", "relative_spread", "reversal")],
        )


if __name__ == "__main__":
    run()
