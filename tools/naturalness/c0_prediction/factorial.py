"""Mix four control groups without crossing the two-lag feasibility boundary."""

from __future__ import annotations
from itertools import combinations, product
from math import factorial

import numpy as np

from ..c0_dynamics.aperture import Target
from ..c0_dynamics.feasible import position, recover

AXES = "ervm"
CELLS = tuple("".join(k) for k in product("po", repeat=len(AXES)))
PAIRS = tuple(combinations(range(len(AXES)), 2))


def mix(pred, truth, mp, mt, cell):
    """Read e = power, r = first, v = normalized variance, m = high-band modulation."""
    if cell not in CELLS:
        raise ValueError("Expected four predicted/observed symbols")
    db = (pred if cell[0] == "p" else truth).db
    first = (pred if cell[1] == "p" else truth).first
    ref = pred if cell[2] == "p" else truth
    if cell[1] == cell[2]:
        second = ref.second
    else:
        v = position(ref.first, ref.second)
        if np.any((v < -1.0e-7) | (v > 1.0000001)):
            raise ValueError("Infeasible source control")
        second = recover(first, v.clip(0.0, 1.0))
    return Target(db, first, second), mp if cell[3] == "p" else mt


def replace(cell, k):
    return cell[:k] + "o" + cell[k + 1 :]


def decompose(scores):
    """Average marginal changes over all orders. Second differences average all backgrounds."""
    fields = list(scores[CELLS[0]])
    x = {k: np.array([scores[k][f] for f in fields]) for k in CELLS}
    terms = {}
    n = len(AXES)
    for k, name in enumerate(AXES):
        total = np.zeros(len(fields))
        for cell in CELLS:
            if cell[k] != "p":
                continue
            a = cell.count("o")
            w = factorial(a) * factorial(n - 1 - a) / factorial(n)
            total += w * (x[replace(cell, k)] - x[cell])
        terms[name] = total
    if not np.allclose(sum(terms.values()), x["oooo"] - x["pppp"], atol=1.0e-10, rtol=1.0e-10):
        raise ValueError("Shapley contributions do not close")
    for j, k in PAIRS:
        diff = []
        for cell in CELLS:
            if cell[j] == cell[k] == "p":
                a, b = replace(cell, j), replace(cell, k)
                diff.append(x[replace(a, k)] - x[a] - x[b] + x[cell])
        terms[AXES[j] + AXES[k]] = np.mean(diff, axis=0)
    terms["zero"] = np.zeros(len(fields))
    return {k: dict(zip(fields, x.tolist(), strict=True)) for k, x in terms.items()}
