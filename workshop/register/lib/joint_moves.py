"""Five-clip registration. Joint moves."""

from __future__ import annotations


from base2 import *

from junction import Counterfactual

from junction import RANK

from junction import product

from junction import read_npz

from junction import solve

from reader2 import Compact

class Boundary:

    def __init__(self, a):
        record, mat = read_npz(product(a.sp, a.mode))
        assert record['source'] == a.digest
        self.temp = mat.pop('temp')
        self.model = Counterfactual(mat['effects'], mat['cov'], mat['counts'])
        self.root = Compact(a).root
        se = mat['cov'].reshape(11, RANK + 1, 11, RANK + 1)
        loc = [1, 2, 3, 4, 5, 6, 7, 8, 9]
        S = []
        for i, j in zip(loc, loc[1:]):
            S.append(se[i, :, i, :] + se[j, :, j, :] - se[i, :, j, :] - se[j, :, i, :])
        C = np.mean(S, axis=0)
        coeff = solve(C[:-1, :-1], C[:-1, -1], assume_a='pos')
        low = max(0.05, float(C[-1, -1] - C[-1, :-1] @ coeff))
        mat = np.zeros((RANK + 1, RANK + 1))
        mat[:RANK, :RANK] = self.root
        mat[-1, :-1] = coeff @ self.root
        mat[-1, -1] = np.sqrt(low)
        self.extended = mat

class Calibration:
    pass
