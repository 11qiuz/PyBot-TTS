"""Five-clip registration. Equivalence."""

from __future__ import annotations


from lab import *

from reading import *

from lexical_path import P

from scipy.linalg import svd

def moments(a):
    m = np.zeros((P.RANK, P.RANK))
    n = 0
    for raw in a.powers:
        if len(raw) <= 5:
            continue
        j = raw[:len(raw) - 4:4]
        y = normalize(j * 0.5) @ P.COEFF
        u = np.diff(y, axis=0)
        m += u.T @ u
        n += len(u)
    m /= max(n, 1)
    m /= np.trace(m) / P.RANK
    return 0.65 * m + 0.35 * np.eye(P.RANK)

class Correct:

    def __init__(self, maker, mode):
        self.mode = mode
        vectors = []
        for heads in maker.readers:
            for k, r in enumerate(heads):
                if mode == 'body' and k:
                    continue
                v = r.beta / r.scale
                vectors.append(v - v.mean(0))
        U, s, V = svd(np.vstack(vectors), full_matrices=False, check_finite=False)
        W = V[s > max(s) * 0.014]
        self.W = W
        self.m = moments(maker.a)
