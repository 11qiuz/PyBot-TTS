"""Five-clip registration. Phase drive."""

from __future__ import annotations


from start import *

from segments import load_target

from segments import design

from segments import ROLES

from segments import RANK

from segments import target_data

from scipy.special import softmax

MAP = np.eye(70, dtype=np.float32)[ROLES]

def fold(z):
    return softmax(z, axis=1) @ MAP

class Phase:

    def __init__(self, a):
        self.reader, self.avg = load_target(a)
        raw, y = target_data(a)
        prepared = np.concatenate([design(x, self.avg) for x in raw])
        assert len(prepared) == len(a.row)
        self.posterior = np.vstack([fold(self.reader.logits(prepared[i:i + 16000])) for i in range(0, len(prepared), 16000)])
        expected = ROLES[np.concatenate(y)]
        confidence = self.posterior[np.arange(len(expected)), expected]
        total = np.bincount(expected, weights=confidence, minlength=70)
        count = np.bincount(expected, minlength=70)
        self.typical = ((total + 60.0 * confidence.mean()) / (count + 60.0)).clip(0.07, 0.68)
        norm = np.zeros((RANK, RANK))
        size = 0
        for x in raw:
            d = x[2:, :RANK] - x[:-2, :RANK]
            ok = np.minimum(x[2:, -1], x[:-2, -1]) > -27.0
            norm += d[ok].T @ d[ok]
            size += ok.sum()
        norm /= max(1, size)
        self.root = np.linalg.cholesky(0.88 * norm + 0.12 * np.eye(RANK) * np.trace(norm) / RANK)
        self.coef = self.reader.w.astype(float) / self.reader.scale
