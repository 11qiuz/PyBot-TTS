"""Five-clip registration. Relay pair."""

from __future__ import annotations


from lab import *

from scipy.ndimage import gaussian_filter1d as gf

from pairspace import Canonical

from pairspace import location

from atlas import Atlas

def embed(U, V, weight, f, v, l, center):
    u = U[:, :len(weight)] * weight
    y = V[:, :len(weight)] * weight
    anchor = u * 0.33 + y * 0.67
    grad = gf(anchor, 0.92, axis=0, order=1)
    pitch = 12 * np.log2(f / center)
    return np.column_stack([0.53 * u, 0.85 * y, grad * 1.06, l.clip(-34.0, 7.0) / 13.0, v * 1.55, pitch.clip(-13, 13) * v / 5.4]).astype('f4')

class PairedVoice(Atlas):

    def __init__(self, sp, mode='rich'):
        super().__init__(sp, mode=mode)
        p = location(mode) / (sp + '.npz')
        info = read(location(mode) / (sp + '.json'))
        assert self.digest == info['source'] and digest(p) == info['coords']
        with np.load(p, allow_pickle=False) as data:
            self.c = Canonical(**{k: data[k] for k in Canonical.__annotations__})
            self.U = data['U']
            self.V = data['V']
            self.phys = data['phys'].astype(float)
            self.ling = data['ling']
            self.row = data['index']
            self.at = data['at']
        self.weight = np.minimum(self.c.rho[:18], 0.65) ** 0.87
        self.weight /= np.linalg.norm(self.weight)
        f, v, l = self.phys.T
        self.keys = embed(self.U, self.V, self.weight, f, v, l, self.hz)
