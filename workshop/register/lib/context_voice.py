"""Five-clip registration. Context voice."""

from __future__ import annotations


from lab import *

from relay_pair import PairedVoice

from relay_pair import embed

from relay_pair import Canonical

from multicca import home

class ContextVoice(PairedVoice):

    def __init__(self, sp, mode='rich'):
        super().__init__(sp, mode)
        self.mode = mode
        self.limited = self.coverage < 20 or len(set(self.on)) < 14 or len(self.rows) < 4
        self.scarce = False
        h = home(mode)
        p = h / (sp + '.npz')
        info = read(h / (sp + '.json'))
        assert info['source'] == self.digest and info['sha'] == digest(p)
        self.validation = np.array(info['heldout'])
        with np.load(p, allow_pickle=False) as data:
            self.c = Canonical(**{k: data[k] for k in Canonical.__annotations__})
            self.U = data['U']
            self.V = data['V']
        self.weight = np.minimum(self.c.rho, 0.68) ** 0.77
        self.weight /= np.linalg.norm(self.weight)
        f, v, l = self.phys.T
        self.keys = embed(self.U, self.V, self.weight, f, v, l, self.hz)
