"""Five-clip registration. Reader2."""

from __future__ import annotations


from base2 import *

from segments import Reader

from segments import FOLDER

from segments import fit_target

from phase_drive import Phase

from context_voice import ContextVoice

BANK2 = STORE2 / 'reader'

def stored(sp, mode='rich'):
    return BANK2 / mode / (sp + '.npz')

def train(job):
    sp, mode = job
    src = FOLDER / mode / (sp + '.npz')
    if not src.is_file():
        fit_target(job)
    a = ContextVoice(sp, mode)
    if a.scarce:
        return
    target = stored(sp, mode)
    rec = target.with_suffix('.json')
    if target.is_file() and rec.is_file():
        c = Compact(a)
        progress(sp, 'verified')
        return
    start = time.time()
    m = Phase(a)
    target.parent.mkdir(exist_ok=True, parents=True)
    np.savez(target, **m.reader.arrays(), avg=m.avg, root=m.root, typical=m.typical)
    dump(rec, dict(bank=a.digest, source=digest(src), product=digest(target), code=digest(Path(__file__))))
    k = Compact(a)
    for name in ('root', 'typical', 'coef', 'avg'):
        assert np.array_equal(getattr(k, name), getattr(m, name))
    for name in Reader.__annotations__:
        assert np.array_equal(getattr(k.reader, name), getattr(m.reader, name))
    clean()
    progress(sp, len(m.posterior), target.stat().st_size, round(time.time() - start, 1))

class Compact:

    def __init__(self, a):
        f = stored(a.sp, a.mode)
        record = read(f.with_suffix('.json'))
        if record['bank'] != a.digest or record['product'] != digest(f):
            raise ValueError('Reader data changed')
        with np.load(f, allow_pickle=False) as z:
            self.reader = Reader(z['w'], z['intercept'], z['active'], float(z['scale']))
            self.avg = z['avg']
            self.root = z['root']
            self.typical = z['typical']
        self.coef = self.reader.w.astype(float) / self.reader.scale
