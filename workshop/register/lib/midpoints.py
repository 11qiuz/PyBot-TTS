"""Five-clip registration. Midpoints."""

from __future__ import annotations


from base2 import *

from corpus import STORE

from powerfit import M

from powerfit import measure

from powerfit import Scale

HALF = Scale(M.frame, HOP, M.bands, M.offset)

HOME = STORE2 / 'midpoints'

def compile_one(sp):
    h = STORE / ('rich-' + sp + '.json')
    info = read(h)
    records = []
    n = 0
    t = time.time()
    faults = 0
    large = 0
    frames = 0
    assert M.hop == 2 * HOP
    for i, r in enumerate(info['rows']):
        src = ROOT / r['source']
        assert digest(src) == r['sha256']
        dest = STORE / sp / (r['uid'] + '.npz')
        assert digest(dest) == r['control_sha']
        with np.load(dest, allow_pickle=False) as orig:
            band = orig['band_x2']
            u = len(orig['stream'])
        clean()
        x = load(src)
        assert u == r['n'] and 0 <= u * HOP - len(x) <= HOP
        x = np.pad(x, (0, u * HOP - len(x)))
        b = np.rint(measure(x, HALF) * 2.0).astype(np.int16)
        assert len(b) == u + 1 and b.shape[1] == 72
        q = abs(b[::2] - band)
        faults += np.count_nonzero(q)
        large = max(large, int(q.max()))
        if np.any(q):
            np.testing.assert_array_equal(band, np.rint(measure(x, M) * 2.0).astype(np.int16))
            assert large <= 1
        frames += len(band)
        records.append(b[1::2])
        n += u
        if i % 100 == 0:
            progress(sp, i + 1, round(time.time() - t, 1))
    f = HOME / (sp + '.npz')
    f.parent.mkdir(exist_ok=True, parents=True)
    np.savez(f, odd=np.concatenate(records), size=np.array([len(r) for r in records], dtype='i4'))
    dump(f.with_suffix('.json'), dict(bank=digest(h), sha=digest(f), code=digest(Path(__file__)), ticks=n, clips=len(records), compared=frames * 72, mismatch=faults, max_error=large))
    progress(sp, len(records), frames, 'mismatch', faults, round(time.time() - t, 1))
