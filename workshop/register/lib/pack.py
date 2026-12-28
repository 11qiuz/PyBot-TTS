"""Five-clip registration. Pack."""

from __future__ import annotations


from base2 import *

from pathlib import Path

from corpus import STORE

from halfclock import FOLDER

from powerfit import M

from powerfit import Scale

from powerfit import measure

from powerfit import masks

NARROW = Scale(M.frame, M.hop, 2 * M.bands - 1, M.offset)

FINE = Scale(M.frame, M.hop // 2, NARROW.bands, M.offset)

ODD = Scale(M.frame, M.hop // 2, M.bands, M.offset)

DEST = CACHE / 'detail3'

A = np.maximum(0.0, 1.0 - abs(0.5 * np.arange(NARROW.bands)[:, None] - np.arange(M.bands)[None, :]))

def contrast(p):
    return p[..., 1::2] - 0.5 * (p[..., 2::2] + p[..., :-1:2])

def mapping():
    w, U = masks(M)
    v, W = masks(FINE)
    assert FINE.bands == 143 and M.frame == 720 and (M.hop == 2 * HOP)
    np.testing.assert_array_equal(w, v)
    np.testing.assert_allclose(W @ A, U, rtol=0.0, atol=4e-14)
    np.testing.assert_array_equal(A.sum(1), np.ones(len(A)))
    assert np.all(W.sum(0) > 0.0)

def auth(sp):
    return dict(code=digest(Path(__file__)), bank=digest(STORE / ('rich-' + sp + '.json')), half=digest(FOLDER / (sp + '.npz')))

def prepared(sp, bank):
    f = DEST / (sp + '.npz')
    h = read(f.with_suffix('.json'))
    assert h['inputs'] == auth(sp) and h['inputs']['bank'] == bank and (digest(f) == h['sha'])
    with np.load(f, allow_pickle=False) as data:
        x = data['quarter']
        n = data['lengths']
    assert x.shape == (h['ticks'], 71) and len(n) == h['clips'] and (x.dtype == np.int16) and (n.sum() == len(x))
    x.flags.writeable = False
    return np.split(x, np.cumsum(n)[:-1])

def compile_for(sp):
    mapping()
    stamp = auth(sp)
    src = STORE / ('rich-' + sp + '.json')
    out = DEST / (sp + '.npz')
    if out.is_file() and out.with_suffix('.json').is_file():
        prepared(sp, stamp['bank'])
        return read(out.with_suffix('.json'))
    start = time.monotonic()
    items = read(src)['rows']
    with np.load(FOLDER / (sp + '.npz'), allow_pickle=False) as data:
        odd = data['odd']
        size = data['size']
    assert len(size) == len(items)
    rows = []
    pos = 0
    compared = 0
    error = 0.0
    for j, r in enumerate(items):
        f = ROOT / r['source']
        assert digest(f) == r['sha256']
        control = STORE / sp / (r['uid'] + '.npz')
        assert digest(control) == r['control_sha']
        with np.load(control, allow_pickle=False) as data:
            fixed = data['band_x2']
        x = load(f)
        n = r['n']
        assert 0 <= n * HOP - len(x) <= HOP
        x = np.pad(x, (0, n * HOP - len(x)))
        m = measure(x, ODD)
        q = np.rint(2.0 * m).astype('i2')
        np.testing.assert_array_equal(q[::2], fixed)
        np.testing.assert_array_equal(q[1::2], odd[pos:pos + size[j]])
        pos += size[j]
        compared += q.size
        b = measure(x, FINE)
        coarse = 10.0 ** (b / 10.0) @ A
        expected = 10.0 ** (m / 10.0)
        np.testing.assert_allclose(coarse, expected, rtol=2e-11, atol=5e-17)
        error = max(error, float(np.max(abs(coarse - expected))))
        u = 4.0 * contrast(0.5 * np.rint(2.0 * b))
        assert u.shape == (n + 1, 71) and np.all(abs(u) < 32767.0)
        a = u.astype('i2')
        np.testing.assert_array_equal(u, a)
        rows.append(a)
        if j % 150 == 0:
            progress(sp, j + 1, len(items), round(time.monotonic() - start, 1))
        clean()
    assert pos == len(odd) and auth(sp) == stamp
    out.parent.mkdir(exist_ok=True, parents=True)
    tmp = out.with_suffix('.part.npz')
    np.savez(tmp, quarter=np.concatenate(rows), lengths=np.array([len(x) for x in rows], np.int32))
    tmp.replace(out)
    info = dict(voice=sp, inputs=stamp, clips=len(rows), ticks=sum(map(len, rows)), sha=digest(out), max_error=error, checked=compared, bytes=out.stat().st_size)
    dump(out.with_suffix('.json'), info)
    for a, b in zip(rows, prepared(sp, stamp['bank'])):
        np.testing.assert_array_equal(a, b)
    progress(sp, 'done', info['ticks'], round(time.monotonic() - start, 1))
    return info
