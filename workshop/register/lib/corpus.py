"""Five-clip registration. Corpus."""

from __future__ import annotations


from lab import *

import words

import segmental

import bank

from powerfit import M

from powerfit import c0

STORE = CACHE / 'bank1'

def encode(job):
    sp, r = job
    stem = STORE / sp / r['uid']
    dest = stem.with_suffix('.npz')
    info = stem.with_suffix('.json')
    if dest.exists() and info.exists():
        old = read(info)
        if old.get('sha256') == r['sha256'] and old['text'] == r['text'] and (old.get('control_sha') == digest(dest)):
            return old
    if digest(r['file']) != r['sha256']:
        raise ValueError('changed input')
    try:
        x = load(r['file'])
        tr, obs = c0(x)
        p = words.predict(r['text'])
        if not len(p.words):
            raise ValueError('empty text')
        hz = tr.s.f0[tr.s.f0 > 0]
        med = float(np.median(hz))
        group = 'male' if med < 175 else 'bz'
        spans, meta = segmental.transcribe(tr.s, tr.level, p.words, group)
        if (np.diff(spans, axis=1)[:, 1] <= 0).any():
            raise ValueError('empty rime')
    except (ValueError, KeyError, IndexError, RuntimeError, AssertionError) as err:
        return dict(uid=r['uid'], sp=sp, part=r['part'], error=repr(err))
    clean()
    dest.parent.mkdir(exist_ok=True, parents=True)
    packed = bank.pack(tr.s, tr.level)
    powers = np.rint(2 * obs[M]).astype(np.int16)
    np.savez(dest, stream=packed, band_x2=powers)
    labels = [dict(char=w['hanzi'], on=w['onset'], fin=w['final'], tone=int(w['tone']), py=w['pinyin'], gap=w['punct_after']) for w in p.words]
    source = Path(r['file'])
    if source.is_relative_to(ROOT):
        source = source.relative_to(ROOT)
    detail = dict(sp=sp, uid=r['uid'], source=source.as_posix(), part=r['part'], sha256=r['sha256'], control_sha=digest(dest), text=r['text'], n=len(tr.s), sr=SR, hop=HOP, words=labels, spans=spans, align_cost=meta['cost'], speed=meta['speed'], hz=med, peak=np.percentile(tr.level, 90.0), q10=np.percentile(hz, 10), q90=np.percentile(hz, 90))
    dump(info, detail)
    return detail
