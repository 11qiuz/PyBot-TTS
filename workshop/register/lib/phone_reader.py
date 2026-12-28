"""Five-clip registration. Phone reader."""

from __future__ import annotations


from lab import *

from canonical import PAIR

from pressure_map import power

from relay_pair import PairedVoice

from evidence import calibrate

from evidence import margin

from pressure import centerdb

import phonetics as P

from dataclasses import dataclass

def home(mode):
    return CACHE / ('phonetic1-' + mode)

def observations(a):
    derived = power(a)
    cursor = 0
    real = []
    source = []
    for k, r in enumerate(a.rows):
        n = (len(a.tracks[k]) + 1) // 2
        with np.load(PAIR / a.sp / (r['uid'] + '.npz'), allow_pickle=False) as z:
            assert str(z['parent']) == r['control_sha']
            times = P.ticks(z['spans']) * 2
            pos = np.interp(times.ravel(), np.arange(len(z['inverse'])), z['inverse']).reshape(times.shape) * 0.5
        loc, weight = P.readpoints(pos, n)

        def gather(obs):
            shape = centerdb(obs.astype(float)).clip(-77.0, 0.0)
            value = np.einsum('ijm,ijmk->ijk', weight, shape[loc])
            return P.features(value)
        real.append(gather(a.powers[k][:n] * 0.5))
        source.append(gather(derived[cursor:cursor + n]))
        cursor += n
    assert cursor == len(derived)
    return (np.concatenate(real), np.concatenate(source))

@dataclass
class Head:
    head: str
    tags: np.ndarray
    beta: np.ndarray
    intercept: np.ndarray
    scale: float
    accuracy: float

def train(job):
    sp, mode = job
    a = PairedVoice(sp, mode)
    if len(a.rows) < 4:
        return
    x, y = observations(a)
    group = 'male' if a.hz < 175 else 'bz'
    labels = [a.on, a.fi]
    folds = a.src % min(5, len(a.rows))
    tables = {}
    log = {}
    for side, obs in [('body', x), ('cue', y)]:
        for base, target in zip(P.models(group), labels):
            name = side + '_' + base.head
            differences = np.zeros(len(x))
            for j in np.unique(folds):
                test = folds == j
                m, prior = calibrate(base, obs, target, ~test)
                differences[test] = margin(m, obs[test], target[test])
            keep = base.label(target) >= 0
            dd = differences[keep]
            correct = dd > 0
            scale = float(max(1.0, np.median(np.abs(dd))))
            acc = float(np.mean(correct))
            log[name] = dict(accuracy=acc, count=len(dd), scale=scale, percentile=np.percentile(dd, [10.0, 50.0, 90.0]))
            m, _ = calibrate(base, obs, target, np.ones(len(x), bool))
            obj = Head(m.head, m.tags.astype('U16'), m.beta, m.intercept, scale, acc)
            for attr, value in vars(obj).items():
                if attr != 'head':
                    tables[name + '_' + attr] = value
    dest = home(mode)
    dest.mkdir(exist_ok=True, parents=True)
    f = dest / (sp + '.npz')
    np.savez(f, **tables)
    dump(dest / (sp + '.json'), dict(source=a.digest, sha=digest(f), measures=log))
    clean()
    print(sp, len(x), np.round([q['accuracy'] for q in log.values()], 3), flush=True)

def load_readers(a):
    d = home(a.mode)
    f = d / (a.sp + '.npz')
    info = read(d / (a.sp + '.json'))
    assert digest(f) == info['sha'] and a.digest == info['source']
    with np.load(f, allow_pickle=False) as z:

        def one(side, head):
            attrs = {k: z[side + '_' + head + '_' + k] for k in Head.__annotations__ if k != 'head'}
            return Head(head, **attrs)
        return [(one('body', q), one('cue', q)) for q in P.CLASSES]
