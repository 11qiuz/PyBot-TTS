"""Compare the same aligned vowel windows with either independent pitch tracker."""
from __future__ import annotations

import numpy as np


def landmarks(h,z):
    return np.rint(np.linspace(.16,.79,11)*(z-h-1)+h).astype(int)


def trend(y):
    """Endpoint change and supported central valley. Use no ground-truth pitch."""
    return (np.mean(y[:,-2:],axis=1)-np.mean(y[:,:2],axis=1),
            (np.mean(y[:,:2],axis=1)+np.mean(y[:,-2:],axis=1))*.5-np.mean(y[:,4:7],axis=1))


def risk(ref,test):
    if ref.lexical!=test.lexical:
        raise ValueError("A changed pronunciation sequence")
    before,valley = trend(ref.pitch)
    after,bend = trend(test.pitch)
    results = []
    for i,(ch,_,_,tone) in enumerate(ref.lexical):
        if not 1<=tone<=4:
            continue
        trace = bool(np.isfinite(before[i]) and abs(before[i])>1.)
        measured = trace and np.isfinite(after[i])
        has_dip = bool(tone==3 and np.isfinite(valley[i]) and valley[i]>.75)
        dip = has_dip and np.isfinite(bend[i])
        def clean(x):
            return float(x) if np.isfinite(x) else None
        results.append(dict(index=i,char=ch,tone=tone,eligible=int(trace),tracked=int(measured),
                    reversal=int(measured and before[i]*after[i]<=0),
                    flatten=int(measured and abs(after[i])<.5*abs(before[i])),
                    dip_eligible=int(has_dip),dip_tracked=int(dip),dip_lost=int(dip and bend[i]<=0),
                    ref_delta=clean(before[i]),wave_delta=clean(after[i]),
                    ref_dip=clean(valley[i]) if tone==3 else None,dip=clean(bend[i]) if tone==3 else None))
    return results


def combine(records):
    keys = ("eligible","tracked","reversal","flatten","dip_eligible","dip_tracked","dip_lost")
    return dict(n=len(records),**{k:sum(r[k] for r in records) for k in keys})
