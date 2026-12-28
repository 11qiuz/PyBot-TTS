"""Paired exploration realization. All syllables follow the original vlx, same path and seed."""
from shared import L,profile,roster,setup
KIT=setup('b')
from dataclasses import replace
import numpy as np
from scipy.special import logsumexp
import reader,capsule,rd_voice3 as v,rd_voice2 as v2
from cells import Stream,filled
import crosspath_core as cc

LN=np.log(10)/10
def offset(x):return logsumexp(x*LN,axis=-1)/LN

# Exact numeric sections from ../relay_rime.py and ../drive.py.
def targets(w,spans,x):
    # Identical cell rule to registered_audio/builder.py, with overlapping cells averaged.
    w=w.astype(float)
    assert x.shape==(len(spans),9,72) and x.dtype==float
    total=np.zeros_like(w)
    count=np.zeros(len(w),int)
    for (_,b,e),u in zip(spans,x,strict=True):
        t=np.arange((b+1)//2,(e+1)//2)
        if not len(t):continue
        v=(9.*((2*t+.5-b)/(e-b))-.5)[:,None]
        j=np.clip(v.astype(int),0,7)
        c=np.clip(v-j,0.,1.)
        y=u[j[:,0]]*(1.-c)+u[j[:,0]+1]*c
        total[t]+=np.clip(1.+2.*np.minimum(v,8.-v),0.,1.)*y
        count[t]+=1
    g=w.copy()
    use=count>0
    assert use.any() and count.max()<=2
    g[use]+=total[use]/count[use,None]
    g[use]+=(offset(w[use])-offset(g[use]))[:,None]
    assert abs(offset(w)-offset(g)).max()<1.e-7
    return g

def voiced(b,ref):
    s=b.s; u=s.f0>0; w=ref['f0']>0
    air=s.noise.copy()
    air[~u&w]=ref['noise'][~u&w]
    air[~w]=1.
    hz=filled(s.f0,246.)*w
    assert np.array_equal(hz[u&w],s.f0[u&w]) and np.array_equal(hz>0,w)
    return replace(b,s=Stream(hz,s.db,air))

def pressure(body,ref):
    t=body.track
    want=ref['level'].astype(float)
    want+=np.percentile(t.level,90.)-np.percentile(want,90.)
    delta=want-t.level
    q=Stream(t.s.f0,t.s.db+delta[:,None],t.s.noise)
    h=np.minimum(2*np.arange(len(body.goal)),len(t.s)-1)
    return replace(body,track=replace(t,s=q,level=want),goal=body.goal+delta[h,None]),delta

def realize(s,p,b,sel,c,body,source,local,assisted,seed):
    primary=s.correct.act(s.maker,assisted)
    refined,_=s.phase.correction(primary,v2.nominal(c))
    tuned=v2.tone_control(s.a,p,b,refined,'bound')
    z=s.boundary.adjust(tuned,p,'local')[0]
    z=v2.preserve(z,v2.retarget(source,b,local,body,tuned,None))
    _,fine,_=v.selected_contrasts(s.a,b,sel,s.midpoints,s.curvature,z)
    pcm=reader.pcm(v.emit_phrase(z,fine,s.a,seed))
    t=z.track
    sig=cc.sig(dict(f0=t.s.f0,level=t.level,db=t.s.db,noise=t.s.noise,wide=z.goal,fine=fine,spans=t.spans))
    return t,sig,pcm,primary.stats

class Stage:
    def __init__(self):
        reader.check()
        self.g=reader.Reader(L/'library',KIT/'voices')
        self.key=self.s=self.map=None
    def load(self,key,count):
        if self.key!=key:
            s=capsule.restore(profile(key,'b').read_bytes(),reader.CLASSES)
            s.a.graph=self.g.g
            assert len(s.a.tracks)==5
            pair,_=cc.candidate_map(count,roster[key]['offsets'],s.a.row,s.a.at)
            self.map=pair[0]
            self.s=s
            self.key=key
        assert len(self.map)==count
        return self.s
    def chunks(self,text,seed):
        return [(t,(seed+104729*i)%2**31)for i,t in enumerate(v.chunks(text))]
    def close(self):
        self.g.close()
