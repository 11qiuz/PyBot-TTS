"""Clock mapping for guides only and physical sample lookup for two different five-take archives."""
from dataclasses import replace
import numpy as np
import hashlib,io

def grid(tr):
    return dict(n=len(tr.s),spans=tr.spans.astype(int).tolist())

def phone(p):
    return [[w['onset'],w['final'],str(w['tone'])]for w in p.words]

def knots(g):
    s=np.asarray(g['spans'],float).copy()
    assert s.ndim==2 and s.shape[1]==3 and s.min()>=0 and s.max()<=g['n'] and (np.diff(s,axis=1)>=0).all()
    over=s[:-1,2]>s[1:,0]
    v=(s[:-1,2]+s[1:,0])/2.
    s[:-1,2]=np.where(over,v,s[:-1,2]);s[1:,0]=np.where(over,v,s[1:,0])
    # A zero-length onset must stay empty after the shared boundary moves.
    s[:,1]=s[:,1].clip(s[:,0],s[:,2])
    h=np.r_[0.,s.ravel(),g['n']]
    assert (np.diff(h)>=0).all()
    return h

def times(g,goal):
    s=knots(g);t=knots(goal)
    assert s.shape==t.shape
    x=np.arange(goal['n'])+.5
    j=np.searchsorted(t,x,side='right')
    alpha=(x-t[j-1])/(t[j]-t[j-1])
    y=s[j-1]+alpha*(s[j]-s[j-1])-.5
    assert (np.diff(y)>=-1.e-9).all()
    return y.clip(0,g['n']-1)
def warp(tr,goal):
    g=grid(tr)
    y=times(g,goal)
    a=np.floor(y).astype(int);b=np.minimum(a+1,g['n']-1)
    w=y-a
    j=np.where(w>.5,b,a)
    def mix(z):
        frac=w[:,None] if z.ndim==2 else w
        return z[a]+frac*(z[b]-z[a])
    s=tr.s
    ok=s.f0>0
    mask=ok[j]
    log=np.log(np.maximum(1.,s.f0))
    hz=np.where(ok[a]&ok[b],np.exp(mix(log)),s.f0[j])
    air=mix(s.noise)
    cross=ok[a]!=ok[b]
    air[cross]=s.noise[j[cross]]
    z=s.__class__(hz,mix(s.db),air.clip(0.,1.))
    assert np.array_equal(mask,hz>0) and np.all(np.isfinite(hz))
    return replace(tr,s=z,level=mix(tr.level),spans=np.asarray(goal['spans'],dtype=tr.spans.dtype))

def candidate_map(Acount,origin,rows,at):
    # One definition of equality, on the raw 24 kHz coordinates.
    origin=np.asarray(origin,dtype='i8')
    r=np.asarray(rows,int);x=np.asarray(at,dtype='i8')
    assert r.ndim==x.ndim==1 and set(r)==set(range(5)) and r.shape==x.shape
    assert origin.shape==(6,)and origin[0]==0 and Acount==((origin[-1]+119)//120)//2+1
    sample=np.arange(Acount)*240
    ar=np.searchsorted(origin[1:],sample,side='right').clip(max=4)
    valid=sample<origin[ar+1]-4320
    pos=origin[r]+120*x
    assert (x>=0).all()and np.all(pos<origin[r+1]-4320)
    ab=np.full(len(sample),-1,int);ba=np.full(len(r),-1,int)
    for k in range(5):
        a=np.flatnonzero((ar==k)&valid);b=np.flatnonzero(r==k)
        assert np.all(np.diff(pos[b])>0)
        d=np.abs(sample[a,None]-pos[b][None,:])
        ab[a]=b[d.argmin(axis=1)]
        ba[b]=a[d.argmin(axis=0)]
    assert (ba>=0).all()and np.array_equal(valid,ab>=0)
    assert np.all(r[ab[valid]]==ar[valid])and np.all(ar[ba]==r)
    def desc(a,b):
        q=np.abs(a-b)
        return dict(n=len(q),equal=int((q==0).sum()),max=int(q.max()),total=int(q.sum()))
    return (ab,ba,sample,pos),dict(toB=desc(sample[valid],pos[ab[valid]]),toA=desc(pos,sample[ba]),padding=int((~valid).sum()))
def exchange(pair,adraw,bpath):
    ab,ba,sample,pos=pair
    apath=adraw.path
    assert len(bpath)==len(apath)==len(adraw.query.s)//2+1
    ahit=ab[apath]>=0
    a2b=np.where(ahit,ab[apath],bpath)
    b2a=ba[bpath]
    i=np.minimum(2*np.arange(len(apath)),len(adraw.query.s)-1)
    v=adraw.query.s.f0[i]>0
    lev=adraw.query.level[i];loud=lev>np.percentile(lev,90)-25
    def desc(t,s,r):
        d=np.abs(t-s)
        return dict(n=len(t),equal=int((d==0).sum()),max=int(d.max()),total=int(d.sum()),roundtrip=int(r.sum()),over5ms=int((d>120).sum()))
    assert len(apath[ahit])
    out=dict(n=len(apath),same=int((a2b[ahit]==bpath[ahit]).sum()),padding=int((~ahit).sum()),pad_voice=int((v&~ahit).sum()),
        pad_active=int((loud&~ahit).sum()),pad_active_voice=int((loud&~ahit&v).sum()),voice=int(v.sum()),active=int(loud.sum()),
        toB=desc(sample[apath[ahit]],pos[a2b[ahit]],ba[a2b[ahit]]==apath[ahit]),toA=desc(pos[bpath],sample[b2a],ab[b2a]==bpath))
    return a2b,b2a,out
def sig(arrays):
    h=hashlib.sha256()
    for k in sorted(arrays):
        t=np.ascontiguousarray(arrays[k]);assert t.dtype.kind in 'bif' and np.isfinite(t).all()
        h.update(str((k,t.shape,t.dtype.str)).encode());h.update(t.tobytes())
    return h.hexdigest()
def persist(out,uid,arm,pcm,command,ctrl):
    assert arm in ['aab','aba','abb','baa','bab','bba']and uid.replace('-','').replace('_','').isalnum()
    t=out/f'{uid}-{arm}.wav'
    q=t.with_suffix('.npz')
    f=io.BytesIO();np.savez(f,**ctrl)
    data=[pcm,f.getvalue()]
    for p,x in zip((t,q),data):
        if not p.exists():
            with p.open('xb')as fd:fd.write(x)
        assert p.read_bytes()==x
    h,c=[hashlib.sha256(x).hexdigest()for x in data]
    return dict(arm=arm,command=sig(command),sha256=h,sha=c)
