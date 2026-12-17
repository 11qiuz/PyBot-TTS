"""DEV-only. Match underlying phonation gestures from many unrelated
untranscribed speech segments. Oscillator and tract remain electronic."""
from exp13 import *
from exp10 import _write_pcm24
from scipy.ndimage import distance_transform_edt
ROOT14=ROOT/'explore14'
ROOT14.mkdir(exist_ok=True)
def save14(name,c,m,i=0):
    y=waveform(c,m,i)
    assert np.isfinite(y).all()
    _write_pcm24(ROOT14/(name+'.wav'),y)
def continuous(v,f):
    ix=np.flatnonzero(v)
    return np.interp(np.arange(len(v)),ix,np.log2(np.maximum(f[ix],56.))*12.)
def slope(x,k):
    ids=np.arange(len(x))
    return x[(ids+k).clip(0,len(x)-1)]-x[(ids-k).clip(0,len(x)-1)]
class Gesture:
    def __init__(self,c,hz=None):
        self.c=c
        v=c.voiced
        n=len(v)
        db=rms_db(c.log_env)
        f=c.f0_hz
        if hz is None:hz=np.median(f[v])
        self.hz=hz
        active=v&(db>np.percentile(db,94)-21)
        st=continuous(v,f)
        self.rel=p=st-12.*np.log2(hz)
        self.level=np.percentile(db[active],78.)
        self.db=d=db-self.level
        voiced=gf(v.astype(float),1.1)
        lo=gf(np.clip(d,-34.,9.),1.2)
        hi=gf(p,1.4)
        a=lo.clip(-23.,9.)
        b=hi.clip(-11.,10.)
        strength=voiced*(np.clip((a+24.)/15.,0.,1.)*.48+.52)
        soft=v.astype(float)*.62+.38*voiced
        self.prosody=np.column_stack([.19*a,.14*slope(lo,4),.054*slope(lo,12),
            b*.51*strength,.14*gf(b*strength,9.),.59*slope(hi,5)*strength,.26*slope(hi,13)*strength,
            3.6*soft,1.67*slope(voiced,4),1.1*slope(voiced,10),
            .08*(d-lo).clip(-5.,5.),1.*strength, 1.25*c.bap[:,0], .84*c.bap[:,1],
            2.1*(d<-36),.08*(d-lo).clip(-12.,12.)])
        self.gate=soft
        smooth=gf(c.log_env,6.,axis=1)
        a=shape(interp(smooth,FREQ,np.array([312.,472.,612.,740.,920.,1135.,1435.,1720.,2040.,2340.,2640.,2960.,3300.,3880.,4460.,6300.])))
        high=level(c.log_env)
        apower=interp(high,FREQ,np.array([142.,320.,840.,2500.,5200.,8200.]))
        a=a-.45*gf(a,2.8,axis=1)
        valid=voiced*.58+.42
        self.vowel=np.column_stack([a.clip(-2.,2.)*.56*valid[:,None],slope(gf(a,3.,axis=0),6).clip(-1.7,1.7)*.22*valid[:,None],
                             np.clip(apower,-5.,2.)*.25*valid[:,None]])
        self.edge=db<-86.
        self.weight=np.where(v,1.,.0)
        self.level0=db

@dataclass(frozen=True)
class Search:
    texture:float=.58
    penalty:float=2.27
    jump:float=58.
    slope:float=.0
    strict:float=.0

def traj(a,b,p=Search()):
    X=np.ascontiguousarray(np.c_[a.prosody,p.texture*a.vowel],dtype='f')
    Y=np.ascontiguousarray(np.c_[b.prosody,p.texture*b.vowel],dtype='f')
    error=(X*X).sum(1)[:,None]+(Y*Y).sum(1)[None,:]-2.*X@Y.T
    # Hard breaks at separators in the enrollment stream.
    n,m=error.shape
    inf=1.e6
    j=np.arange(m)
    breaks=b.edge
    right=breaks | (j==0)
    far=right|np.roll(right,1)
    one=np.where(right,inf,0.).astype('f')
    two=np.where(far,inf,p.penalty).astype('f')
    trace=np.empty((n,m),dtype=np.int32)
    d=error[0].copy()
    for t in range(1,n):
        root=int(d.argmin())
        advance=np.roll(d,1)+one
        direct=np.roll(d,2)+two
        hold=d+p.penalty*1.08
        s=np.where(advance<=direct,j-1,j-2)
        best=np.minimum(advance,direct)
        s=np.where(best<=hold,s,j)
        best=np.minimum(best,hold)
        gate=.02+.27*np.clip((a.db[t]+27.)/20.,0.,1.)+.71*a.gate[t]
        restart=d[root]+p.jump*gate
        trace[t]=np.where(best<=restart,s,root)
        d=error[t]+np.minimum(best,restart)
    path=np.empty(n,dtype=int)
    path[-1]=k=int(d.argmin())
    for i in reversed(range(1,n)):
        k=path[i-1]=trace[i,k]
    return path,error[np.arange(n),path]

def diagnostics(a,b,k,z):
    c=a.c
    step=np.diff(k)
    v=c.voiced&(a.db>-18.)
    restart=np.r_[True,(step<0)|(step>2)]
    f=v & b.c.voiced[k]
    def avg(y):return round(float(np.mean(y)),3)
    return dict(match=avg(f.sum()/v.sum()),duration=avg(v.sum()/max(1,np.sum(restart&v))),motion=avg(np.diff(k)[v[1:]]==1),
        rms=avg(abs(a.db[f]-b.db[k[f]])),semi=avg(abs(a.rel[f]-b.rel[k[f]])),r=avg(z[f]))

@dataclass(frozen=True)
class Rebuild:
    f0:float=1.
    timbre:float=1.
    low:float=.97
    mid:float=.0
    fine:float=.0
    high:float=.26
    broad:float=.76
    accent:float=.28
    urgency:float=.50
    energy:float=.95
    ap:float=.86
    inner:float=.0
    loose:float=.0
    tilt:float=1.
    phase:float=.68
    attack:float=.0
    jump:float=1.
    voice:float=.0

def clip_pitch(p,hz):
    return np.clip(hz*np.exp2(p/12.),60.,458.)
def lowpass(x,mask,std):
    # Independent weighted smoothing on trusted frames, no jumps from zero fill.
    if x.ndim==2:mask=mask[:,None]
    return gf(x*mask,std,axis=0)/np.maximum(.04,gf(mask.astype(float),std,axis=0))

def rebuild(a,b,k,cfg=Rebuild()):
    g=cfg
    out=a.c.copy()
    v=out.voiced
    y=b.c
    q=y.voiced[k]
    matched=v&q
    quiet=(a.db<-26.)|(b.db[k]<-30.)
    good=matched&~quiet
    diff=np.diff(k)
    cut=np.r_[False,(diff<0)|(diff>2)]
    seam=np.clip(1.-gf(maximum_filter1d(cut.astype(float),2),.89)*g.jump*1.27,0.,1.)
    active=np.clip(gf(good.astype(float),1.4)*1.18,0.,1.)
    # Decompose F0 displacement into a slow lexical correction and a
    # source motion. Preserve continuously measured phonation within words.
    pd=(b.rel[k]-a.rel).clip(-5.7,5.7)
    dyn=gf(pd,.63)-lowpass(pd,good,10.)*(1.-g.accent)
    change=np.clip(dyn,-4.2,4.2)
    carry=lowpass(change,good,1.44)
    w=active*g.f0*(carry+(change-carry)*seam)
    out.f0_hz[v]=clip_pitch(a.rel[v]+w[v],a.hz)
    # Energy displacement follows the breath. Short closures and releases stay local.
    delta=(b.db[k]-a.db).clip(-10.,10.)
    slow=lowpass(delta,good,11.)
    dev=delta-(1.-g.urgency)*slow
    envelope=lowpass(dev,good,1.67)
    ctrl=active*(envelope+seam*(dev-envelope)).clip(-7.5,7.5)
    db=a.level0+g.energy*ctrl*np.where(v,1.,.0)
    # Only the spectral source and its motion, unless testing an upper bound.
    idx=np.flatnonzero(matched)
    e1=level(a.c.log_env[idx])
    e2=level(y.log_env[k[idx]])
    f=y.f0_hz[k[idx]]
    new=out.f0_hz[idx]
    delta=(f-new).clip(-.34*new,.44*new)
    target=np.clip(np.minimum(FREQ/new[:,None],(730.-FREQ)/(730.-new[:,None])),0.,1.)
    e2=level(sample(e2,FREQ[None,:]+target*delta[:,None]*g.phase))
    residual=e2-e1
    # Distinguish a glottal spectral tilt from the changing vowel resonances.
    smooth=gf(residual,5.1,axis=1)
    front=gf(residual,23.,axis=1)
    detail=residual-smooth
    lo=np.interp(FREQ,[0.,192.,305.,415.,600.,860.],[1.,1.,.91,.41,.04,0.])
    hi=np.interp(FREQ,[0.,2600.,4300.,5500.,9600.],[0.,0.,.61,1.,1.])
    mix=(g.low*lo+g.high*hi+g.mid*(1.-lo-hi))
    env=front*g.broad+(smooth-front)*mix+detail*(g.fine*(1.-lo)+g.low*lo)
    e=np.zeros_like(a.c.log_env)
    e[idx]=env
    if g.inner:
        delta=np.zeros_like(e)
        delta[idx]=residual-env
        e+=g.inner*(delta-lowpass(delta,matched,2.85)).clip(-.82,.82)
    base=lowpass(e,matched,1.22)
    z=(base+seam[:,None]*(e-base))
    cap=active*g.timbre
    mask=np.where(matched,.65+.35*active,.0)
    R=level(e1+z[idx]*cap[idx,None])
    out.log_env[idx]=R+DB*db[idx,None]
    out.bap[idx]=np.clip(out.bap[idx]+g.ap*mask[idx,None]*(y.bap[k[idx]]-out.bap[idx]),.002,.98)
    if g.voice>0.:
        # Keep uncertain V/UV decisions isolated from the source of the syllable.
        unsteady=v&~q
        out.bap[unsteady]+=g.voice*(1.-out.bap[unsteady])
    return out
def modes14():
    return dict(rhythm=Rebuild(timbre=.0),phon=Rebuild(),src=Rebuild(accent=.62,broad=.86,high=.42,mid=.18,inner=.55,fine=.48,jump=.66),
                  source=Rebuild(f0=0.,energy=0.,ap=.0,high=.45,broad=.93,mid=.05,fine=.64,inner=.29),
                  hard=Rebuild(accent=1.,urgency=1.,broad=1.,mid=.51,low=1.,high=.95,inner=.9,fine=.78,ap=.98,jump=.44,voice=.64))
def prep14(p,cl,r,i):
    u,out,hz=units(p,cl,testset()[i])
    old=relieve(out.copy(),u,p.arcs)
    cc=r.paint(u.control,out,hz,Tone(low=1.,body=1.,high=1.,detail=1.,air=.0))
    relieve(cc,u,p.arcs)
    base=smooth_env(cc,hz,1.,.0,.85,1.)
    return u,old,base

def run14(sp,ids=None):
    p=Planner.load()
    e,cl=bind(p,sp)
    r=Color(part(p.voice),e.frames)
    b=Gesture(decode(e.frames))
    diag={}
    if ids is None:ids=[4,7,26,0,28]
    for i in ids:
        u,old,x=prep14(p,cl,r,i)
        a=Gesture(x,b.hz)
        k,z=traj(a,b)
        diag[i]=diagnostics(a,b,k,z)
        print(sp,i,diag[i],flush=True)
        save14(f'{sp}_base_{i}',x,e,i)
        save14(f'{sp}_old_{i}',old,e,i)
        for label,cfg in modes14().items():
            c=rebuild(a,b,k,cfg)
            save14(f'{sp}_{label}_{i}',c,e,i)
    (ROOT14/(sp+'_diag.json')).write_text(json.dumps(diag,indent=2),'utf8')
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(run14,['welt','ssb0073','ssb0005','sparkle']))
