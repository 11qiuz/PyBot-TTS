from exp8_pressure import *
from scipy.ndimage import minimum_filter1d,maximum_filter1d

@dataclass(frozen=True)
class Breath:
    noexcite:float=.43
    donor:float=.68
    fatigue:float=1.
    curve:float=.78
    dry:float=.22
    accent:float=1.
    noise:float=.55
    transition:float=.90
    glide:float=.82
    lengthen:float=1.
    stress:float=.0
    post:float=.52
    short:float=.91
    long:float=.29
    gaps:float=.0
    close:float=.42
    cascade:float=.0

def relieve(c,u,A,b):
    v=c.voiced
    q=c.f0_hz
    x=rms_db(c.log_env)
    if not v.any():return c
    k=np.flatnonzero(v)
    hz=np.median(q[k]);st=12.*np.log2(q[k]/hz)
    pos=np.arange(len(v))
    f=np.interp(pos,k,st)
    aperiodic=np.zeros(len(v))
    joins=np.zeros(len(v))
    fatigue=np.zeros(len(v))
    ends=np.zeros(len(v))
    inside=np.zeros(len(v),bool)
    for j,(w,(l,s,r)) in enumerate(zip(u.units,u.spans)):
        a,d,L,R=w['pair']
        y=w['expect']
        on,z,right=get_time(w,l,s,r)
        y0=np.interp(z,np.arange(N),y[VOICING])
        er=np.interp(z,np.arange(N),A.r[a,VOICING])*(1.-right)+np.interp(z,np.arange(N),A.r[d,VOICING])*right
        weak=1.-(y0+b.donor*er)
        other= np.maximum((.84-y0)*.98,.0)
        ap=np.maximum(weak,other)
        ap[on]*=.13
        aperiodic[l:r]=ap.clip(.0,1.)
        inside[s:r]=True
        if w['tone']==3:fatigue[s:r]=.86
        if w['tone']==2:fatigue[s:r]=.22
        if w['tone']==5:fatigue[s:r]=.33
        if w['pause_after_ms']>=35. or j+1==len(u.spans):
            ends[s:r]=np.linspace(0.,1.,r-s)**2
        if j and u.spans[j-1][-1]==l:
            prev=u.spans[j-1][1]
            if v[l-1] and v[l] and w['onset'] in ('','l','m','n','r'):
                joins[l-1:l+1]=1.
    under=gf(aperiodic,1.28)
    low=np.clip((-gf(f,2.05)-2.)/4.8,.0,1.)
    weak=np.clip((np.percentile(x[v],75)-x-4.)/11.,.0,1.)
    mask=(.78*under+.16*low*(.56+fatigue)+.1*weak+.17*ends).clip(.0,1.)
    power=np.maximum(.0,mask-.09)/.91
    # No hard gate in strong vowels unless there is sustained loss of
    # harmonicity in comparable speech. Never erase a whole nucleus.
    off=inside&(mask>b.noexcite)&(under>.22)
    off|=(ends>.77)&(weak>.69)&(under>.12)
    off&=maximum_filter1d(minimum_filter1d(off,3),3)
    for l,s,r in u.spans:
        if (v[s:r]&~off[s:r]).sum()<min(5,(r-s)//3):
            off[s:r]=False
    if b.noexcite>=1.:off[:]=False
    v[off]=False
    # A partly periodic low vowel can be irregular between cycles.
    if c.jitter_frac is None:c.jitter_frac=np.full(len(v),.0055)
    if c.shimmer_frac is None:c.shimmer_frac=np.full(len(v),.025)
    c.jitter_frac[:]=np.clip(c.jitter_frac+.064*power*b.fatigue,.0,.105)
    c.shimmer_frac[:]=np.clip(c.shimmer_frac+.13*power*b.fatigue,.0,.21)
    c.bap[v,:4]=np.clip(c.bap[v,:4]+b.noise*power[v,None]*[.78,.76,.56,.42],.004,.84)
    gain=-b.dry*gf(2.7*power+3.8*off,1.15)
    c.log_env[:]+=DB*gain[:,None]
    k=np.flatnonzero(v)
    if len(k):
        f=np.interp(pos,k,f[k])
        if b.transition:
            w=maximum_filter1d(joins,9)
            w=gf(w,2.54)
            avg=gf(f,4.83)
            drift=avg-f
            f+=b.transition*w*drift.clip(-3.,3.)
        q[v]=hz*np.exp2(f[k]/12.)
    q[~v]=0.
    return c
def choose(P,G,A,txt,a,t,b,rate=1.):
    words=P.plan(plan(txt),ParseCfg(short=b.short,long=b.long))
    A.plan(words,a)
    track=Track(lanczos=.93,native=.65,texture=.29,duration=t.duration,onset_scale=t.duration_on)
    u=mixed(G,words,rate,track,bridge=a.revoice,render_fn=rime8)
    A.paint(u,a)
    return effort(u,A,t)
def variants():
    a,t=styles()['pool']
    a=replace(a,length=.94,dynamic=1.09,contour=.88,spread=1.10)
    t=replace(t,color=0.,curve=.69,post=.52)
    b=Breath()
    return dict(air=(a,t,b),creak=(a,t,replace(b,noexcite=1.,fatigue=1.33,noise=1.2,dry=.34)),
                letgo=(a,t,replace(b,noexcite=.32,donor=.83,dry=.46,noise=.73,short=1.45)),
                shape=(replace(a,contour=.66,dynamic=.82,emphasis=.75,spread=1.15),t,replace(b,short=1.5,noexcite=.45,donor=.55,noise=.83)))
def say(P,G,A,txt,a,t,b,m=None):
    rate=m.cadence.rate(1.) if m is not None else 1.
    u=choose(P,G,A,txt,a,t,b,rate)
    c=outp(m,u,t) if m is not None else u.control
    return replace(u,control=relieve(c,u,A,b))

def one(sp,ids=None):
    v=Voice();P,G,A=loadp(v)
    if sp!='bz':
        e,m=voice(v,sp);adjust(m,1.29)
    else:m=None
    for i in (ids if ids is not None else ([50,22,46,1,40,7,104,126,129,113] if sp=='bz' else [4,7,0,8,13,26,29,33])):
        txt=text8(i) if sp=='bz' else textset()[i]
        for name,(a,t,b) in variants().items():
            u=say(P,G,A,txt,a,t,b,m)
            save8(f'{sp}_{name}_{i}',u.control,m or v,seed=(2026 if sp=='bz' else STUDIO_SEED+i))
            if sp=='bz' and i==50:
                print(name,notation(u.units),[np.count_nonzero(~u.control.voiced[s:r]) for l,s,r in u.spans],flush=True)
        print(sp,i,flush=True)
def runone(i,v,g,h):
    if not hasattr(g,'m'):g.m=loadp(v)
    return {k:say(*g.m,text8(i),a,t,b) for k,(a,t,b) in variants().items()}
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(one,['bz','welt','ssb0005','ssb0073','sparkle']))
