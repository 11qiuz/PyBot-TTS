from exp14 import *
from exp10_tract import sample,level
from scipy.interpolate import PchipInterpolator

def cover(c,x):
    def point(y):
        i=x.astype(int)
        d=x-i
        j=np.minimum(i+1,len(y)-1)
        return y[i]+(y[j]-y[i])*(d if y.ndim==1 else d[:,None])
    out=c.copy()
    a=np.rint(x).astype(int)
    for name in vars(out):
        y=getattr(c,name)
        if isinstance(y,np.ndarray) and len(y)==len(c.voiced):
            if name=='voiced':setattr(out,name,y[a])
            elif name=='f0_hz':
                f=point(continuous(c.voiced,c.f0_hz))
                setattr(out,name,np.where(c.voiced[a],np.exp2(f/12.),0.))
            else:setattr(out,name,point(y))
    return out

def flip(a,b,k,amount=1.):
    # Let the enrolled gesture run near its original duration as long as
    # the word can be articulated without excessive compression.
    dk=np.diff(k)
    valid=(abs(dk-1)<=1)
    dx=np.where(valid,dk.astype(float)-1.,0.)
    confident=np.minimum(a.gate[:-1],a.gate[1:])
    smooth=gf(dx,2.4)
    step=1.+amount*(gf(.96*confident,2.)*smooth).clip(-.36,.43)
    dest=np.r_[0.,np.cumsum(step)]
    intervals=np.arange(int(round(dest[-1]))+1)
    pos=np.interp(intervals,dest,np.arange(len(k)))
    na=Gesture(cover(a.c,pos),a.hz)
    idx=np.rint(pos).astype(int)
    jump=np.r_[True,~valid]
    parts=np.cumsum(jump)
    mid=(pos+0.5).astype(int)
    j=pos.astype(int)
    l=np.minimum(j+1,len(k)-1)
    drift=(pos-j)*(k[l]-k[j])
    exact=np.where(parts[j]==parts[l],k[j]+drift,k[idx])
    key=np.rint(exact).astype(int)
    return na,key

@dataclass(frozen=True)
class Att:
    f0:float=1.
    contour:float=.71
    gain:float=.94
    breath:float=.85
    low:float=.72
    high:float=.86
    upper:float=.0
    middle:float=.0
    detail:float=.0
    active:float=.0
    reg:float=.75
    clock:float=.0
    change:float=.93
    tilt:float=.0
    air:float=.0

def phon(a,b,k,cfg=Att()):
    g=cfg
    if cfg.clock:
        a,k=flip(a,b,k,cfg.clock)
    out=a.c.copy()
    y=b.c
    v=out.voiced
    paired=y.voiced[k]&v
    n=len(v)
    safe=paired&(b.db[k]>-26.)&(a.db>-25.)
    sn=np.clip(gf(safe.astype(float),1.2)*1.13,0.,1.)
    jumps=np.r_[False,abs(np.diff(k)-1)>1]
    join=gf(maximum_filter1d(jumps.astype(float),2),1.25)
    frac=1.-np.clip(join*1.65,.0,1.)
    def mix(w,contour,limit,span=11.,s=1.):
        d=w.clip(-limit,limit)
        aim=d-contour*lowpass(d,safe,span)
        core=lowpass(aim,safe,1.16*s)
        return (core+frac*(aim-core))*sn
    p=mix(b.rel[k]-a.rel,1.-g.contour,5.1)
    pitch=a.rel+p*g.f0
    out.f0_hz[v]=clip_pitch(pitch[v],a.hz)
    lev=mix(b.db[k]-a.db,1.-g.reg,8.2,span=9.)
    base=a.level0+lev*g.gain*(.18+.82*v)
    ap=y.bap[k]
    gap=(~y.voiced[k])&v
    out.bap[paired]+=g.breath*(ap[paired]-out.bap[paired])
    out.bap[gap]+=g.air*(1.-out.bap[gap])
    delta=level(y.log_env[k])-level(out.log_env)
    if np.any(paired):
        j=paired
        f=out.f0_hz[j]
        h=y.f0_hz[k[j]]
        g1=np.minimum(FREQ[None,:]/f[:,None],(700.-FREQ)/(700.-f[:,None])).clip(.0,1.)
        move=g1*((h-f).clip(-.26*f,.32*f))[:,None]
        delta[j]=level(sample(y.log_env[k[j]],FREQ+move))-level(out.log_env[j])
    # Formant-preserving spectral transfer. Use deviations on the slowly
    # moving tilt axes evaluated over complete voiced events.
    bands=np.array([0.,155.,290.,430.,600.,900.,1350.,2050.,3050.,4450.,6850.,9200.,12000.])
    axes=np.interp(FREQ,[0,150,400,800,2800,4550,6500,12000],[1.,1.,.23,0.,0.,.35,1.,1.])
    # Estimate spectral tilt in low-frequency harmonic coordinates.
    ff=np.log2(FREQ.clip(180.,9200.)/1300.)
    mat=np.array([np.ones_like(ff),ff,ff*ff-.32,ff**3-5.*ff])
    ix=np.searchsorted(FREQ,np.geomspace(120.,10800.,96))
    coef=delta[:,ix]@np.linalg.pinv(mat[:,ix])
    tilt=coef@mat
    # Direct energy redistribution around H1 and the 0.8-3 kHz body.
    ylow=np.interp(FREQ,[0,140,205,305,440,620],[1.,1.,.89,.54,.10,.0])
    yhigh=np.interp(FREQ,[0,2600,3400,4370,6500],[.0,.0,.20,.68,1.])
    wide=gf(delta,12.,axis=1)
    fine=delta-gf(delta,4.,axis=1)
    body=gf(delta,4.,axis=1)-tilt
    env=g.tilt*tilt
    env+=body*(g.middle*(1.-ylow-yhigh)+ylow*g.low+yhigh*g.high)
    env+=fine*(g.detail*(1.-ylow)+g.low*ylow)
    env+=(wide-tilt)*g.upper
    res=delta-env
    env+=g.active*(res-lowpass(res,safe,2.4)).clip(-.67,.67)
    near=lowpass(env,safe,1.34)
    masked=(near+(env-near)*frac[:,None])*(sn*paired*g.change)[:,None]
    out.log_env[:]=level(out.log_env+masked)+DB*base[:,None]
    return out
def configs():
    return {
     'pulse': (Search(.45,2.,89.),Att(low=.21,high=.13,tilt=.35,clock=1.,contour=.77,air=.66)),
     'glottal': (Search(.97,3.8,72.),Att(low=.68,high=.16,tilt=.84,clock=.82,active=.32,detail=.22,air=.41)),
     'voicing': (Search(1.35,3.2,66.),Att(low=1.,high=.18,tilt=.80,clock=.0,active=.50,detail=.56,air=.74,contour=.36)),
     'carry': (Search(1.84,4.7,62.),Att(low=.94,high=.24,tilt=.86,clock=.65,middle=.22,active=.41,upper=.08,detail=.60,air=.49,contour=.43)),
     'solo': (Search(.22,1.62,89.),Att(low=.0,high=.0,tilt=.0,clock=1.,contour=.92,reg=.96,air=.99)),
    }
def run(sp):
    p=Planner.load()
    e,cl=bind(p,sp)
    r=Color(part(p.voice),e.frames)
    b=Gesture(decode(e.frames))
    for i in (4,7,26,28,0):
        u,old,x=prep14(p,cl,r,i)
        a=Gesture(x,b.hz)
        for label,(ss,cfg) in configs().items():
            k,z=traj(a,b,ss)
            c=phon(a,b,k,cfg)
            save14(f'{sp}_{label}_{i}',c,e,i)
        print(sp,i,flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(run,['welt','ssb0073','ssb0005','sparkle']))
