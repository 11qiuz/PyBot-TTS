"""Transfer vowel motion with a segment path, then deform its harmonic axis."""
from exp10 import *
from tools.naturalness.zh_p9_trajectory_match import _indices
from exp_20_pybot_larynx.clone.profile import mel_dct_to_log_env
from scipy.ndimage import map_coordinates
from scipy.special import logsumexp

def sample(x,hz):
    loc=np.clip(hz*(512./12000.),0.,512.)
    i=loc.astype(int)
    k=np.arange(len(i))[:,None]
    return x[k,i]+(loc-i)*(x[k,np.minimum(i+1,512)]-x[k,i])
def measure(x,f):
    g=np.arange(1.,10.)
    return sample(x,f[:,None]*g[None,:])
def level(x):
    return x-DB*rms_db(x)[:,None]
def dmask(v):
    # isolate each voiced region for all temporal differences
    k=np.arange(len(v))
    prev=np.maximum.accumulate(np.where(~v,k,-1))+1
    nex=np.minimum.accumulate(np.where(~v,k,len(v))[::-1])[::-1]-1
    return np.minimum(k-prev,nex-k)

def move(x,ids):
    i=np.arange(len(x))
    before=i-np.r_[False,np.diff(ids)==1].astype(int)
    after=i+np.r_[np.diff(ids)==1,False].astype(int)
    return .5*(x[after]-x[before])

@dataclass(frozen=True)
class Fit:
    source:float=.5
    path:float=6.
    pitch:float=.10
    energy:float=.22
    weight:float=.6
    vel:float=1.
    bend:float=.83
    axismix:float=1.
    roll:float=.36
    middle:float=.39
    low:float=.8
    high:float=.89
    detail:float=.94
    air:float=.49
    jump:float=1.15
    smooth:float=.67
    align:float=1.
    rate:float=.0
    uv:float=.0
    aspect:float=.0
    shift:float=0.
    relax:float=.0

def path(weights,ids,frames,cfg):
    # weights are a local emission cost. For every reference state the
    # dynamic program may advance 0, 1, 2, or restart from another state.
    m,n=weights.shape
    ix=np.arange(n)
    back=np.empty((m,n),np.int32)
    one=np.r_[False,np.diff(frames)==1]
    two=one & np.roll(one,1)
    step1=np.where(one,.0,1.e5)
    step2=np.where(two,.50,1.e5)
    cost=weights[0].copy()
    for i in range(1,m):
        j=cost.argmin()
        k=ids[i]-ids[i-1]
        cont=np.stack([cost+.58,np.roll(cost,1)+step1,np.roll(cost,2)+step2],axis=0)
        win=np.argmin(cont,axis=0)
        advance=cont[win,ix]
        restart=cost[j]+cfg.path*np.exp(-.87*(k-1))
        cart=advance<restart
        back[i]=np.where(cart,ix-win,j)
        cost=weights[i]+np.minimum(advance,restart)
    best=int(cost.argmin())
    result=[best]
    for i in range(m-1,0,-1):
        best=back[i,best]
        result.append(best)
    return np.array(result[::-1])
def localwarp(q,z):
    # Estimate displacement from the tilt-normalized envelopes at successive
    # frequency scales. Smoothly regularize spatial and temporal derivatives.
    # Output units are frequency bins on the 1024-point grid.
    dx=np.zeros_like(q)
    grid=np.arange(q.shape[1],dtype=float)[None,:]+np.zeros_like(q)
    bound=np.interp(FREQ,[0,180,550,1200,2550,4700,7800,12000],[.0,.0,95.,152.,208.,260.,360.,1.])/FREQ[1]
    for width,span in [(9.,24.),(4.25,16.),(2.4,10.)]:
        aim=gf(q,width,axis=1)
        ref=gf(z,width,axis=1)
        warped=sample(ref,(grid+dx)*FREQ[1])
        z0=warped-aim
        d=(np.gradient(warped,axis=1)+np.gradient(aim,axis=1))*.5
        bias=gf(z0,span,axis=1)
        delta=gf(d*(bias-z0),span*.56,axis=1)/(gf(d*d,span*.56,axis=1)+.0012)
        dx=(dx+gf(delta,.95,axis=0)).clip(-bound,bound)
    return gf(dx,4.,axis=1)
class Transfer:
    def __init__(self,e,cl):
        self.m=m=cl.speaker.voiced
        self.t=m.motion
        a=e.frames
        ix=_indices(a,True,np.percentile(a[:,1],95)-24.,6000,contiguous=True)
        self.idx=ix
        r=a[ix]
        self.pitch=r[:,0]
        self.level=r[:,1]-np.percentile(r[:,1],75.)
        self.bap=r[:,2:8]
        self.ref=level(mel_dct_to_log_env(r[:,8:]))
        self.y=self.t.keys
        self.dy=move(self.y,ix)
        self.bias=self.t.bias+(self.y*self.y).sum(1)
        self.harm=measure(self.ref,self.pitch)
    def query(self,u,out,cfg):
        src=u.control;m=self.m
        ids=np.flatnonzero(out.voiced & src.voiced)
        level0=rms_db(src.log_env[ids])
        warp=interp(src.log_env[ids],FREQ,m.axis)
        x=shape(interp(warp,FREQ,BAND))
        q=m.query(x,src.f0_hz[ids],level0,src.bap[ids])
        dx=move(q,ids)
        t=self.t
        h=out.f0_hz[ids]
        a=(q*q).sum(1)[:,None]+(self.y*self.y).sum(1)[None,:]-2.*q@self.y.T
        a-=cfg.weight*self.bias
        if cfg.vel:
            a+=cfg.vel*(-2.*dx@self.dy.T+(self.dy*self.dy).sum(1)[None,:])
        a=a/t.temp
        a+=cfg.pitch*(12*np.log2(h[:,None]/self.pitch[None,:]))**2
        a+=cfg.energy*.11*((level0-m.sl)[:,None]-self.level[None,:])**2
        k=path(a,ids,self.idx,cfg)
        return ids,k,x,warp
    def apply(self,u,base,cfg,show=False,cache=None):
        out=base.copy()
        src=u.control
        ids,k,x,warp=cache if cache is not None else self.query(u,base,cfg)
        f=out.f0_hz[ids]
        length=len(ids)
        pos=self.idx[k]
        return0=np.r_[True,(np.diff(pos)<0)|(np.diff(pos)>2)|(np.diff(ids)!=1)]
        if show:print('segment',cfg.path,length,return0.sum(),round(length/return0.sum(),1),
                      'error',round(np.mean(abs(12.*np.log2(f/self.pitch[k]))),2),flush=True)
        # Centered conditional estimate anchors uncertain vowel regions.
        broad=self.m.dist.baseline(x)
        broad=level(interp(broad,BAND,FREQ))
        env=level(out.log_env[ids])
        prior=level((1.-cfg.source)*env+cfg.source*broad)
        n=np.arange(length)
        h=self.pitch[k]
        ref=self.ref[k]
        # First map the reference H1-H2 onto the desired pitch cycle.
        sh=np.log2(h/f).clip(-.41,.41)[:,None]
        pivot=np.maximum(2.2*f,265.)[:,None]
        anchor=np.clip(1.-(FREQ[None,:]-pivot)/np.maximum(400.,1.65*pivot),0.,1.)
        freq=FREQ[None,:]*np.exp2(cfg.bend*sh*anchor)
        # Retain sharp mobile formants by displacing rather than averaging.
        if cfg.align:
            dev=localwarp(prior,sample(ref,freq))*FREQ[1]
            freq+=cfg.align*dev*(1.-anchor)
        freq=np.maximum.accumulate(freq,axis=1)
        real=level(sample(ref,freq))
        # Respect unvoiced boundaries and smooth the state jumps in parameter space.
        delta=real-prior
        smooth=gf(delta,6.,axis=1)
        fine=delta-smooth
        band=np.interp(FREQ,[0,180,450,970,1900,2700,3600,6900,10000],[cfg.low,cfg.low,cfg.middle,cfg.middle,cfg.middle,.5*(cfg.high+cfg.middle),cfg.high,cfg.high,cfg.high])
        corr=band*smooth+cfg.detail*fine
        t=gf(return0.astype(float),1.2)
        mod=np.minimum(1.,cfg.jump*t*2.)
        target=prior+corr+mod[:,None]*(gf(corr,1.26,axis=0)-corr)
        target=target+cfg.smooth*(gf(target,.64,axis=0)-target)
        db=rms_db(out.log_env[ids])
        db+=cfg.energy*(self.level[k]+self.m.sl-db).clip(-6.,5.)
        out.log_env[ids]=level(target)+DB*db[:,None]
        out.bap[ids]=np.clip(out.bap[ids]+cfg.air*(self.bap[k]-out.bap[ids]),.004,.96)
        pitch_shift=gf(np.log(h/f),1.42).clip(-.11,.11)
        micro=np.log(h)-gf(np.log(h),1.15)
        out.f0_hz[ids]=np.clip(f*np.exp(.45*cfg.pitch*pitch_shift+cfg.roll*micro.clip(-.04,.04)),60.,490.)
        if cfg.uv:
            j=~src.voiced
            goal=level(out.log_env[j])*(1.-cfg.uv)+cfg.uv*level(src.log_env[j])
            out.log_env[j]=level(goal)+DB*rms_db(out.log_env[j])[:,None]
        return out
def options10():
    return dict(key=Fit(),exact=Fit(align=.73,middle=.79,low=1.,high=1.,detail=1.,source=.2,air=.76,smooth=.36,path=9.),
                pulse=Fit(align=0.,middle=.20,low=.71,high=.53,detail=.88,source=.75,path=14.,air=.88,pitch=.24),
                ref=Fit(align=0.,bend=.2,middle=1.,low=1.,high=1.,detail=1.,source=.1,path=20.,jump=.7,uv=.4,air=1.,energy=.44,smooth=.32))
def cases(sp,ids=None):
    if ids is None:ids=[4,7,13,0,26,8,29]
    p=Planner.load();e,cl=bind(p,sp);m=cl.speaker
    rate=1.+.7*(m.cadence.rate(1.)-1.)
    r=Transfer(e,cl)
    for i in ids:
        txt=testset()[i]
        u=p.prepare(txt,rate=rate)
        out=m.convert(u)
        restore_level(u.control,out)
        for k,cfg in options10().items():
            b=r.apply(u,out,cfg,show=i==4)
            relieve(b,u,p.arcs)
            save(f'{sp}_{k}_{i}',b,m,i)
        print('done',sp,i,flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(cases,['welt','ssb0005','sparkle','ssb0073']))
