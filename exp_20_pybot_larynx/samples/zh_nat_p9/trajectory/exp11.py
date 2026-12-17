"""Pitch-synchronous calibration on unlabelled spectra, no nearest frame lookup."""
from exp10 import *
from exp10 import _write_pcm24
from exp10_tract import sample,measure,level
from exp10_ee import part,take_profile
from tools.naturalness.zh_p9_trajectory import decode
from tools.naturalness.zh_p9_trajectory_index import unpack
from tools.naturalness.zh_p9_clone.articulation import rime
from tools.naturalness.zh_p9_trajectory_match import _covariance_map
from exp_20_pybot_larynx.clone.profile import mel_dct_to_log_env
from scipy.fft import dct
from scipy.ndimage import gaussian_filter
from scipy.linalg import hadamard
from types import SimpleNamespace
ROOT11=ROOT/'explore11'
ROOT11.mkdir(exist_ok=True)
def emit(name,c,m,i=0):
    y=synthesize_larynx_v2(c,seed=STUDIO_SEED+i,coherent_phasor=m.phasor,coh_mix=.73,uv_level_boost_db=.35)
    _write_pcm24(ROOT11/(name+'.wav'),y)
def units(p,cl,txt):
    speed=1.+.70*(cl.speaker.cadence.rate(1.)-1.)
    u=p.prepare(txt,rate=speed)
    native=measured_hz(p,u,speed)
    out=cl.speaker.convert(u)
    restore_level(u.control,out)
    return u,out,native
def measured_hz(p,u,speed):
    v=p.voice
    h=np.zeros(len(u.control.voiced))
    for w,(l,s,r) in zip(u.units,u.spans):
        j=w['join']
        if 'onset_from' in w:continue
        x,split,change=rime(v,w,j,Selection(pitch=.0),speed)
        assert s-l==split and len(x)==r-l
        a=v.tokens[j.head];b=v.tokens[j.tail]
        if change is not None:
            offset=np.arange(len(x))-change
            alpha=np.clip(.5+offset/7.,0.,1.)
            reg=a['register']+(b['register']-a['register'])*alpha
        else:reg=a['register']
        h[l:r]=x[:,0]*reg/238.
    k=h>60.
    if not k.any():return u.control.f0_hz.copy()
    return np.interp(np.arange(len(k)),np.flatnonzero(k),h[k])

# Shared frequency axis, one point at H1 and fixed physical frequencies
# from F1 upwards. The source and target are BOTH normalized by the actual
# pitch in the frame, before retuning, and never by a predicted future tone.
grid=600.*np.expm1(np.linspace(0,np.log(21.),128))
def coords(f,mean,ref,stretch,bend=.9,low=.0):
    # Frequency where the canonical grid samples this recording.
    pillar=max(ref*2.72,810.)
    x=np.array([.0,ref,pillar,3500.,6700.,10000.,12000.])
    y=np.array([.0,mean,pillar*stretch,3500.*stretch,6700.*(.51+.49*stretch),10000.*(.79+.21*stretch),12000.])
    base=np.interp(grid,x,y)
    carrier=np.clip(bend*(f-mean),-.48*mean,mean*.72)
    factor=np.clip(np.minimum(grid/ref,(pillar-grid)/(pillar-ref)),0.,1.)
    where=base+carrier[:,None]*factor[None,:]
    return where
def normalize(env,f,mean,ref,stretch,bend):
    z=sample(env,coords(f,mean,ref,stretch,bend))
    return shape(z)
def inverse(z,f,ref,bend):
    pillar=max(ref*2.72,810.)
    peak=ref+np.clip(bend*(f-ref),-.48*ref,ref*.72)
    v=peak[:,None]
    freq=np.where(FREQ[None,:]<=v,FREQ[None,:]*ref/v,
                 np.where(FREQ[None,:]>=pillar,FREQ[None,:],ref+(FREQ[None,:]-v)*(pillar-ref)/(pillar-v)))
    j=np.log1p(freq/600.)/np.log(21.)*127.
    k=np.minimum(j.astype(int),126)
    i=np.arange(len(f))[:,None]
    return z[i,k]+(z[i,k+1]-z[i,k])*(j-k)
def voiced(x):
    ids=(x[:,0]>60.)&(x[:,1]>np.percentile(x[:,1],95)-24.)
    f=x[ids,0];e=mel_dct_to_log_env(x[ids,8:])
    return f,e,ids
def linear(x,y,ridge=.05):
    t=_covariance_map(x,y,ridge)
    return t,x.mean(0),y.mean(0)
def transfer(x,knots,values):
    # Piecewise linear monotone maps have identity slope outside the
    # calibrated range so very quiet or unseen segments do not collapse.
    out=np.empty_like(x)
    for i in range(x.shape[1]):
        out[:,i]=np.interp(x[:,i],knots[:,i],values[:,i]-knots[:,i])
    return out
def haar(n):
    H=np.zeros((n,n))
    H[0,:]=1./np.sqrt(n)
    i=1
    while i<n:
        m=n//i
        for k in range(i):
            H[i+k,k*m:k*m+m//2]=1./np.sqrt(m)
            H[i+k,k*m+m//2:(k+1)*m]=-1./np.sqrt(m)
        i*=2
    return H.T
def rotations(y,count,seed=3262):
    dim=y.shape[1]
    rng=np.random.default_rng(seed)
    cov,ome=np.linalg.eigh(np.cov(y.T))
    H=haar(dim)
    for step in range(count):
        if step==0:yield np.eye(dim)
        elif step==1:yield dct(np.eye(dim),axis=1,norm="ortho",type=2)
        elif step==2:yield H
        elif step==3:yield ome
        elif step%4==0:yield np.roll(np.eye(dim),int(step*.25),axis=0)
        elif step%4==1:yield np.roll(H,int(step*.5),axis=0)
        elif step%4==2:
            n=16
            r=np.eye(dim)
            for i in range(0,dim,n):
                r[i:i+n,i:i+n]=np.linalg.qr(rng.standard_normal((n,n)))[0]
            yield np.roll(r,int(rng.integers(n)),axis=0)
        else:yield np.linalg.qr(rng.standard_normal((dim,dim)))[0]
class Sliced:
    def __init__(self,x,y,count=17,ridge=.082):
        self.x0=x.mean(0);self.y0=y.mean(0)
        self.map=self.mapping=_covariance_map(x,y,ridge).astype(float)
        self.series=[]
        current=self.base(x)
        knots=np.interp(np.linspace(0.,1.,85),[0.,.08,.5,.92,1.],[.003,.04,.5,.96,.997])
        for i,W in enumerate(rotations(y,count)):
            x1=current@W;t=y@W
            source=np.quantile(x1,knots,axis=0)
            wanted=np.quantile(t,knots,axis=0)
            # Soften the smallest modes whose scale is set by microphone noise.
            strength=.74 if i<4 else .36 if i<count-3 else .27
            limit=np.maximum(.045,t.std(0)*.68)
            values=source+strength*(wanted-source).clip(-limit,limit)
            self.series.append((W,source,values))
            current=shape(current+transfer(x1,source,values)@W.T)
    def base(self,x):
        return (x-self.x0)@self.map+self.y0
    def apply(self,x):
        z=self.base(x)
        for W,S,V in self.series:
            z=shape(z+transfer(z@W,S,V)@W.T)
        return z

@dataclass(frozen=True)
class Tone:
    sliced:float=1.
    low:float=.86
    body:float=1.
    high:float=.87
    detail:float=.81
    mask:float=.0
    width:float=.0
    air:float=.38
    grit:float=.0
    cadence:float=.0
    uv:float=.0
    edge:float=.0
    retain:float=.0
    gain:float=.0

class Color:
    def __init__(self,x,y,bend=.91,ratio=None,count=17):
        fx,X,i=voiced(x);fy,Y,j=voiced(y)
        self.s=s=np.median(fx);self.hz=t=np.median(fy)
        self.r=r=1./np.clip((t/s)**.255,.785,1.25) if ratio is None else ratio
        self.bend=bend
        x0=normalize(X,fx,s,t,r,bend)
        y0=normalize(Y,fy,t,t,1.,bend)
        self.train=x0;self.ref=y0
        self.q=Sliced(x0,y0,count)
        self.apx=x[i,2:8];self.apy=y[j,2:8]
        self.k=self.apy.mean(0)-self.apx.mean(0)
    def prepare(self,src,out,hz):
        ids=np.flatnonzero(src.voiced&out.voiced)
        x=src.log_env[ids]
        new=out.f0_hz[ids]
        norm=normalize(x,hz[ids],self.s,self.hz,self.r,self.bend)
        a=self.q.base(norm)
        b=self.q.apply(norm)
        ref=out.log_env[ids]
        est=inverse(a,new,self.hz,self.bend)
        fresh=inverse(b,new,self.hz,self.bend)
        return ids,fresh,est,norm
    def paint(self,src,out,hz,c,packed=None):
        u=out.copy()
        ids,fresh,est,norm=packed if packed is not None else self.prepare(src,out,hz)
        fade=np.interp(FREQ,[0.,180.,430.,980.,1950.,2500.,3400.,5200.,12000.],
             [c.low,c.low,c.body,c.body,c.body,.5*(c.body+c.high),c.high,c.high,c.high])
        ref=level(out.log_env[ids])
        target=level(est+c.sliced*(fresh-est))
        z=target-ref
        if c.width:
            z+=c.width*(target-gf(target,4.3,axis=1))
        broad=gf(z,4.3,axis=1)
        delta=broad*fade+(z-broad)*c.detail
        if c.mask:
            gap=gf(np.clip((rms_db(src.log_env[ids])+42.)/15.,0.,1.),1.05)
            delta*=1.-c.mask*(1.-gap[:,None])
        if c.grit:
            delta+=c.grit*(target-gf(target,1.,axis=0))
        if c.retain:
            fixed=inverse(norm+self.q.y0-self.q.x0,out.f0_hz[ids],self.hz,self.bend)
            delta+=c.retain*(level(fixed)-target)*np.interp(FREQ,[0,220,510,2000,3200,12000],[0.,.4,1.,1.,.1,.0])
        env=level(ref+delta)
        db=rms_db(out.log_env[ids])
        db+=c.gain*np.clip(rms_db(src.log_env[ids])-db,-4.,4.)
        u.log_env[ids]=env+DB*db[:,None]
        ap=(src.bap[ids]+self.k).clip(.003,.93)
        u.bap[ids]=np.clip(u.bap[ids]+c.air*(ap-u.bap[ids]),.004,1.)
        if c.uv:
            j=~src.voiced
            env=level(src.log_env[j])
            goal=level(u.log_env[j])*(1.-c.uv)+env*c.uv
            u.log_env[j]=level(goal)+DB*rms_db(u.log_env[j])[:,None]
        return u
def opts():
    return dict(sync=Tone(),line=Tone(sliced=.0),mild=Tone(low=.77,body=.68,high=.10,detail=.22,grit=.16,retain=.37,uv=.18),
        free=Tone(sliced=1.26,body=.86,low=1.,high=.15,detail=.83,grit=.31,width=.48,air=.91,gain=.66))
def synth(sp,ids=None):
    if ids is None:ids=[4,7,0,26,8,10,13,29]
    p=Planner.load();e,cl=bind(p,sp);m=cl.speaker
    r=Color(part(p.voice),e.frames)
    print('register',sp,r.s,r.hz,r.r,flush=True)
    for i in ids:
        u,out,hz=units(p,cl,testset()[i])
        cache=r.prepare(u.control,out,hz)
        for k,c in opts().items():
            b=r.paint(u.control,out,hz,c,cache)
            relieve(b,u,p.arcs)
            emit(f'{sp}_{k}_{i}',b,m,i)
        print(sp,i,flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(synth,['welt','ssb0005','ssb0073','sparkle']))
