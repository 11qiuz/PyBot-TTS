"""Classical multivariate filter for nonparallel speaker adaptation.

Align the frequency axes around H1 and the general vocal tract, then solve
the covariance transfer separately for each temporal modulation frequency.
This pilot never needs a transcript of the enrollment.
"""
from exp6 import *
from tools.naturalness.zh_p9_trajectory import _silence
from tools.naturalness.zh_p9_trajectory_cadence import phonation,close_voicing
from scipy.ndimage import uniform_filter1d
from numpy.lib.stride_tricks import sliding_window_view
from scipy.linalg import eigh

def fragments(v,k=None,n=100):
    ix=np.flatnonzero(v.tokens['initial']&((v.tokens['uid']//10000==k) if k else True))
    ids=ix[np.linspace(0,len(ix)-1,min(len(ix),n)).astype(int)]
    take=[]
    for i in ids:
        t=v.tokens
        j=np.searchsorted(t['start'],t['start'][i]+550)
        j=min(len(t)-1,j)
        while t['uid'][j]!=t['uid'][i]:j-=1
        a,b=t['start'][i],t['end'][j]
        take.append(unpack(v.frames[a:b]).astype(float))
        take.append(_silence(5))
    return np.vstack(take)
def warpgrid(freq,base,hz,factor,ratio):
    # Canonical low band follows the register up to H1, upper bands
    # track the physical vocal tract. Both maps have positive slope.
    hi=np.maximum(920.,base*2.6)
    low=base
    z=base+(np.clip(hz,low*.56,low*1.65)-base)*factor
    right=freq[None,:]
    normal=np.interp(freq,[0,low,hi,3600.,6300.,10000.,12000.],[0,low,hi*ratio,3600.*ratio,6300.*(.36+.64*ratio),10000.*(.8+.2*ratio),12000.])
    return normal+np.maximum(0.,np.minimum(right/low,(hi-right)/(hi-low)))*(z-base)[:,None]

def scale_y(freq,ref,low,hifactor):
    hz=ref
    hi=max(920.,low*2.6)
    return np.interp(freq,[0,low,hi,3600.,6300.,10000.,12000.],
                            [0,hz,hi*hifactor,3600.*hifactor,6300.*(.36+.64*hifactor),10000.*(.8+.2*hifactor),12000.])
def axis(freq,med,ref,ratio,hz,adapt,inv=False):
    # frequency locations of canonical reference grid (target median)
    hi=max(940.,ref*2.7)
    pt=med+(np.clip(hz,med*.5,med*1.65)-med)*adapt
    yl=hi*ratio
    pt=pt.clip(42.,yl-80)
    if inv:
        a=freq[None,:]
        z=np.where(a<pt[:,None],a*(ref/pt[:,None]),ref+(hi-ref)*(a-pt[:,None])/(yl-pt[:,None]))
        piece=np.interp(freq,[yl,3600*ratio,6300*(.45+.55*ratio),10000*(.83+.17*ratio),12000],[hi,3600.,6300.,10000.,12000.])
        return np.where(a>=yl,piece,z)
    base=np.interp(freq,[0,ref,hi,3600.,6300.,10000.,12000.],
                        [0,med,yl,3600.*ratio,6300.*(.45+.55*ratio),10000.*(.83+.17*ratio),12000.])
    return base+np.maximum(.0,np.minimum(freq/ref,(hi-freq)/(hi-ref)))*(pt-med)[:,None]

def spectral(X,w):
    xx=np.linalg.eigh(X)
    lam,vec=xx
    return (vec*np.maximum(lam,1e-8)**w)@vec.T.conj()
def spd(A,B,ridge):
    eye=np.eye(A.shape[0])
    A=A+eye*ridge
    B=B+eye*ridge
    ah=spectral(A,.5)
    ai=spectral(A,-.5)
    return ai@spectral(ah@B@ah,.5)@ai

@dataclass(frozen=True)
class Mod:
    adapt:float=.90
    ratio:float=.22
    size:int=40
    ridge:float=.11
    smooth:float=1.
    phase:float=.35
    amount:float=.95
    cap:float=2.
    anatomy:float=.0
    uv:float=.7
    bite:float=.0
    gain:float=.45
    ap:float=.6
    spread:float=1.
    air:float=0.
    detail:float=.50
    body:float=1.
    ref0:float=0.
    protect:float=.0
    avg:float=.0
    style:float=.0

def analyze(frames):
    return decode(frames.astype(float))
def pitch(c):
    f=c.f0_hz
    db=rms_db(c.log_env)
    return np.median(f[c.voiced & (db>np.percentile(db,96)-23.)])

def regular(z,mask):
    at=np.arange(len(mask))
    I=np.flatnonzero(mask)
    if len(I)<2:return np.repeat(z[:1],len(mask),axis=0)
    k=np.searchsorted(I,at).clip(1,len(I)-1)
    l=I[k-1];r=I[k]
    a=((at-l)/(r-l)).clip(0.,1.)
    return z[k-1]+(z[k]-z[k-1])*a[:,None]
def timeline(F,v,n):
    # k×n×d, adjacent windows overlap. Center weighting suppresses
    # inserted values where no well-voiced evidence is available.
    y=regular(F,v)
    idx=np.arange(0,len(v)-n+1,n//6)[:,None]+np.arange(n)
    strength=v[idx].astype(float)
    use=np.mean(strength,1)>.61
    if np.count_nonzero(use)<14:use=np.mean(strength,1)>.23
    w=np.hanning(n)**.5
    z=y[idx[use]]*w[None,:,None]
    Z=np.fft.rfft(z,axis=1,norm='ortho').transpose(1,0,2).copy()
    return (Z.transpose(0,2,1).conj()@Z)/max(1,len(z))
def conv(z,v,kernel,n):
    t=regular(z,v)
    h=n//4
    pad=np.pad(t,((n,n),(0,0)),mode='reflect')
    out=np.zeros_like(pad)
    w=np.hanning(n+2)[1:-1]**.5
    index=np.arange(0,len(pad)-n+1,h)[:,None]+np.arange(n)
    weight=np.zeros(len(pad))
    mat=np.fft.rfft(pad[index]*w[None,:,None],axis=1)
    result=np.einsum('ifd,fde->ife',mat,kernel,optimize=True)
    ret=np.fft.irfft(result,n=n,axis=1)
    np.add.at(out,index,ret*w[None,:,None])
    np.add.at(weight,index,w[None,:]**2)
    return (out[n:-n]/weight[n:-n,None])[v]

class Color:
    def __init__(self,source_data,target_data,c=Mod()):
        x,y=analyze(source_data),analyze(target_data)
        self.s=pitch(x);self.t=pitch(y);self.c=c
        self.ratio=float(np.clip((self.s/self.t)**c.ratio,.83,1.24))
        X,vx=self.parameters(x,True)
        Y,vy=self.parameters(y,False)
        self.mu=X.mean(0)
        self.dst=Y.mean(0)
        self.offset=Y.mean(0)-self.mu
        x=X-self.mu;y=Y-self.dst
        D=X.shape[1]
        self.eye=np.eye(D)
        old=np.cov(X.T)
        new=np.cov(Y.T)
        self.global_map=spd(old,new,c.ridge)
        self.sx=old
        self.sy=new
        self.ap_diff=self.offset[-6:]/4.
        self.gain=self.offset[-8]
        if c.size:
            XX=timeline(x,vx,c.size);YY=timeline(y,vy,c.size)
            self.sxx=XX;self.syy=YY
            self.update(c)

    def update(self,c):
        self.c=c
        A,B=self.sxx,self.syy
        def smooth(d):
            if c.smooth:
                d=gf(d,c.smooth,axis=0)
            return d.real+1j*c.phase*d.imag
        A=smooth(A)
        B=smooth(B)
        seq=[]
        for aa,bb in zip(A,B):
            mag=np.sqrt(np.trace(aa).real*np.trace(bb).real)/len(aa)
            M=spd(aa,bb,c.ridge*(mag+.03))
            val,vec=np.linalg.eigh(M)
            seq.append((vec*val.clip(1./c.cap,c.cap))@vec.T.conj())
        self.kernel=np.array(seq)
    def params(self,hz,db,ap,x,src):
        med=self.s if src else self.t
        ratio=self.ratio if src else 1.
        grid=axis(BAND,med,self.t,ratio,hz,self.c.adapt)
        z=sample_freq(x,grid*(1024./24000))
        # Normalize shape only. Add pitch and effort to condition the filter.
        f=shape(z)
        p=4.5*np.log2(hz/med)
        d=db*.16
        return np.column_stack((f,d,p,4.*ap))
    def parameters(self,c,src):
        db=rms_db(c.log_env)
        v=c.voiced&(db>np.percentile(db,95)-23.)
        hz=c.f0_hz[v]
        return self.params(hz,db[v],c.bap[v],c.log_env[v],src),v
    def apply(self,u,base,old,normalized=True,config=None):
        c=config or self.c
        out=base.copy()
        src=u.control
        v=src.voiced & out.voiced
        f0=out.f0_hz
        db=rms_db(src.log_env)
        hz=src.f0_hz[v]*(self.s/238. if normalized else 1.)
        env=src.log_env[v]
        xs=self.params(hz,db[v],src.bap[v],env,True)
        z=xs-self.mu
        if c.size:
            stat=conv(z,v,self.kernel,c.size)
            if c.avg:
                stat=stat+(z@self.global_map-stat)*c.avg
        else:stat=z@self.global_map
        goal=self.dst+z+c.amount*(stat-z)
        # inverse transform with H1 anchored to the requested register
        G=axis(FREQ,self.t,self.t,1.,f0[v],c.adapt,inv=True)
        grid=(np.log1p(G/600.)/np.log(21.)*95.).clip(0,95)
        target=sample_freq(goal[:,:96],grid)
        if c.detail:
            # preserve fine source variation beyond the analysis grid
            original=axis(FREQ,self.s,self.t,self.ratio,hz,c.adapt)
            hi=sample_freq(env,original*(1024./24000))
            lp=interp(xs[:,:96],BAND,FREQ)
            delta=shape(hi-lp)
            target+=c.detail*sample_freq(delta,G*(1024./24000))
        if c.bite:target+=c.bite*(target-gf(target,4.,axis=1))
        if c.ref0:
            sharp=shape(out.log_env[v])-shape(target)
            target+=c.ref0*sharp
        if c.protect:
            sm=np.interp(FREQ,[0,200,480,1600,2300,4000,7000],[1.,1.,.2,.0,.2,1.,1.])
            target+=c.protect*sm*(shape(out.log_env[v])-shape(target))
        level=db[v]+c.gain*np.clip((goal[:,96]-xs[:,96]-self.gain)/.16,-5.,5.)
        out.log_env[v]=target+DB*(level-rms_db(target))[:,None]
        out.bap[v]=np.clip((1.-c.ap)*out.bap[v]+c.ap*(goal[:,-6:]/4.)+c.air,.005,.93)
        uv=~src.voiced
        if c.uv<1.:
            a=src.log_env[uv]
            b=base.log_env[uv]
            mixed=a+(b-a)*c.uv
            want=rms_db(a)*(1.-c.uv)+rms_db(b)*c.uv
            out.log_env[uv]=mixed+DB*(want-rms_db(mixed))[:,None]
        return out
def cases():
    return dict(mod=Mod(),zero=Mod(size=0,amount=.80),blend=Mod(protect=.65,bite=.37,detail=.82,ap=.72),vibrant=Mod(ridge=.045,phase=1.,bite=.45,uv=.86,amount=1.10,cap=3.))
def run(speakers,ids,recipes=cases):
    v=Voice(); b=Voice(ROOT/'male')
    S=fragments(v)
    data=fragments(b,1863,40)
    h=Phrase(v);g=Graph(v);m=Motion(v,h)
    for sp in speakers:
        e,model=voice(v,sp)
        adjust(model)
        ulist=[]
        for i in ids:
            if i<0:u=source(-i);nm='cv'+str(-i)
            else:
                u=clone(m,model,g,textset()[i],suite()['long'])
                nm=str(i)
            old=model.convert(u)
            ulist.append((nm,u,old))
        for tag,c in recipes().items():
            new=Color(S,e.frames,c)
            print(tag,sp,'Hz',new.s,new.t,'scale',new.ratio,flush=True)
            for nm,u,old in ulist:
                out=new.apply(u,old,model)
                render(sp+'_'+tag+'_'+nm,clip(out,u),model)
            if sp in ('welt','ssb0073'):
                new=Color(data,e.frames,c)
                z=single(b,1863,e,model)
                for i in (0,1,3):
                    u,med=raw(b,i*36)
                    ctrl=u.control.copy()
                    ctrl.f0_hz*=238./med
                    u=replace(u,control=ctrl)
                    old=z.convert(u)
                    out=new.apply(u,old,z)
                    render(sp+'_'+tag+'_male'+str(i),out,z)
        print('ok',sp,flush=True)
if __name__=='__main__':run(SPEAKERS,[-50,-22,-46,0,4,7,26])
