from exp13 import *
from exp10_self import restore
from exp_20_pybot_larynx.clone.profile import log_env_to_mel_dct
def self_inverse(x,l,r,fac=1.,bend=.91):
    # normalized frequency of a source harmonic on the target axis
    pivot=860.
    w=np.where(x<=l,x*r/l,np.where(x<pivot,r+(x-l)*(pivot-r)/(pivot-l),x))
    return w

def resample(y,s,t,k):
    loc=np.clip(s/t,0.,k-1.)
    i=loc.astype(int)
    j=np.arange(len(y))[:,None]
    return y[j,i]+(loc-i)*(y[j,np.minimum(i+1,k-1)]-y[j,i])
def measure_like(env,fold,pitch,align=True,tilt=.0):
    # Distance between the harmonics of an observer at another pitch.
    k=70
    w=np.arange(k)
    f=pitch[:,None]
    hf=f*w
    loc=self_inverse(hf,f,fold[:,None]) if align else hf
    amp=sample(env,loc)
    amp[:,0]=amp[:,1]+np.log(.15)
    obs=FREQ[None,:]*np.ones_like(f)
    if align:obs=self_inverse(obs,fold[:,None],f)
    return resample(amp,obs,f,k)
def controlled(sp):
    e=Enrollment.read(next(PROFILES.glob(sp+'*.npz')))
    S=take_profile(e)
    n=1
    while n<len(S)-1 and sum(map(len,S[:n]))<610:n+=1
    if n>=len(S):return
    x=decode(np.vstack(S[:n]))
    v=x.voiced
    db=rms_db(x.log_env)
    y=x.log_env[v]
    f=x.f0_hz[v]
    def write(x0,name):
        emit13(sp+'_probe_'+name,x0,e,0)
    def send(name,Y):
        w=x.copy();w.log_env[v]=level(Y)+DB*db[v,None]
        write(w,name)
        score=level(y)-level(Y)
        bins=[.0,400.,1400.,2300.,3600.,8000.]
        err=[np.sqrt(np.mean(score[(db[v]>np.percentile(db,92)-17.)][:,(FREQ>=l)&(FREQ<r)]**2))/DB for l,r in zip(bins,bins[1:])]
        print(sp,name,np.round(err,2),flush=True)
    write(x,'original')
    factor=201./np.median(f)
    h=np.maximum(f*factor,148.)
    for k,z in [('fold',f),('high',h),('fixed',np.full(len(f),221.))]:
        for a in (True,False):
            z1=measure_like(y,f,z,a)
            send(k+str(int(a)),z1)
            if k=='high':
                for tag,mask in [('low',(1./(1.+np.exp((FREQ-425.)/80.)))),('mid',(1./(1.+np.exp((FREQ-2100.)/190.))))]:
                    send(tag+str(int(a)),level(y)+mask*(level(z1)-level(y)))
    # Test loss of natural pitch-envelope coherence using the same measured voiced movement.
    ids=np.flatnonzero(v)
    z=12*np.log2(f)
    z0=gf(z,10.)
    for tag,b in [('calm',gf(z,2.9)),('fixedhz',np.full_like(z,np.median(z))),('jostle',2.*z0-z),('excite',1.44*z-.44*z0)]:
        w=x.copy();w.f0_hz[v]=np.exp2(b/12.)
        write(w,tag)
    if sp=='welt':
        p=Planner.load()
        E=np.vstack(S[n:])
        bz=part(p.voice)
        r=Color(E,bz)
        w=x.copy();w.f0_hz[v]=f*r.hz/r.s
        m=r.paint(x,w,x.f0_hz,Tone(low=1.,body=1.,high=1.,detail=1.,air=.0))
        write(m,'up')
        r=Color(bz,E)
        for lab,mis in [('dense',m),('sparse',m.copy())]:
            if lab=='sparse':
                yy=measure_like(m.log_env[v],w.f0_hz[v],w.f0_hz[v],False)
                mis.log_env[v]=level(yy)+DB*db[v,None]
            b=r.paint(mis,x,mis.f0_hz,Tone(low=1.,body=1.,high=1.,detail=1.,air=.0))
            send(lab,b.log_env[v])
if __name__=='__main__':
    for sp in ('welt','ssb0073'):controlled(sp)
