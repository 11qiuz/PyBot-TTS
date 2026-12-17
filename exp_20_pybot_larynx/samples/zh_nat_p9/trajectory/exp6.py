from exp5_route import *
from tools.naturalness.zh_p9_trajectory_voice import _masks,_accent
from tools.naturalness.zh_p9_trajectory_eval import _write_pcm24
from tools.naturalness.zh_p9_trajectory_match import _indices
from scipy.ndimage import minimum_filter1d,maximum_filter1d
from exp4_native import raw
from exp4_custom import CustomVoiced,CustomUV
from collections import Counter
import copy

OUT=ROOT/'explore6'
OUT.mkdir(exist_ok=True)
SPEAKERS=['welt','ssb0073','ssb0005','sparkle']
def render(name,c,model,seed=2026):
    y=synthesize_larynx_v2(c,seed=seed,coherent_phasor=model.phasor,coh_mix=.73,uv_level_boost_db=.35)
    save6(name,y)
def save6(name,y):
    _write_pcm24(OUT/(name+'.wav'),y)
def draw(b,k,count):
    a=np.flatnonzero(b.tokens['uid']//10000==k)
    return unpack(b.frames[np.linspace(b.tokens[a[0]]['start'],b.tokens[a[-1]]['end']-1,count).astype(int)])
def sample(b,k):
    return draw(b,k,26500)
def single(b,k,e,mdl):
    m=copy.copy(mdl)
    m.voice=b
    m.voiced=CustomVoiced(draw(b,k,19000),e.frames)
    m.unvoiced=CustomUV(draw(b,k,24000),e.frames)
    return m
def controls_a(v,b,e,sp,m):
    yield 'profile',decode(e.frames)
    X=source(50)
    data=[source(i) for i in (50,22,0,1,40,15,7,46,54,55)]
    def cat(C):
        ctrl=C[0].copy()
        for k,z in vars(ctrl).items():
            if isinstance(z,np.ndarray):setattr(ctrl,k,np.concatenate([getattr(c,k) for c in C]))
        return ctrl
    yield 'natural',cat([x.control for x in data])
    converted=[m.convert(x) for x in data]
    yield 'map',cat(converted)
    scaled=[]
    for x,y in zip(data,converted):
        c=x.control.copy()
        c.voiced=y.voiced.copy()
        c.f0_hz=y.f0_hz.copy()
        z=c.log_env[c.voiced]
        w=interp(z,FREQ,m.voiced.axis)
        c.log_env[c.voiced]=w+DB*(rms_db(z)-rms_db(w))[:,None]
        scaled.append(c)
    yield 'warp',cat(scaled)
    _,base=voice(v,sp)
    talks=[base.convert(controls(v,t,base.settings,cadence=base.cadence)) for t in CONVERSATION[:10]]
    yield 'old',cat(talks)
    if sp in ('welt','ssb0073'):
        male=[raw(b,i) for i in np.arange(10)*36]
        k=b.tokens[0]['uid']//10000
        n=single(b,k,e,m)
        yield 'male',cat([u.control for u,hz in male])
        mapped=[]
        for i,(u,hz) in enumerate(male):
            c=u.control.copy()
            c.f0_hz*=238./hz
            h=n.convert(replace(u,control=c))
            if i<4: render(sp+'_direct_'+str(i),h,m)
            mapped.append(h)
        yield 'male_map',cat(mapped)
def sample_freq(X,k):
    i=np.minimum(k.astype(int),X.shape[1]-2)
    j=np.arange(len(X))[:,None]
    d=k-i
    return X[j,i]+d*(X[j,i+1]-X[j,i])
def harmonics(X,hz,n=13):
    return sample_freq(X,(np.arange(1,n+1)[None,:]*hz[:,None]/(24000./1024)).clip(0.,511.99))
def calc(c):
    v=c.voiced
    f=c.f0_hz
    db=rms_db(c.log_env)
    peak=np.percentile(db[v],90)
    good=v&(db>peak-16.)
    ok=minimum_filter1d(good.astype(int),5)>0
    env=shape(c.log_env)/DB
    low=interp(env,FREQ,np.linspace(120.,1700.,80))
    high=interp(env,FREQ,np.linspace(1800.,3800.,80))
    ph=harmonics(env,f,10)
    base=ph[:,:3]
    r=12*np.log2(f[ok]/np.median(f[ok]))
    def detail(x,axis=1):return x-gf(x,3.,axis=axis)
    def d(x,step=1):
        k=minimum_filter1d(good.astype(int),step+1)>0
        ix=np.flatnonzero(k)[:-step]
        return np.sqrt((x[ix+step//2]-x[ix-(step-step//2)])**2).mean()
    pr=ph[ok]
    diff=pr[:,:-1]-pr[:,1:]
    dd=pr[:,0]-pr[:,1]
    strength=np.sort(low[ok],1)
    q=high[ok]
    return dict(hz=np.median(f[ok]),spread=r.std(),H1=pr[:,0].mean(),H2=pr[:,1].mean(),H3=pr[:,2].mean(),balance=dd.mean(),
      width=dd.std(),leap=np.mean(abs(diff)),vowel=np.mean(np.ptp(low[ok],1)),
      low=np.mean(np.abs(detail(low[ok]))),high=np.mean(abs(detail(q))),
      dh1=d(ph[:,0]),dh=d(ph,1),dl=d(low),df=d(high),df4=d(high,4),df8=d(high,8),
      energy=d(db),energy8=d(db,8),air1=c.bap[ok,0].mean()*100.,air2=c.bap[ok,1].mean()*100.,
      reg=np.mean(np.max(pr,1)-pr[:,0]))
def stats(L):
    print(' '.join(f'{k:>8}' for k in [' ',*L.keys()]))
    for key in next(iter(L.values())):
        print(f'{key:>8}',' '.join(f'{q[key]:8.2f}' for q in L.values()),flush=True)
if __name__=='__main__':
    v=Voice();b=Voice(ROOT/'male')
    D={}
    for sp in SPEAKERS:
        e,m=voice(v,sp)
        adjust(m)
        D[sp]={a:calc(c) for a,c in controls_a(v,b,e,sp,m)}
        print(sp);stats(D[sp])
    (OUT/'stats.json').write_text(json.dumps(D,indent=2,default=float),'utf8')
