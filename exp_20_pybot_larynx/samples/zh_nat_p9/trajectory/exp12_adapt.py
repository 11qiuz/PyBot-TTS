from exp12 import *
from exp10 import _write_pcm24
from exp12_wave import periodic,waveform
def smooth_env(out,hz,strength=1.,body=.0,leveling=.5,harmonic=.0):
    c=out.copy()
    v=out.voiced
    f=out.f0_hz
    n=len(f)
    ids=np.flatnonzero(v)
    if not len(ids):return c
    fp=f[ids].clip(60.,490.)
    a=96./fp
    b=96./hz[ids].clip(60.,490.)
    sigma=strength*np.sqrt(np.maximum(.05**2,a*a-b*b))
    # Don't mix timbre across a closure or a whispered interval.
    samp=np.arange(-6,7)
    t=(ids[:,None]+samp[None,:]).clip(0,n-1)
    gv=np.cumsum(~v)
    ker=np.exp(-.5*(samp[None,:]/sigma[:,None])**2)*(gv[t]==gv[ids,None])*v[t]
    ker/=ker.sum(axis=1,keepdims=True)
    que=rms_db(out.log_env)
    spectrum=shape(out.log_env)
    env=np.einsum("it,itk->ik",ker,spectrum[t])
    amt=np.interp(FREQ,[0,300,700,1300,2700,4100,8500,12000],[1.,1.,.94,.78,.47,.35,.18,.16])
    if harmonic:
        # Match H1 in adjacent frames for the low source movement.
        z=np.zeros_like(env)
        for j in range(t.shape[1]):
            fr=f[t[:,j]].clip(60.,490.)
            delta=(fr-fp).clip(-.25*fp,.25*fp)
            dist=np.minimum(FREQ[None,:]/fp[:,None],(660.-FREQ)/(660.-fp[:,None])).clip(0.,1.)
            z+=ker[:,j,None]*sample(spectrum[t[:,j]],FREQ+dist*delta[:,None])
        env=env+harmonic*(z-env)
    x=spectrum[ids]+amt*(env-spectrum[ids])
    if body:
        g=gf(x,3.5,axis=1)
        x+=body*(x-g)*np.interp(FREQ,[0.,300.,1800.,3800.,12000.],[.13,.39,1.,1.,.25])
    q=que[ids]+leveling*((ker*que[t]).sum(1)-que[ids])
    c.log_env[ids]=level(x)+DB*q[:,None]
    return c
def choices12(u,out,hz,plain,done,p,r):
    m=out
    x=u.control
    cc=r.paint(x,out,hz,Tone(low=1.,body=1.,high=1.,detail=1.,air=.0))
    relieve(cc,u,p.arcs)
    yield 'p9',done
    yield 'pure',cc
    yield 'slow',smooth_env(cc,hz,1.18,0.,.90,1.)
    yield 'wide',smooth_env(cc,hz,2.58,.26,1.,1.)
    yield 'oldslow',smooth_env(done,hz,1.53,.0,.9,.5)
    # Reduce overdependence of register on the source voice.
    mask=np.interp(FREQ,[.0,320.,750.,2100.,3000.,6700.,12000.],[.83,.91,.85,.70,.41,.20,.16])
    mix=done.copy()
    mix.log_env[:]=level(level(cc.log_env)*mask+level(done.log_env)*(1.-mask))+DB*rms_db(done.log_env)[:,None]
    b=smooth_env(mix,hz,1.33,.0,.88,1.)
    yield 'flex',b

def test12(sp):
    p=Planner.load()
    e,cl=bind(p,sp)
    m=cl.speaker
    r=Color(part(p.voice),e.frames)
    D=defaultdict(lambda:defaultdict(list))
    y=defaultdict(list)
    for i in [4,7,26,0]:
        u,out,hz=units(p,cl,testset()[i])
        plain=None
        done=relieve(out.copy(),u,p.arcs)
        for label,c in choices12(u,out,hz,plain,done,p,r):
            a=waveform(c,m,i)
            y[label].append(np.r_[a/np.std(a),np.zeros(1200)])
            _write_pcm24(ROOT12/(f'{sp}_{label}_{i}.wav'),a)
            stats(c,D[label])
        print(sp,i,flush=True)
    (ROOT12/('contrast_'+sp+'.json')).write_text(json.dumps({key:description(L) for key,L in D.items()},indent=1),'utf8')
    (ROOT12/('test_'+sp+'.json')).write_text(json.dumps({key:periodic(np.concatenate(L)) for key,L in y.items()},default=float,indent=1),'utf8')
if __name__=='__main__':
    from exp10 import _write_pcm24
    with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(test12,('welt','ssb0073','ssb0005','sparkle')))
