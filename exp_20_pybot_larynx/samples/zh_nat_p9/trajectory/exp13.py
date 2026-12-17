from exp12 import *
from exp4_native import raw
from exp10 import _write_pcm24
from exp12_wave import waveform
from exp6 import draw
from exp10_self import translate
from exp12_adapt import smooth_env
ROOT13=ROOT/'explore13'
ROOT13.mkdir(exist_ok=True)
def emit13(name,c,m,i=0):
    y=waveform(c,m,i)
    _write_pcm24(ROOT13/(name+'.wav'),y)
def srct(v,k,index):
    if k=='bz':return raw(v,index)[0].control,part(v)
    j=np.flatnonzero(v.tokens['uid']//10000==k)[0]
    return raw(v,j+index)[0].control,draw(v,k,12200)
def morph13(x,src,e,r,phasor):
    t=translate(src,x,e.frames)
    # Keep measured pitch curve, voicing, AP, level and spectral shape.
    down=x.copy()
    v=x.voiced
    down.f0_hz[v]=(x.f0_hz[v]*(r.hz/r.s)).clip(57.,440.)
    print(np.round([r.hz,r.s,np.median(down.f0_hz[v])],1),flush=True)
    mask=np.flatnonzero(v)
    lev=rms_db(x.log_env)
    yield 'native',x,phasor
    yield 'phase',x,e
    yield 'f0',down,e
    # match only the first harmonic; leave F1..F3 in absolute frequency
    for scale,lab in [(1.,'pillar'),(r.r,'warp')]:
        phi=normalize(x.log_env[v],x.f0_hz[v],r.s,r.hz,scale,r.bend)
        b=inverse(phi,down.f0_hz[v],r.hz,r.bend)
        q=down.copy()
        q.log_env[v]=level(b)+DB*lev[v,None]
        yield lab,q,e
        if lab=='warp':
            z=inverse(phi+r.q.y0-r.q.x0,down.f0_hz[v],r.hz,r.bend)
            b=q.copy();b.log_env[v]=level(z)+DB*lev[v,None]
            yield 'mean',b,e
    col=r.paint(x,down,x.f0_hz,Tone(low=1.,body=1.,high=1.,detail=1.,air=0.))
    yield 'map',col,e
    yield 'slow',smooth_env(col,x.f0_hz,1.,.0,.91,.85),e
    yield 'base',t,e
def flow13(sp):
    e=Enrollment.read(next(PROFILES.glob(sp+'*.npz')))
    v=Voice()
    b=Voice(ROOT/'male')
    for k in (1863,'bz',394,273):
        bank=v if k=='bz' else b
        x,src=srct(bank,k,0)
        r=Color(src,e.frames)
        for i in (0,120):
            if i:x,_=srct(bank,k,i)
            for label,c,m in morph13(x,src,e,r,bank):
                emit13(f'{sp}_{k}_{label}_{i}',c,m,i)
        print(sp,k,flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(flow13,('welt','ssb0073')))
