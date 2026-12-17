"""Band-conditional spectral texture in target and converted controls."""
from exp11_pure import *
from exp10 import _write_pcm24
from exp10_tract import level,sample
from exp10_self import take_profile
from tools.naturalness.zh_p9_trajectory_match import _indices
from scipy.fft import rfft, irfft
from scipy.signal import resample_poly
from scipy.ndimage import uniform_filter1d as uniform
import soundfile as sf
ROOT12=ROOT/'explore12'
ROOT12.mkdir(exist_ok=True)
def save12(name,c,m,i=0):
    y=synthesize_larynx_v2(c,seed=STUDIO_SEED+i,coherent_phasor=m.phasor,coh_mix=.73,uv_level_boost_db=.35)
    _write_pcm24(ROOT12/(name+'.wav'),y)
def lines():
    return [4,7,26,13,0,8,10,29]
def stats(x,D):
    f=x.f0_hz
    db=rms_db(x.log_env)
    v=x.voiced&(db>np.percentile(db,92)-14.)
    time=np.arange(len(v))
    active=minimum_filter1d(v,7)
    ix=np.flatnonzero(active)
    ix=ix[(ix>=5)&(ix<len(v)-5)]
    if len(ix)<3:return
    def get(key,y):D[key].extend(y.tolist())
    X=level(x.log_env)/DB
    get("pitch",f[ix])
    st=np.log2(np.maximum(f,50.))*12.
    for lag in (1,3):
        get('f_diff'+str(lag),abs(st[ix+lag]-st[ix-lag]))
        get('f_curve'+str(lag),abs(st[ix+lag]+st[ix-lag]-2*st[ix]))
        get("intensity"+str(lag),abs(db[ix+lag]-db[ix-lag]))
    bands=[(.0,400.),(400.,1600.),(1600.,3400.),(3400.,6500.),(6500.,9700.)]
    harmonics=f[:,None]*np.arange(1,84)[None,:]
    Y=sample(X,harmonics)
    get('H1',Y[ix,0]);get('H12',Y[ix,0]-Y[ix,1])
    get('H13',Y[ix,0]-Y[ix,2]);get('H14',Y[ix,0]-Y[ix,3])
    get('H24',Y[ix,1]-Y[ix,3])
    get('f_motion',np.max(abs(np.diff(Y[ix,:4],axis=1)),axis=1))
    for j,(a,b) in enumerate(bands):
        tag=lambda s:'b'+str(j)+'_'+s
        d=(FREQ>=a)&(FREQ<b)
        table=X[:,d]
        V=table[ix]
        power=np.exp(2*DB*V)
        get(tag("level"),10*np.log10(np.mean(power,1)))
        get(tag("crest"),V.max(1)-V.mean(1))
        get(tag("bap"),x.bap[ix,j])
        for blur in [1.6,4.5]:
            y=V-gf(V,blur,axis=1)
            get(tag('detail'+str(blur)),np.sqrt(np.mean(y*y,1)))
        for lag in (1,3):
            delta=table[ix+lag]-table[ix-lag]
            jump=table[ix+lag]+table[ix-lag]-2*V
            get(tag('motion'+str(lag)),np.sqrt(np.mean(delta**2,1)))
            get(tag('accel'+str(lag)),np.sqrt(np.mean(jump**2,1)))
        # Compare neighboring harmonics and time variation along the pitch.
        valid=(harmonics>=max(a,55.))&(harmonics<b)
        values=Y[ix]
        same=valid[ix,:-1]&valid[ix,1:]
        get(tag('peaks'),abs(np.diff(values,axis=1))[same])
        time_delta=Y[ix-1]+Y[ix+1]-2*Y[ix]
        get(tag('harmonic'),abs(time_delta)[valid[ix]])
def description(D):
    return {key:[round(float(np.mean(a)),4),round(float(np.std(a)),4)] for key,a in D.items() if a}
def show(pack):
    d=list(pack.values())
    print(list(pack))
    for k in d[0]:
        if k.endswith(('motion1','accel3','detail1.6')):continue
        print(k,' '.join('%.2f'%z[k][0] for z in d if k in z))
def results(D,sp,label):
    q={k:description(z) for k,z in D.items()}
    if sp=='welt':show(q)
    (ROOT12/(label+'_'+sp+'.json')).write_text(json.dumps(q,indent=1),'utf8')
def sample_inputs(p,e,cl,ids):
    r=Color(part(p.voice),e.frames)
    m=cl.speaker
    for i in ids:
        u,out,hz=units(p,cl,testset()[i])
        done=relieve(out.copy(),u,p.arcs)
        plain=pure(u,hz,out,m,r,choices()['plain'])
        yield i,u,out,hz,done,plain
def main(sp):
    p=Planner.load();e,cl=bind(p,sp)
    D=defaultdict(lambda:defaultdict(list))
    stats(decode(e.frames),D['reference'])
    for i,u,out,hz,gen,f in sample_inputs(p,e,cl,lines()):
        for tag,x in [('p9',gen),('plain',f),('source',u.control)]:stats(x,D[tag])
    results(D,sp,'signal')
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(main,['welt','ssb0073','ssb0005','sparkle']))
