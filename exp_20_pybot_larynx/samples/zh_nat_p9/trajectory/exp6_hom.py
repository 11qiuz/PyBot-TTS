"""Build a pitch-normalized, target acoustic atlas from non-target TRAIN.
Independent recording streams never share filter context. No phase or audio.
"""
from exp6_spect import *
from tools.naturalness.zh_p9_trajectory_index import pack,FRAME,_edge
from tools.naturalness.zh_p9_trajectory_bank import log_env_to_mel_dct
from tools.naturalness.zh_p9_trajectory_match import _covariance_map
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from types import SimpleNamespace
import hashlib
import os

BANKS=OUT/'atlas'
STANDARD=Mod(ridge=.080,phase=.55,amount=.95,cap=2.3,adapt=.93,uv=.70,ratio=.22,detail=.84,bite=.18,ap=1.,gain=.24)
def filter_frames(Z,v,kernel,n,sections):
    indep=np.zeros_like(Z)
    mask=np.flatnonzero(v)
    cuts=np.searchsorted(mask,sections)
    h=n//4
    xlines=[];ylines=[];indexes=[];locations=[]
    pos=0
    # Group clips for linear algebra, with separate mirror extensions.
    for start,end,i,j in zip(sections[:-1],sections[1:],cuts[:-1],cuts[1:]):
        if i==j:continue
        y=regular(Z[i:j],v[start:end])
        pad=np.pad(y,((n,n),(0,0)),mode='reflect')
        xlines.append(pad)
        indexes.append(pos+np.arange(0,len(pad)-n+1,h))
        locations.append((pos+n)+mask[i:j]-start)
        pos+=len(pad)
    if not xlines:return indep
    x=np.vstack(xlines).astype('f',copy=False)
    win=np.hanning(n+2)[1:-1].astype('f')**.5
    idx=np.concatenate(indexes)[:,None]+np.arange(n)
    X=np.fft.rfft(x[idx]*win[None,:,None],axis=1).transpose(1,0,2).copy()
    out=X@kernel.astype('F')
    y=np.fft.irfft(out.transpose(1,0,2),n=n,axis=1)
    W=np.zeros(len(x),dtype='f')
    total=np.zeros_like(x)
    for k in range(n):
        total[idx[:,k]]+=y[:,k,:]*win[k]
        W[idx[:,k]]+=win[k]**2
    keep=np.concatenate(locations)
    return total[keep]/W[keep,None]

class Breath:
    def __init__(self,X,Y,ratio):
        a=analyze(X);b=analyze(Y)
        cut=np.array([0.,1800.,6000.,8500.,12000.])
        self.axis=np.interp(FREQ,cut,cut*np.array([1.,1.+(ratio-1)*.68,1.+(ratio-1)*.45,1.+(ratio-1)*.24,1.]))
        def pick(c):
            level=rms_db(c.log_env)
            return c.log_env[(~c.voiced) & (level>np.percentile(level,90)-29.)]
        A=shape(interp(interp(pick(a),FREQ,self.axis),FREQ,BAND))
        B=shape(interp(pick(b),FREQ,BAND))
        self.mu=A.mean(0)
        self.goal=B.mean(0)
        self.g=_covariance_map(A,B,.38)
    def __call__(self,y):
        w=interp(y,FREQ,self.axis)
        A=shape(interp(w,FREQ,BAND))
        B=self.goal+(A-self.mu)@self.g
        correction=np.clip(B-A,-1.48,1.58)*.72
        return w+interp(correction,BAND,FREQ)
class Atlas:
    def __init__(self,source,e,c=STANDARD):
        self.c=c
        self.src=source
        self.m=Color(source,e.frames,c)
        self.n=Breath(source,e.frames,self.m.ratio)
        db=source[:,1]
        self.level=np.percentile(db[source[:,0]>60.],77)
        self.offset=-20.0-self.level
    def stream(self,signal,breaks):
        m=self.m;c=self.c
        src=analyze(signal)
        db=signal[:,1].astype(float)
        v=src.voiced
        env=src.log_env[v]
        hz=src.f0_hz[v]
        feat=m.params(hz,db[v],src.bap[v],env,True)
        z=feat-m.mu
        y=filter_frames(z,v,m.kernel,c.size,breaks)
        goal=m.dst+(1.-c.amount)*z+c.amount*y
        # Store on the canonical grid. Infer H1 after text prosody is known.
        target=interp(goal[:,:96],BAND,FREQ).astype(float)
        if c.detail:
            grid=axis(FREQ,m.s,m.t,m.ratio,hz,c.adapt)
            orig=sample_freq(env,grid*(1024./24000))
            target+=c.detail*shape(orig-interp(feat[:,:96],BAND,FREQ))
        target+=c.bite*(target-gf(target,4.,axis=1))
        final=src.log_env.copy()
        final[v]=target
        unvoiced=(~v)&(db>self.level-36)
        a=src.log_env[unvoiced]
        final[unvoiced]=(1.-c.uv)*a+c.uv*self.n(a)
        ap=src.bap.copy()
        ap[v]=np.clip(goal[:,-6:]/4.,.004,.72)
        db+=self.offset
        db[v]+=c.gain*np.clip((goal[:,96]-feat[:,96]-m.gain)/.16,-5.,5.)
        final+=DB*(db-rms_db(final))[:,None]
        enc=log_env_to_mel_dct(final,n_dim=64)
        return pack(np.column_stack([signal[:,0],db,ap,enc]))
def job(pair):
    sp,k,label=pair
    start=time.perf_counter()
    v=Voice(ROOT/'male')
    e=Enrollment.read(next(PROFILES.glob(sp+'*.npz')))
    c=Atlas(fragments(v,k,n=53),e)
    t=v.tokens
    mask=np.flatnonzero(t['uid']//10000==k)
    lo,hi=int(t['start'][mask[0]]),int(t['end'][mask[-1]])
    cuts=t['start'][mask][np.r_[True,np.diff(t['uid'][mask])!=0]]
    # Known TRAIN utterances, disjoint speaker and text keys.
    path=BANKS/f'{sp}_{label}_{k}.npy'
    if path.exists():return
    work=path.with_suffix('.work.npy')
    data=np.lib.format.open_memmap(work,mode='w+',dtype=FRAME,shape=(hi-lo,))
    for j in range(0,len(cuts),20):
        seg=np.r_[cuts[j:j+20],cuts[j+20] if j+20<len(cuts) else hi]
        a,b=seg[0],seg[-1]
        x=unpack(v.frames[a:b]).astype(float)
        z=c.stream(x,seg-a)
        data[a-lo:b-lo]=z
    data.flush()
    del data
    work.replace(path)
    print('atlas',sp,k,hi-lo,c.offset,round(time.perf_counter()-start,2),flush=True)
def source_ids(b):
    return np.unique(b.tokens['uid']//10000)
def build_atlas(speakers=SPEAKERS[:2],label='native',workers=4):
    BANKS.mkdir(exist_ok=True)
    v=Voice(ROOT/'male')
    jobs=[(sp,k,label) for sp in speakers for k in source_ids(v)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(job,jobs))
def atlas(sp,label='native'):
    v=Voice(ROOT/'male')
    fr=v.frames.copy()
    t=v.tokens
    for k in source_ids(v):
        path=BANKS/f'{sp}_{label}_{k}.npy'
        x=np.load(path,mmap_mode='r',allow_pickle=False)
        mask=np.flatnonzero(t['uid']//10000==k)
        lo,hi=int(t['start'][mask[0]]),int(t['end'][mask[-1]])
        fr[lo:hi]=x
    v.frames=fr
    t['db']=[np.percentile(fr['level'][a:b].astype(float),75) for a,b in zip(t['start'],t['end'])]
    t['gain']=np.clip(t['db']+21.5,-9.,7.)
    data=unpack(fr)
    t['left']=_edge(data,t['start'])
    t['right']=_edge(data,t['end'])
    return v
if __name__=='__main__':
    build_atlas(sys.argv[1:] or ['welt','ssb0073'])
