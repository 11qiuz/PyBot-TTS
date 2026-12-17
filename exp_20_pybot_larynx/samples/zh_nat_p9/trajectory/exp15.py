"""Analysis-only candidate pool. No target audio, heldout prompts or transcript."""
from exp14 import *
from exp10 import _write_pcm24
from tools.naturalness.zh_p9_trajectory_male import training
from exp_20_pybot_larynx.clone.profile import mel_dct_to_log_env
from tools.naturalness.zh_p9_trajectory_index import unpack
ROOT15=ROOT/'explore15'
ROOT15.mkdir(exist_ok=True)
DATA=ROOT15/'study'
DATA.mkdir(exist_ok=True)
SOURCES=(273,394,590,784)
# The baseline voice 1863 is left out, in addition to the 10 evaluated voices.
def save15(name,c,m,i=0):
    y=waveform(c,m,i)
    assert np.isfinite(y).all()
    _write_pcm24(ROOT15/(name+'.wav'),y)
def review():
    bank=Voice(ROOT/'male')
    for k in SOURCES:
        for t in (0,66,135,240):
            c,s=srct(bank,k,t)
            save15('r_%d_%d'%(k,t),c,bank,t)
    t=bank.tokens
    print('count',len(t),len(training()),bank.train_ids.shape,bank.train_ids[:3],flush=True)

# Store harmonics in normalized physical coordinates. H1 is time-varying.
band15=600.*np.expm1(np.linspace(0.,np.log(21.),144))
def observed(env,f,median,center=139.,scale=None):
    scale=np.clip((median/center)**.225,.82,1.25) if scale is None else scale
    x=np.array([0.,center,750.,3100.,5100.,8900.,12000.])
    u=np.array([0.,median,750.*scale,3100.*scale,5100.*(.43+.57*scale),8900.*(.8+.2*scale),12000.])
    pi=np.interp(band15,x,u)
    shift=(f-median).clip(-.51*median,median*.70)
    direct=np.minimum(band15/center,(750.-band15)/(750.-center)).clip(0.,1.)
    coords=pi+.94*shift[:,None]*direct[None,:]
    return shape(sample(env,coords))

def draw15(x,median):
    q=(x[:,0]>60)&(x[:,1]>np.percentile(x[:,1],90)-25.)
    return observed(mel_dct_to_log_env(x[q,8:]),x[q,0],median)
def fields15(centers,data,v):
    x=draw15(data,centers)
    mu=x.mean(0)
    return mu,np.cov(x.T),np.mean(data[data[:,0]>60,2:8],axis=0)
def train15(k):
    bank=Voice(ROOT/'male')
    t=bank.tokens
    ids=np.flatnonzero(t['uid']//10000==k)
    assert k in SOURCES and len(ids)
    low,high=int(t['start'][ids[0]]),int(t['end'][ids[-1]])
    out=DATA/(str(k)+'.npz')
    if out.exists():return
    W=unpack(bank.frames[low:high])
    v=(W[:,0]>60)&(W[:,1]>-46.)
    loc=np.flatnonzero(v)
    f=W[loc,0]
    med=np.median(f)
    Y=[]
    for batch in np.array_split(loc,max(1,len(loc)//1800)):
        e=mel_dct_to_log_env(W[batch,8:])
        Y.append(observed(e,W[batch,0],med).astype('f2'))
    y=np.concatenate(Y)
    cols=np.arange(len(W))+low
    valid=np.searchsorted(t['start'][ids],cols,side='right')-1
    word=ids[np.maximum(valid,0)]
    active=cols<t['end'][word]
    ok=active[loc]&np.isfinite(y).all(1)
    loc=loc[ok]
    y=y[ok]
    with out.open("xb") as file:
        np.savez(file,fr=(low+loc).astype('i'),audio=y,word=word[loc],median=med,hz=W[loc,0],db=W[loc,1],ap=W[loc,2:8])
    print('bank',k,len(y),y.shape,np.round(med,1),flush=True)
if __name__=='__main__':
    review()
    with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(train15,SOURCES))
