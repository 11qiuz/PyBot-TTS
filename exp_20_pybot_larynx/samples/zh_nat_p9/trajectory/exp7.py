from exp6 import *
from exp7_kernel import Sound,additive
from exp6_mixed import MixGraph,mixed,methods
from tools.naturalness.zh_p9_trajectory_eval import _write_pcm24
from tools.naturalness.zh_p9_phase2c_eval import _references,_speakers
from exp_20_pybot_larynx.clone.audio_io import _read_wav_bytes_raw
from scipy.signal import resample_poly
import copy

AREA7=ROOT/'explore7'
AREA7.mkdir(exist_ok=True)
def sample_save(n,y):
    _write_pcm24(AREA7/(n+'.wav'),y)
def retrieve(e,sp,idx):
    n=0
    for j,p in enumerate(_references(_speakers('dev')[sp])):
        x,sr,_=_read_wav_bytes_raw(p.read_bytes())
        if sr!=24000:x=resample_poly(x,24000,sr)
        start=n
        n+=len(analyze_true_harmonic_env(x)[1])
        if j==idx:return x,decode(e.frames[start:n])
        n+=1
    raise IndexError(idx)
def prepare7(v,sp,ids,style='base'):
    e,m=voice(v,sp)
    cases=[]
    for i in ids:
        if isinstance(i,str):
            y,c=retrieve(e,sp,int(i[1:]))
            cases.append((i,None,c))
        elif i<0:
            u=source(-i)
            n=copy.copy(m);adjust(n)
            c=clip(n.convert(u),u)
            cases.append(('cv'+str(-i),u,c))
        else:
            u=controls(v,textset()[i],m.settings,cadence=m.cadence)
            c=m.convert(u)
            cases.append((str(i),u,c))
    return e,m,cases
def test():
    return dict(sine=Sound(),body=Sound(phase=1.0,depth=.05,jitter=.36,shimmer=.6,glide=.0,power=.35,airy=.63,static=.5), 
         soft=Sound(phase=.63,jitter=1.1,disperse=1.45,depth=.92,noise=1.53,airy=.82,static=.62,source=.42),
         open=Sound(phase=.05,offset=1.86,depth=.71,noise=1.22,airy=.62,glide=.8))
def do(sp,ids,fn=test):
    v=Voice()
    e,m,cases=prepare7(v,sp,ids)
    for k,u,c in cases:
        a=int(k) if k.isdigit() else 0
        q=synthesize_larynx_v2(c,seed=STUDIO_SEED+a,coherent_phasor=m.phasor,coh_mix=.73,uv_level_boost_db=.35)
        sample_save(f'{sp}_v2_{k}',q)
        for name,opt in fn().items():
            y=additive(c,replace(opt,seed=STUDIO_SEED+a))
            sample_save(f'{sp}_{name}_{k}',y)
        print('done',sp,k,flush=True)
def row(sp):
    do(sp,[4,0,7,26,'r0',-50,-22])
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(row,SPEAKERS))
