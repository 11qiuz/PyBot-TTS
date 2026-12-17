from exp4 import *
from exp4 import _speakers
from scipy.signal import sosfiltfilt,butter,resample_poly
from scipy.fft import rfft,irfft
from scipy.ndimage import gaussian_filter1d as gf
from tools.naturalness.zh_p9_trajectory_eval import _independent,_references,_file
import soundfile as sf

BANDSET={'bass':(73,1450),'mid':(1500,3300),'high':(3400,6200),'air':(6400,8600)}
FIL={k:butter(4,w,btype='bandpass',fs=SR,output='sos') for k,w in BANDSET.items()}
def wave(p):
    x,s=sf.read(p)
    if x.ndim==2:x=x.mean(1)
    if s!=SR:x=resample_poly(x,SR,s)
    return x
def measure(x):
    n=1200
    frames=lambda y:np.lib.stride_tricks.sliding_window_view(y,n)[::240]
    samples={k:frames(sosfiltfilt(w,x)) for k,w in FIL.items()}
    power=np.mean(frames(x)**2,axis=1)
    sig=samples['bass']
    lag=np.arange(SR//482,SR//57+1)
    cps=np.column_stack([np.zeros(len(sig)),np.cumsum(sig*sig,axis=1)])
    corr=irfft(np.abs(rfft(sig,n=2048,axis=1))**2,n=2048,axis=1)[:,lag]
    corr/=np.sqrt(np.maximum(1e-20,cps[:,n-lag]*(cps[:,-1:]-cps[:,lag])))
    peak=np.zeros_like(corr,dtype=bool)
    peak[:,1:-1]=(corr[:,1:-1]>=corr[:,:-2])&(corr[:,1:-1]>corr[:,2:])
    peak&=corr>=np.maximum(.67,.92*corr.max(1,keepdims=True))
    active=power>power.max()*.015
    mask=active & peak.any(1)
    if mask.sum()<4:return {}
    loc=lag[peak[mask].argmax(1)]
    stats={'count':len(loc),'voice':mask.sum()/active.sum(),'median':np.median(SR/loc),'spread':np.std(12.*np.log2(loc/np.median(loc)))}
    low=np.maximum((samples['bass'][mask]**2).mean(1),1e-16)
    for k,data in samples.items():
        v=data[mask]
        z=irfft(np.abs(rfft(v,n=2048,axis=1))**2,n=2048,axis=1)
        m=loc[:,None]+np.array([-1,0,1])
        row=np.arange(len(v))[:,None]
        e=np.column_stack([np.zeros(len(v)),np.cumsum(v*v,axis=1)])
        sim=z[row,m]/np.sqrt(np.maximum(1.e-20,e[row,n-m]*(e[:,-1:]-e[row,m])))
        sim=sim.max(1)
        stats[k]=np.median(sim)
        stats[k+'_80']=np.quantile(sim,.8)
        if k!='bass':
            stats[k+'_db']=np.median(10.*np.log10(((v*v).mean(1)+1e-18)/low))
    # Dispersion of voiced log spectral envelopes. 25 ms Welch-style slices.
    sub=np.lib.stride_tricks.sliding_window_view(x,600)[::120]
    p=abs(rfft(sub*np.hanning(600),n=1024,axis=1))**2
    hz=np.arange(513)*SR/1024
    knots=625.*np.expm1(np.linspace(0.,np.log(1+8500/625),69))
    m=np.maximum(0.,np.minimum((hz[:,None]-knots[:-2])/(knots[1:-1]-knots[:-2]),(knots[2:]-hz[:,None])/(knots[2:]-knots[1:-1])))
    mel=10.*np.log10(p@m+np.max(p)*1.e-8)
    mel=shape(mel)
    ii=np.flatnonzero(mask)*2+2
    mod=gf(mel,.52,axis=0)-gf(mel,1.9,axis=0)
    stats['detail']=np.median(np.sqrt(np.mean((mel[ii]-gf(mel[ii],1.62,axis=1))**2,axis=1)))
    stats['vary']=np.median(np.sqrt(np.mean(mod[ii]**2,axis=1)))
    stats['speed']=np.median(np.sqrt(np.mean((mel[ii+2]-mel[ii-2])**2,axis=1)))
    main=mel[ii,14:45]
    stats['peak']=np.median(np.max(main,axis=1)-np.mean(main,axis=1))
    return {k:float(v) for k,v in stats.items()}

def collect(speaker):
    sp,td,names=speaker
    scores={}
    for name,paths in names.items():
        out=[o for p in paths if (o:=measure(wave(p)))]
        if not out:raise ValueError((sp,name))
        scores[name]={k:round(float(np.mean([r[k] for r in out])),4) for k in out[0]}
    return sp,scores
def inspect(arms,mode='dev',name='conversation',speakers=None):
    allsp=_speakers(mode)
    if speakers:allsp={k:allsp[k] for k in speakers}
    other=_independent(allsp)
    entries=[]
    for sp,td in allsp.items():
        paths={'original':_references(td)}
        if other[sp]:paths['independent']=other[sp]
        for arm in arms:
            z=[_file(name,sp,arm,uid) for uid,txt in corpus(name)]
            if all(p.exists() for p in z):paths[arm]=z
        entries.append((sp,td,paths))
    with ProcessPoolExecutor(max_workers=4) as pool:
        results=dict(pool.map(collect,entries))
    fields='voice median spread bass mid mid_db high high_db air air_db detail vary speed peak'.split()
    print('name  '+' '.join(fields))
    for sp,row in results.items():
        print(sp)
        for k,r in row.items():print(k,' '.join('%.2f'%r[q] for q in fields))
    return results
if __name__=='__main__':
    arms=sys.argv[1].split(',') if len(sys.argv)>1 else ['clean_traj','p8_s65_light','flow_a','tm_voice','gg_relaxed','ms_norm','mp_whole','du_mixed']
    out=inspect(arms)
    (ROOT/('audio_audit_'+arms[-1]+'.json')).write_text(json.dumps(out,indent=2),encoding='utf8')
