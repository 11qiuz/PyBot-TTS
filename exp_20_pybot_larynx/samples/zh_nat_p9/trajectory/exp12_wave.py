from exp12 import *
from exp4_audio import measure as features,wave
from tools.naturalness.zh_p9_phase2c_eval import _references,_speakers
from scipy.signal import butter,sosfiltfilt
from exp_20_pybot_larynx import SR

def waveform(c,m,i):
    return synthesize_larynx_v2(c,seed=STUDIO_SEED+i,coherent_phasor=m.phasor,coh_mix=.73,uv_level_boost_db=.35)
# Compare physically voiced periodicity at peak and across harmonics.
def periodic(y):
    y=y/(np.sqrt(np.mean(y*y))+1.e-12)
    n=1152
    frames=lambda y:np.lib.stride_tricks.sliding_window_view(y,n)[::120]
    x=frames(y)
    db=10*np.log10(1.e-10+np.mean(x*x,axis=1))
    active=db>np.percentile(db,90)-13.
    low=frames(sosfiltfilt(butter(4,[65,1400],btype='bandpass',fs=SR,output='sos'),y))
    def corr(x):
        lag=np.arange(0,420)
        part=np.column_stack([np.zeros(len(x)),np.cumsum(x*x,axis=1)])
        z=irfft(abs(rfft(x,n=2048,axis=1))**2,n=2048,axis=1)[:,:420]
        return z/np.sqrt((part[:,n-lag])*(part[:,n:n+1]-part[:,lag])+1.e-15)
    c=corr(low)
    peak=(c>np.roll(c,1,1))&(c>=np.roll(c,-1,1))
    peak[:,:49]=False;peak[:,-1]=False
    best=(c*peak).max(1)
    ok=active & (best>.59)
    first=(peak&(c>(.915*best[:,None]))).argmax(1).clip(48,417)
    idx=np.arange(len(c))
    a,b,d=c[idx,first-1],c[idx,first],c[idx,first+1]
    fine=first+.5*(a-d)/(a+d-2.*b+1e-10)
    fine=fine.clip(48.,414.)
    note=12*np.log2(SR/fine)
    z=note-np.median(note[ok])
    k=np.flatnonzero(ok)
    all7=minimum_filter1d(ok,7)
    all7[:4]=False;all7[-4:]=False
    w=note[all7]
    r=np.flatnonzero(all7)
    if len(r)<2:return None
    def deviation(x):return np.median(abs(x[r]+x[r]-x[r+1]-x[r-1]))
    def typical(x):return np.median(abs(x[r+3]-x[r-3]))
    base=dict(prob=ok.mean()/active.mean(),hz=np.median(SR/fine[k]),f0motion=typical(note),f0curv=deviation(note),
              rmschange=typical(db),rmssharp=deviation(db),f0span=np.diff(np.percentile(w,[10,90]))[0],
              clean=np.median(b[k]),quiet=np.percentile(b[k],15),loud=np.percentile(b[k],85))
    for i,(lo,hi) in enumerate(((70,400),(400,1400),(1400,2700),(2700,4800),(4800,7500))):
        band=frames(sosfiltfilt(butter(4,[lo,hi],btype='bandpass',fs=SR,output='sos'),y))
        v=(np.mean(band**2,1)+1.e-10)
        bp=10*np.log10(v)-db
        h=corr(band)
        w=h[k[:,None],first[k,None]+np.arange(-1,2)]
        sig=w.max(1).clip(.0,.999)
        base['b%d_freq'%i]=np.median(bp[k])
        base['b%d_corr'%i]=np.median(sig)
        base['b%d_drop'%i]=np.percentile(sig,15)
        base['b%d_sharp'%i]=deviation(bp)
        base['b%d_motion'%i]=typical(bp)
        env=frames(band[0]) if False else None
    return base
def stats_wave(sp):
    v=Voice();e=Enrollment.read(next(PROFILES.glob(sp+'*.npz')))
    real0=[wave(x) for x in _references(_speakers('dev')[sp])]
    virt=[waveform(decode(x),e,i) for i,x in enumerate(take_profile(e))]
    def pool(folder,label):
        return [wave(folder/f'{sp}_{label}_{i}.wav') for i in [4,7,0,26]]
    data=dict(human=real0,c0=virt,p9=pool(ROOT/'explore10','full'),plain=pool(ROOT11,'plain'),sync=pool(ROOT11,'sync'),stay=pool(ROOT11,'stay'))
    values={}
    for name,ys in data.items():
        y=np.concatenate([np.r_[a/np.std(a),np.zeros(1200)] for a in ys])
        values[name]=periodic(y)
    if sp=='welt':
        print(list(values),flush=True)
        for k in values['human']:print(k,*[round(float(d[k]),3) for d in values.values()])
    (ROOT12/('wave_'+sp+'.json')).write_text(json.dumps(values,default=float,indent=2),'utf8')
if __name__=='__main__':
    for sp in ('welt','ssb0073','ssb0005','sparkle'):
        stats_wave(sp)
