"""Development controls only. No waveform reuse in synthesis."""
from exp5_clone import *
from tools.naturalness.zh_p9_phase2c_eval import _references,_speakers
from tools.naturalness.zh_p9_trajectory import _silence
from tools.naturalness.zh_p9_trajectory_voice import unpack
from exp_20_pybot_larynx.clone.audio_io import _read_wav_bytes_raw

def renderc(name,c,m,seed=2026):
    y=synthesize_larynx_v2(c,seed=seed,coherent_phasor=m.phasor,coh_mix=.73,uv_level_boost_db=.35)
    wav(name,y)
def clip(c,u):
    start=max(0,u.spans[0][0]-9);end=min(len(c.voiced),u.spans[-1][-1]+14)
    keep=slice(start,end)
    changed={k:v[keep].copy() for k,v in vars(c).items() if isinstance(v,np.ndarray)}
    return replace(c,n_samples=(end-start)*120,**changed)
def selfing(e,m,sp,idx=0):
    segments=[]
    for j,path in enumerate(_references(_speakers('dev')[sp])):
        x,sr,_=_read_wav_bytes_raw(path.read_bytes())
        if sr!=24000:x=resample_poly(x,24000,sr)
        n=len(analyze_true_harmonic_env(x)[1])
        a=sum(segments)+len(segments)
        segments.append(n)
        if j==idx:break
    ctrl=decode(e.frames[a:a+n])
    renderc(sp+'_self_'+str(idx),ctrl,m)
def source(i):
    uid,txt=names()[i]
    u=real(uid)
    for w in u.units:
        w['punct_after']=''
    return u
def compare(v,i,sp,m):
    u=source(i)
    c=u.control
    y=m.convert(u)
    renderc(sp+'_cv_'+str(i),clip(y,u),m)
    b=c.copy()
    b.f0_hz=y.f0_hz.copy()
    b.voiced=y.voiced.copy()
    renderc(sp+'_cp_'+str(i),clip(b,u),m)
    d=c.copy()
    d.f0_hz=b.f0_hz
    d.voiced=b.voiced
    vuv=d.voiced
    warp=interp(c.log_env[vuv],FREQ,m.voiced.axis)
    warp+=DB*(rms_db(c.log_env[vuv])-rms_db(warp))[:,None]
    d.log_env[vuv]=warp
    renderc(sp+'_cw_'+str(i),clip(d,u),m)
    e=y.copy()
    e.f0_hz=c.f0_hz.copy()
    e.voiced=c.voiced.copy()
    renderc(sp+'_ce_'+str(i),clip(e,u),m)
    f=y.copy()
    f.voiced=c.voiced.copy()
    f.f0_hz[:]=0.
    f.f0_hz[c.voiced]=np.clip(m.pitch_hz*(c.f0_hz[c.voiced]/np.median(c.f0_hz[c.voiced]))**(m.voiced.pitch_scale*m.excursion),65,478)
    f.jitter_frac[:]=.0055
    f.shimmer_frac[:]=.025
    f.bap[:]=c.bap
    renderc(sp+'_cn_'+str(i),clip(f,u),m)
if __name__=='__main__':
    v=Voice()
    for sp in ('welt','ssb0073','ssb0005','sparkle'):
        e,m=voice(v,sp)
        adjust(m)
        selfing(e,m,sp)
        selfing(e,m,sp,1)
        for i in [50,22,7,1,40,46]:compare(v,i,sp,m)
        print('ok',sp,flush=True)
