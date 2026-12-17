"""Clone's experimental additive larynx. Inputs are acoustic parameters.

Electronic train of detuned oscillators with interpolation of phase delay at
moving harmonic centers, plus an independent turbulent component. No sample
or residual from any external voice enters the renderer.
"""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import gaussian_filter1d as smooth
from scipy.fft import rfft,irfft
from scipy.signal import lfilter
from exp_20_pybot_larynx.larynx.synth import BAND_CENTERS_6, _smooth_bap_batch
SR=24000
HOP=120
B=1024
FREQ=np.linspace(0.,12000.,513)
TAU=np.pi*2.
DB=np.log(10.)/20.

@dataclass(frozen=True)
class Sound:
    mix:float=.73
    phase:float=.95
    depth:float=.25
    noise:float=1.0
    airy:float=1.0
    disperse:float=1.
    jitter:float=.9
    shimmer:float=1.
    glide:float=.8
    power:float=.85
    gate:float=1.
    offset:float=0.
    static:float=0.
    source:float=.0
    seed:int=2026

def project(curve,k):
    i=k.astype(int).clip(0,curve.shape[1]-2)
    frac=np.clip(k-i,.0,1.)
    rows=np.arange(len(k))[:,None]
    return curve[rows,i]*(1.-frac)+curve[rows,i+1]*frac

def minphase(x):
    h=irfft(x,n=B,axis=1)
    h[:,1:B//2]*=2.
    h[:,B//2+1:]=.0
    return rfft(h,n=B,axis=1).imag

def random_walk(rng,size,r):
    y=rng.standard_normal(size)
    y[0]/=np.sqrt(1.-r*r)
    return lfilter([np.sqrt(1.-r*r)],[1.,-r],y,axis=0)

def synthesis_env(ctrl):
    env=ctrl.log_env.copy()
    tilt=ctrl.glottal_tilt_db_per_oct
    hi=np.clip((12000.-FREQ)/4000.,0.,1.)
    if tilt is not None:
        env+=ctrl.voiced[:,None]*tilt[:,None]*np.log2(np.clip(FREQ,120.,11500.)/1000)*DB*hi
    env[~ctrl.voiced]+=.35*DB
    return env

def air_profile(ctrl,env,c):
    ap=_smooth_bap_batch(ctrl.bap,FREQ,BAND_CENTERS_6)
    ap*=np.interp(FREQ,[0.,700.,1400.,2500.,5000.,10000.],[c.airy,c.airy,c.noise,c.noise,c.noise,c.noise])
    ap[~ctrl.voiced]=1.
    ap*=np.minimum(1.,FREQ/70.)**2
    ap*=np.minimum(1.,FREQ[None,:]/np.maximum(40.,.83*ctrl.f0_hz[:,None]))**3
    return np.minimum(1.,np.maximum(.0,ap))

def noise_band(envelope,rng,n,coh):
    T=len(envelope)
    half=HOP*2
    window=np.hanning(half*2+2)[1:-1]
    time=np.arange(-half,half)
    pos=HOP*np.arange(T)[:,None]+half+time
    # Mix two stochastic fields. One is continuous across windows, the
    # other is uncorrelated from frame to frame.
    white=rng.standard_normal((T,B))
    base=rng.standard_normal(n+B)
    w=base[HOP*np.arange(T)[:,None]+np.arange(B)]
    white=np.sqrt(max(0.,1.-coh))*white+np.sqrt(max(0.,coh))*w
    band=irfft(rfft(white,axis=1)*envelope,n=B,axis=1)
    a=band[:,B//2-half:B//2+half]
    output=np.zeros(n+half*2)
    norm=np.zeros_like(output)
    norm2=np.zeros_like(output)
    for j in range(4):
        r=slice(j*HOP,(j+1)*HOP)
        sl=slice(j*HOP,(T+j)*HOP)
        output[sl]+=(a[:,r]*window[r]).ravel()
        norm[sl]+=np.tile(window[r],T)
        norm2[sl]+=np.tile(window[r]**2,T)
    gain=np.sqrt((1.-coh)*norm2+coh*norm**2)
    return (output/np.maximum(gain,1.e-6))[half:n+half]

def interpolate(frames,samples):
    return np.interp(samples,np.arange(len(frames)),frames)

def osc(ctrl,env,ap,rng,c,prior=None):
    v=ctrl.voiced
    n=len(v)*HOP
    pos=np.arange(n)/HOP
    if not np.any(v):
        return np.zeros(n),np.zeros(n),np.zeros(n)
    ix=np.flatnonzero(v)
    f=np.interp(np.arange(len(v)),ix,ctrl.f0_hz[ix]).clip(59.,475.)
    # Conservative anti-aliasing plus continuous interpolation of frequency.
    jitter=ctrl.jitter_frac if ctrl.jitter_frac is not None else .006
    shimmer=ctrl.shimmer_frac if ctrl.shimmer_frac is not None else .019
    time_j=random_walk(rng,len(v),.42)*jitter*c.jitter
    time_s=random_walk(rng,len(v),.72)*shimmer*c.shimmer
    freq=interpolate(f*(1.+time_j),pos)
    theta=TAU/SR*(np.cumsum(freq)-.5*freq)+rng.uniform(-np.pi,np.pi)
    pitch=f[ix]
    k=np.arange(1,int(11800./np.min(pitch))+2)
    hz=pitch[:,None]*k
    grid=hz*(B/SR)
    phase=project(minphase(env[ix]),grid)
    amp=np.exp(project(env[ix],grid))
    noise=project(ap[ix],grid)
    amp*=np.sqrt(np.maximum(.0,1.-noise**2))*np.clip((11550.-hz)/1150.,0.,1.)
    # A glottal pulse has an average spectral density, yet a voiced vowel
    # samples that spectrum only at a small number of harmonics.
    amp*=2.*np.sqrt(pitch[:,None]/SR)
    desired=np.mean(np.exp(2*env[ix])*(1.-ap[ix]**2),axis=1)
    measured=.5*np.sum(amp**2,axis=1)
    correction=np.sqrt(desired/np.maximum(measured,1.e-12)).clip(.45,2.)
    amp*=(correction**c.power*(1.+time_s[ix]))[:,None]
    idx=np.arange(len(v))
    where=np.searchsorted(ix,idx)
    a=ix[np.maximum(where-1,0)]
    b=ix[np.minimum(where,len(ix)-1)]
    get=np.where(idx-a<b-idx,where-1,where).clip(0,len(ix)-1)
    # The analytic phase of the minimum-phase filter is already unwrapped.
    M=phase[get]
    M=c.phase*(M+c.glide*.56*(smooth(M,1.05,axis=0)-M))
    if prior is not None:
        lookup=(prior if prior.ndim==1 else prior[0])
        prior_pos=np.minimum(k-1,len(lookup)-1)
        M+=c.mix*lookup[prior_pos]
    # Fixed phase curvature is expressed in partial number. A weak term
    # in absolute frequency spreads the upper harmonics in time.
    M+=-c.disperse*(np.maximum(0.,(hz[get]-450.)/3700.)**1.56)*3.6
    M+=c.offset*np.arctan(2.*k)
    if c.depth or c.source:
        F=hz[get]
        nd=noise[get]
        diff=random_walk(rng,M.shape,.69)
        long=random_walk(rng,M.shape,.91)
        amp_phase=(.06+.32*nd+.88*np.clip((F-1050.)/4500.,0.,1.))*c.depth
        M+=amp_phase*diff
        M+=c.source*long*np.minimum(.8,F/2100.)
    A=amp[get]
    # Monotone amplitude interpolation and sample-clock phase integration.
    gate=np.interp(pos,np.arange(len(v)),v.astype(float))
    gate=.5-.5*np.cos(np.pi*gate)
    if c.gate!=1.:
        gate=np.clip(gate,0.,1.)**c.gate
    result=np.zeros(n)
    for a in range(0,n,HOP*22):
        b=min(n,a+HOP*22)
        if np.max(gate[a:b])<1.e-5:continue
        base=np.arange(a,b)//HOP
        t=(np.arange(a,b)%HOP/HOP)[:,None]
        right=np.minimum(base+1,len(v)-1)
        hi=int(min(len(k),np.ceil(11600./np.minimum(f[base],f[right]).min())))
        delta=M[right,:hi]-M[base,:hi]
        phase=theta[a:b,None]*k[:hi]+M[base,:hi]+t*delta
        level=(1.-t)*A[base,:hi]+t*A[right,:hi]
        result[a:b]=np.sum(np.cos(phase)*level,axis=1)
    return result*gate,theta,gate

def additive(ctrl,c=Sound(),prior=None,parts=False):
    if ctrl.sr!=SR or ctrl.n_fft!=B or ctrl.hop!=HOP:raise ValueError('Expected a 24 kHz / 5 ms control stream')
    rng=np.random.default_rng(c.seed)
    n=len(ctrl.voiced)*HOP
    env=synthesis_env(ctrl)
    ap=air_profile(ctrl,env,c)
    osc_y,angle,gate=osc(ctrl,env,ap,rng,c,prior)
    a=noise_band(np.exp(env)*ap,rng,n,coh=c.static)
    m=.42*gate
    uv=a*(1.-m*np.cos(angle))/np.sqrt(1.+.5*m*m)
    if parts:return osc_y,uv
    return (osc_y+uv)[:ctrl.n_samples]
