"""Experimental cycle-by-cycle source for PyBot-Expressive only.

The voice bank already contains a radiated spectrum. Apply a bounded *ratio*
to a reference pulse. Feeding another absolute glottal spectrum into it would
double the spectral tilt. A broad opening flow derivative and an asymmetric
closing pulse have equal integrals, hence zero net flow change per cycle.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.fft import irfft,rfft
from scipy.ndimage import gaussian_filter1d
from scipy.signal import lfilter

from exp_20_pybot_larynx import HOP, N_FFT, SR
from exp_20_pybot_larynx.larynx.synth import BAND_CENTERS_6, _smooth_bap_batch, analytic_lf_phasor

from .phonation import DB, HZ, _OCT


@dataclass
class Excitation:
    pressure: np.ndarray
    leak: np.ndarray
    constrict: np.ndarray
    irregular: np.ndarray
    excess: np.ndarray

    @classmethod
    def from_performance(cls,p):
        n = len(p.ctrl.voiced)
        result = cls(*(np.zeros(n) for _ in range(5)))
        if not p.options.source:
            return result
        for line in p.deliveries:
            m = line.motion
            sl = slice(line.offset,line.offset+len(m.active))
            result.pressure[sl] = m.press
            result.leak[sl] = m.leak
            result.constrict[sl] = m.catch
            result.irregular[sl] = m.rough
            if p.options.renderer=="flow" and line.base.bz_reference:
                result.excess[sl] = 1.
        for e in p.events:
            z = slice(e.start_fr,e.end_fr)
            v = p.ctrl.voiced[z]
            if e.kind in ("laugh","chuckle","sigh","sob","whimper","catch"):
                if p.options.renderer=="flow" and p.bz_reference:
                    result.excess[z] = 1.
                result.leak[z] = np.clip(p.ctrl.rd[z]-1.,0.,.85)
                if e.kind in ("laugh","chuckle"):
                    result.pressure[z] = np.clip((1.55-p.ctrl.rd[z])*.45,-.12,.30)*v
                if e.kind in ("sob","whimper","catch"):
                    result.constrict[z] = .16*v
                    result.irregular[z] = .35*v
        return result


def glottal_spectrum(h, opening, return_time, closing_time):
    """Analytic two-lobe flow derivative, evaluated at fractional harmonics.

    A unit-area triangular opening lobe precedes closure. The closing lobe is
    the convolution of a reversed and a causal exponential. Times are in cycles.
    """
    w = 2j*np.pi*h
    rise = np.exp(w*(.57*opening)) * np.sinc(h*(.43*opening))**2
    fall = 1./((1.-w*closing_time)*(1.+w*return_time))
    return fall - rise


def pulse_ratio(h,drive,leak,closure):
    oq = np.clip(.605+.204*leak-.146*drive+.05*closure,.40,.82)
    ret = np.clip(.024*np.exp(.98*leak-.82*drive+.46*closure),.009,.061)
    close = np.clip(.073-.047*drive+.066*leak,.026,.154)
    raw = glottal_spectrum(h,oq,ret,close)
    ref = glottal_spectrum(h,.605,.024,.073)
    ratio = (raw*np.conj(ref)+1.e-8)/(np.abs(ref)**2+1.e-8)
    # Do not brighten the ultrasonic end or double-boost harsh 2-5 kHz press on top of glottal tilt.
    gain = np.clip(np.log(np.maximum(1e-5,np.abs(ratio))),-5.6*DB,2.8*DB)
    # The common score has already adjusted the low harmonics and broad tilt.
    # The pulse adds the residual curvature and phase of a moving closure.
    return np.exp(.45*gain + .65j*np.angle(ratio))


def _noise_floor(c):
    ap = _smooth_bap_batch(c.bap,HZ,BAND_CENTERS_6)
    ap[~c.voiced] = 1.
    ap *= np.minimum(1.,(HZ/70.)**2)
    v = c.voiced
    ap[v] *= np.minimum(1.,(HZ/(.87*c.f0_hz[v,None]))**3)
    return np.clip(ap,0.,1.)


def _filter(c):
    env = c.log_env.copy()
    env[c.voiced] += c.glottal_tilt_db_per_oct[c.voiced,None]*DB*_OCT
    # Include the same 0.9 dB unvoiced calibration as Stage 7. Use an absolute
    # silence guard so adding a long pause cannot change a preceding consonant.
    env[~c.voiced & (env.max(axis=1)>-9.5)] += .9*DB
    cep = irfft(env,axis=1)
    cep[:,1:N_FFT//2] *= 2.
    cep[:,N_FFT//2+1:] = 0.
    return np.exp(rfft(cep,axis=1))


def _speaker_phase(phase):
    analytic = analytic_lf_phasor()
    if phase is not None:
        support = .55*np.clip((2250.-HZ)/1110.,0,1)
        analytic = analytic*(1.-support) + phase*support
        analytic /= np.maximum(1.e-7,abs(analytic))
    w = np.clip((4200.-HZ)/1400.,0.,1.)
    angle = np.angle(analytic)*w
    dispersion = -4.55*.45*np.pi*np.maximum((HZ-350.)/3650.,0.)**1.75
    return np.exp(1j*(angle+dispersion*np.clip((HZ-1000.)/1200.,0.,1.)))


def _pulse_train(c,x,rng):
    # Continuous closure times. The residual error at a period is not rounded
    # to samples. Correlated cycle perturbations reset at a voicing boundary.
    edges = np.flatnonzero(np.diff(np.r_[False,c.voiced,False])).reshape(-1,2)
    times,amps,periods,starts = [],[],[],[]
    for a,b in edges:
        t = a*HOP + .10*SR/c.f0_hz[a]
        j = sh = 0.
        sign = 1.
        first = True
        while t<b*HOP:
            i = int(t//HOP)
            k = min(b-1,i+1)
            f = t/HOP-i
            f0 = c.f0_hz[i]*(1-f)+c.f0_hz[k]*f
            j = .56*j + .828*rng.normal()*c.jitter_frac[i]
            sh = .89*sh + .456*rng.normal()*c.shimmer_frac[i]
            instability = min(1.,x.irregular[i])
            # Local alternating pressure. It is strong only at a catch or creak.
            # A high Rd can simply indicate air leakage. It is not evidence of
            # period doubling. Reserve sustained alternation for an actual arrest.
            pinch = np.clip((x.constrict[i]-.18)/.58,0.,1.)
            creak = instability*(.042+.96*pinch*pinch)
            spacing = 1.+np.clip(j+.105*sign*creak,-.16,.16)
            period = np.clip(SR/f0*spacing, SR/475.,SR/57.)
            scale = np.clip(1.+sh-.37*sign*creak,.46,1.42)
            times.append(t)
            periods.append(period)
            amps.append(scale*np.sqrt(SR/f0))
            starts.append(first)
            first = False
            sign = -sign
            t += period
    return tuple(np.asarray(z) for z in (times,periods,amps,starts))


def _voiced(c,x,h,ap,phase,rng):
    size = HOP*len(c.voiced)
    signal = np.zeros(size+N_FFT)
    mod = np.ones(size)
    times,periods,amps,starts = _pulse_train(c,x,rng)
    if not len(times):
        return signal[:size],mod
    phasor = _speaker_phase(phase)
    vf = times/HOP
    left = vf.astype(int)
    right = np.minimum(left+1,len(c.voiced)-1)
    right[~c.voiced[right]] = left[~c.voiced[right]]
    frac = (vf-left)[:,None]
    index = np.floor(times).astype(int)
    impulse_win = np.ones(N_FFT)
    impulse_win[:110] = impulse_win[-110:][::-1] = np.sin(np.linspace(0.,np.pi/2,110))**2
    # A low-dimensional evolving phase field avoids independent per-bin clicks.
    rnd = rng.normal(size=(len(times),18))
    for a,b in zip(np.flatnonzero(starts),np.r_[np.flatnonzero(starts)[1:],len(times)]):
        rnd[a:b] = lfilter([.694],[1.,-.72],rnd[a:b],axis=0)
    p = np.linspace(0.,16.999,len(HZ))
    ip = p.astype(int)
    # Physical closure-time micro-jitter de-coheres presence harmonics (1.85-5 kHz)
    # even during modal phonation, reducing metallic presence-band buzz without
    # disturbing H1-H6 phase (<1.85 kHz) or over-softening upper air (>5.5 kHz).
    blur = np.clip((HZ-1850.)/2300.,0.,1.)*np.interp(HZ,[0.,4600.,7000.,12000.],[1.,1.,.42,.35])
    for start in range(0,len(times),192):
        sl = slice(start,start+192)
        a,b,u = left[sl],right[sl],frac[sl]
        def sample(arr):
            return (1.-u)*arr[a,None]+u*arr[b,None]
        response = (1.-u)*h[a]+u*h[b]
        noise = (1.-u)*ap[a]+u*ap[b]
        response *= np.sqrt(np.maximum(0.,1.-noise**2))
        f0 = sample(c.f0_hz)
        harmonic = HZ / f0
        drive = sample(x.pressure)
        leak = sample(x.leak)
        catch = sample(x.constrict)
        response *= pulse_ratio(harmonic,drive,leak,catch)
        if x.excess.any():
            from .flow import excess
            # Recover the broad mid/high spectral balance separately so energy
            # renormalization after H2/H4 shaping does not darken 1-8 kHz,
            # keeping 1000 Hz (H4) restrained while lifting F2/presence/high air.
            shelf = np.interp(HZ,[700.,1150.,1650.,2500.,4000.,6000.,8500.,11000.],
                              [0.,.42,1.45,.52,.42,.44,.32,0.])
            shelf[HZ<700.] = 0.
            response *= np.exp(sample(x.excess)*(excess(harmonic)+DB*shelf))
        response *= np.minimum(1.,(harmonic/.80)**4)
        # Keep energy of the closed-flow harmonics nearly constant across changes in OQ.
        amp0 = np.abs((1.-u)*h[a]+u*h[b])**2*(1.-noise**2)
        valid = harmonic>=.80
        factor = np.sqrt(np.sum(amp0*valid,axis=1)/np.maximum(
            np.sum(np.abs(response)**2*valid,axis=1),1.e-14))
        response *= np.clip(factor[:,None],.77,1.33)
        drift = rnd[sl,ip]*(1.-p+ip) + rnd[sl,ip+1]*(p-ip)
        delta = (times[sl]-index[sl])[:,None]
        disp = (.34+.38*np.minimum(noise,.45))*blur
        response *= phasor * np.exp(1j*(disp*drift - delta*2*np.pi*HZ/SR))
        response[:,0] = 0.
        pulses = np.roll(irfft(response,axis=1),N_FFT//2,axis=1)*impulse_win
        pulses *= amps[sl,None]
        for pulse,at in zip(pulses,index[sl]):
            signal[at:at+N_FFT] += pulse
    # Relate aspiration to the glottal aperture. The open phase precedes the
    # next closure. Random turbulence remains present even when closure is leaky.
    for start,period,i in zip(times,periods,left):
        a,b = int(start),min(size,int(start+period))
        if b-a<3:
            continue
        phase = (np.arange(a,b)-start)/period
        depth = np.clip(.45-.40*x.leak[i]+.10*x.pressure[i],.05,.65)
        gain = 1.-depth*np.cos(2.*np.pi*(phase-.09))
        mod[a:b] = gain/np.sqrt(1.+.5*depth**2)
    v = np.repeat(c.voiced.astype(float),HOP)
    gate = gaussian_filter1d(v,.38*HOP,mode="constant")
    return signal[N_FFT//2:N_FFT//2+size]*gate,1.+(mod-1.)*gate


def _turbulence(h,ap,rng):
    """Time-varying filtering of one continuous noise process, not one draw per frame."""
    n = len(h)*HOP
    white = rng.standard_normal(n+N_FFT)
    obs = np.lib.stride_tricks.sliding_window_view(white,N_FFT)[::HOP][:len(h)]
    y = np.zeros(n+N_FFT)
    win = np.hanning(4*HOP+1)[:-1]*.5
    a,b = N_FFT//2-2*HOP,N_FFT//2+2*HOP
    for i in range(0,len(h),192):
        t = slice(i,i+192)
        data = irfft(rfft(obs[t],axis=1)*h[t]*ap[t],axis=1)[:,a:b]*win
        for j,z in enumerate(data):
            y[(i+j)*HOP:(i+j+4)*HOP] += z
    return y[2*HOP:2*HOP+n]


def synthesize_pulses(performance,phase,*,seed):
    c = performance.ctrl
    if c.sr!=SR or c.n_fft!=N_FFT or c.hop!=HOP or not len(c.f0_hz):
        raise ValueError("Expected the 24 kHz / 5 ms Stage 7 clock")
    source = Excitation.from_performance(performance)
    pulses,noise = (np.random.default_rng(z) for z in np.random.SeedSequence(seed).spawn(2))
    h,ap = _filter(c),_noise_floor(c)
    harmonic,cycle = _voiced(c,source,h,ap,phase,pulses)
    return harmonic + cycle*_turbulence(h,ap,noise)
