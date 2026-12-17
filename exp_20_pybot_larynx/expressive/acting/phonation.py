"""Coordinate vocal effort, voice quality, vowel articulation and radiation level."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from exp_20_pybot_larynx import N_BINS, SR
from exp_20_pybot_larynx.larynx.synth import LarynxControl

from .motion import Motion

HZ = np.linspace(0.,SR/2,N_BINS)
DB = np.log(10.)/20.
_OCT = np.log2(np.maximum(HZ,120.)/1000.)*np.clip((12000.-HZ)/4000.,0.,1.)
_BANDS = np.array([0., 530., 1160., 3120., 5850., 9100., 12000.])
# Partial correlations re-estimated on the local voice, conditional on each
# final, tone and phrase boundary. Attenuate the uncertain band above 8 kHz.
_PER_ST = np.interp(HZ,_BANDS,[0,0,.296,.0703,.1732,.22,.08])
_PER_DB = np.interp(HZ,_BANDS,[0,0,.1072,.1725,.0479,.0123,0])


def log_rms(log_env):
    """Parseval level of a real filter output under unit-variance white excitation."""
    p = np.exp(2*log_env)
    return .5*np.log((p[:,0]+p[:,-1]+2*p[:,1:-1].sum(axis=1))/(2*p.shape[1]-2))


def _shape(env, jaw, smile):
    # Local, smooth deformations. Pin DC, F3 and the sibilance region.
    # Overlap the gestures instead of repeatedly warping a previously edited tract.
    i = np.arange(N_BINS,dtype=float)
    lower = np.exp(-.5*((HZ-720.)/435.)**2)
    mid = np.exp(-.5*((HZ-1950.)/545.)**2)
    step = np.clip(.029*jaw[:,None]*lower + .015*smile[:,None]*mid,-.026,.032)
    src = np.clip(i*(1-step),0,N_BINS-1)
    left = np.minimum(src.astype(int),N_BINS-2)
    w = src-left
    return np.take_along_axis(env,left,1)*(1.-w) + np.take_along_axis(env,left+1,1)*w


def realize(motion: Motion, *, spectral: bool = True, source: bool = True) -> LarynxControl:
    """Apply a frame score without mutating the neutral trajectory.

    'spectral' and 'source' are ablation switches. They never change the time map.
    """
    base = motion.neutral
    c = base.copy()
    v = base.voiced
    c.f0_hz[v] *= np.exp2(motion.pitch_st[v]/12.)
    gain = np.maximum(motion.level_db,-23.)
    gain = np.where(gain>4.7,4.7+2.76*np.tanh((gain-4.7)/2.76),gain)
    # Preserve voiceless consonants and silence. Only scale articulation strength.
    uv = ~v & motion.active
    c.log_env[uv] += DB*gain[uv,None]
    if not v.any():
        return c

    rime = np.zeros(len(v),bool)
    for s in motion.spans:
        rime[s.split_fr:s.end_fr] = True
    air = np.clip(motion.leak[v],0,1.15)
    pressure = np.clip(motion.press[v],-.86,1.24)
    instability = motion.shake[v]
    closure = motion.catch[v]
    rough = np.clip(motion.rough[v],0,1.)
    whispered = motion.whisper[v]>.5
    f0 = c.f0_hz[v]
    old_tilt = base.glottal_tilt_db_per_oct[v]
    old_env = base.log_env[v] + DB*old_tilt[:,None]*_OCT
    old_power = log_rms(old_env)
    tract = base.log_env[v].copy()
    if spectral:
        jaw = np.clip(motion.jaw[v],-1.,1.)*rime[v]
        smile = np.clip(motion.smile[v],-1.,1.)*rime[v]
        tract = _shape(tract,jaw,smile)
        tract += DB*(motion.pitch_st[v,None]*_PER_ST + gain[v,None]*_PER_DB)
        if motion.bands_db.any():
            from .calibration import _BASIS
            tract += DB*(motion.bands_db[v] @ _BASIS)
        # Focus and smile brighten different bands. Do not apply vowel EQ to frication.
        tract += DB*(smile[:,None]*1.3*np.exp(-.5*((HZ-2550)/1050)**2)
                     +jaw[:,None]*1.0*np.exp(-.5*((HZ-1050)/650)**2))

    if motion.projection.any():
        from .projection import radiation
        tract += DB*radiation(HZ,f0,motion.projection[v],motion.reference_hz,
                              source=source,spectral=spectral)
        gain += 2.35*np.maximum(0.,motion.projection)
    if source:
        # Rd in the shared renderer has unit magnitude. Closure must also change
        # the first harmonics and aspiration. Avoid an indiscriminate high shelf.
        rd = np.clip(base.rd[v]+.56*air-.34*pressure+.085*rough,.67,2.15)
        c.rd[v] = rd
        # On low-F0 voices (<190 Hz), long glottal periods amplify cycle jitter/shimmer into warble.
        low_v = float(np.clip((190. - motion.reference_hz) / 70., 0., 1.))
        shake_scale = 1. - .30 * low_v
        c.jitter_frac[v] = np.clip(base.jitter_frac[v]+.007*shake_scale*instability+.018*closure
                                   +.007*rough+.0015*air,.001,.034)
        c.shimmer_frac[v] = np.clip(base.shimmer_frac[v]+.024*shake_scale*instability+.082*closure
                                    +.032*rough+.006*air,.004,.135)
        support = motion.support[v]
        c.jitter_frac[v] *= 1.-.56*support
        c.shimmer_frac[v] *= 1.-.54*support
        c.glottal_tilt_db_per_oct[v] = np.clip(old_tilt+1.10*pressure-.57*air,-2.4,2.2)
        harmonic = HZ / f0[:,None]
        first = np.exp(-.5*((harmonic-1.)/.43)**2)
        second = np.exp(-.5*((harmonic-2.)/.52)**2)
        delta_h = (1.50*air-1.05*pressure+.35*closure)[:,None]*(first-.45*second)
        tract += DB*delta_h
        # BAP is an amplitude. Mix in power, preserving band differences and VOT noise.
        p0 = base.bap[v]**2
        band = np.array([.12,.36,.62,.74,.65,.45])
        tight = np.maximum(0.,pressure)[:,None]*[.48,.34,.18,.10,.04,.01]
        p = p0*(1.-tight*(1.-p0))
        aspirate = np.clip(air[:,None]**1.55*band + .52*closure[:,None],0.,.94)
        p += (1.-p)*aspirate
        p *= 1.-support[:,None]*[.65,.58,.40,.23,.10,.035]*(1.-p)
        c.bap[v] = np.sqrt(np.clip(p,.000025,.983))
        if motion.let_go.any():
            ending = motion.let_go[v]>.5
            mask = v & (motion.let_go>.5)
            c.voiced[mask] = False
            c.f0_hz[mask] = 0.
            c.bap[mask] = .99
            c.jitter_frac[mask] = c.shimmer_frac[mask] = c.glottal_tilt_db_per_oct[mask] = 0.
            tract[ending] += DB*np.interp(HZ,[0,190,650,2150,4800,12000],[-13,-8,-1,2.,2.8,-1.])
        if whispered.any():
            # True aperiodic excitation with realistic open-glottis formant broadening
            # (~110 Hz bandwidth) and warm silky rolloff above 3.5 kHz.
            w = v & (motion.whisper>.5)
            c.voiced[w] = False
            c.f0_hz[w] = 0.
            c.bap[w] = .99
            c.jitter_frac[w] = c.shimmer_frac[w] = c.glottal_tilt_db_per_oct[w] = 0.
            tract[whispered] = gaussian_filter1d(tract[whispered],4.6,axis=1,mode="nearest")
            curve = np.interp(HZ,[0,140,360,750,1500,2600,4200,7000,12000],
                               [-12.,-8.,-3.5,-.8,.4,.0,-2.8,-7.2,-11.5])
            tract[whispered] += DB*curve
            gain[w] -= .9  # active unvoiced calibration in v2

    # Calibrate the level AFTER closure, tilt and tract changes. This preserves
    # the intended dynamic envelope, rather than equating loud and quiet styles.
    shaped = tract + DB*c.glottal_tilt_db_per_oct[v,None]*_OCT
    comp = np.clip(old_power-log_rms(shaped),-7*DB,7*DB)
    # Ramp glottal-catch attenuation smoothly into the unvoiced arrest rather
    # than applying a hard 1-frame step cliff when catch crosses 0.63.
    catch_ramp = 5.8*np.clip((motion.catch[v]-.40)/.28,0.,1.)**1.4 if source else 0.
    c.log_env[v] = np.clip(tract + (comp + DB*(gain[v]-catch_ramp))[:,None],-20.,5.)
    if source:
        # A short arrested expiration at a strong catch. The dip in pressure
        # starts before loss of periodicity and the noisy re-entry lags behind.
        stop = v & (motion.catch>.63)
        c.voiced[stop] = False
        c.f0_hz[stop] = 0.
        c.bap[stop] = .99
        c.jitter_frac[stop] = c.shimmer_frac[stop] = c.glottal_tilt_db_per_oct[stop] = 0.
    return c
