"""Match continuous trajectories in vocal-tract control space.

Enrollment estimates a frequency warp, a covariance map and the occupancy
of reference states relative to a fixed TRAIN sample. A forward/backward
pass can advance through adjacent states or restart. It never accesses
samples, residuals, text, phase or a learned speaker encoder.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from exp_20_pybot_larynx.clone.profile import mel_dct_to_log_env
from exp_20_pybot_larynx.larynx.synth import LarynxControl

FREQ = np.linspace(0.,12000.,513)
BAND = 600.*np.expm1(np.linspace(0.,np.log(21.),96))
DB = np.log(10.)/20.
BASE_HZ = 238.
# Bound temporary state lattices and emissions even for multi-paragraph input.
_BLOCK = 680
_MARGIN = 24


def interp(x, old, new):
    j = np.searchsorted(old,new).clip(1,len(old)-1)
    w = np.clip((new-old[j-1])/(old[j]-old[j-1]),0.,1.)
    return (x[:,j-1]*(1.-w)+x[:,j]*w).astype(np.float32)


def rms_db(env):
    return 10*np.log10(1.e-15+np.mean(np.exp(2*env),axis=1))


def shape(env):
    return env-env.mean(1,keepdims=True)


def _matrix_power(a, power):
    values, vec = np.linalg.eigh(a)
    return (vec*np.power(np.maximum(values,1.e-7),power)) @ vec.T


def _covariance_map(x, y, floor):
    # Positive-definite Gaussian transport. The floor protects rare phones
    # and references that have very little variance in a frequency band.
    ridge = np.eye(x.shape[1])*floor
    xx = np.cov(x.T)+ridge
    yy = np.cov(y.T)+ridge
    root = _matrix_power(xx,.5)
    inv = _matrix_power(xx,-.5)
    return (inv@_matrix_power(root@yy@root,.5)@inv).astype(np.float32)


def _indices(x, voiced, cutoff, limit, *, contiguous=False):
    ok = (x[:,0]>50.) == voiced
    ids = np.flatnonzero(ok & (x[:,1]>cutoff))
    if len(ids)>limit:
        # Keep neighboring frames together on the reference side.
        ids = ids[:limit] if contiguous else ids[np.linspace(0,len(ids)-1,limit).round().astype(int)]
    return ids


def _kernel(query, pool, bias, temperature):
    logits = (2.*query)@pool.T
    logits += bias
    logits -= logits.max(1,keepdims=True)
    logits /= temperature
    np.maximum(logits,-72.,out=logits)
    np.exp(logits,out=logits)
    return logits


def _advance(weights, adjacent, advance_two, memory):
    """Smoothed state posterior with a nonzero probability of a fresh start."""
    n,m = weights.shape
    hold, step, skip = .20*memory,.62*memory,.18*memory
    restart = (1.-memory)/m
    forward = np.empty_like(weights)
    forward[0] = weights[0]/weights[0].sum()
    for i in range(1,n):
        prev = forward[i-1]
        prob = hold*prev+restart
        prob[1:] += step*prev[:-1]*adjacent[:-1]
        prob[2:] += skip*prev[:-2]*advance_two[:-2]
        prob *= weights[i]
        forward[i] = prob/(prob.sum()+1.e-18)
    back = np.ones(m,np.float32)
    for i in range(n-2,-1,-1):
        h = back*weights[i+1]
        prob = hold*h+restart*h.sum()
        prob[:-1] += step*h[1:]*adjacent[:-1]
        prob[:-2] += skip*h[2:]*advance_two[:-2]
        back = prob/(prob.mean()+1.e-18)
        forward[i] *= back
    forward /= np.maximum(forward.sum(1,keepdims=True),1.e-24)
    return forward


class _Distribution:
    def __init__(self, x, y, ridge, mix):
        self.mu = x.mean(0)
        self.sd = x.std(0)
        self.target_mu = y.mean(0)
        self.target_sd = y.std(0)
        self.map = _covariance_map(x,y,ridge)
        self.query_map = (1.-mix)*np.eye(x.shape[1],dtype=np.float32)+mix*self.map
        self.query_sd = (1.-mix)*self.sd+mix*self.target_sd

    def baseline(self, z):
        return (z-self.mu)@self.map+self.target_mu


class _Motion:
    """Compute column weights once per profile, independently of the new text."""
    def __init__(self, src, tgt, values, ids, temperature, balance, memory, steps,
                 *, ridge, full_calibration=False):
        self.keys = tgt
        self.values = values
        self.temp = temperature
        self.memory = memory
        self.adjacent = np.r_[np.diff(ids)==1,False]
        self.advance_two = np.r_[self.adjacent[1:] & self.adjacent[:-1],False]
        self.bias = -np.einsum("ij,ij->i",tgt,tgt)
        prob = _kernel(src,tgt,self.bias,temperature)
        weight = np.ones(len(tgt),np.float32)
        for _ in range(steps):
            weight = 1./(prob.T@(1./(prob@weight+1.e-25))+1.e-25)
            weight /= weight.mean()
        prices = temperature*np.log(np.maximum(weight,1.e-25))
        self.bias += balance*prices
        del prob
        # Estimate smoothing loss on TRAIN, never on the synthesis sentence.
        calibration = self.bias+(1.-balance)*prices if full_calibration else self.bias
        est = _kernel(src,tgt,calibration,temperature)
        est /= est.sum(1,keepdims=True)
        mapped = est@values[:,:len(BAND)]
        self.mean = mapped.mean(0)
        self.restore = _covariance_map(mapped,values[:,:len(BAND)],ridge)

    def _match(self,z):
        w = _kernel(z,self.keys,self.bias,self.temp)
        w = _advance(w,self.adjacent,self.advance_two,self.memory)
        return w@self.values,w.argmax(1)

    def match(self,z):
        if len(z)<=_BLOCK:
            return self._match(z)
        means,nearest = [],[]
        for i in range(0,len(z),_BLOCK):
            start = max(0,i-_MARGIN)
            end = min(len(z),i+_BLOCK)
            m,j = self._match(z[start:end+_MARGIN])
            means.append(m[i-start:end-start])
            nearest.append(j[i-start:end-start])
        return np.vstack(means),np.concatenate(nearest)


def _voiced_features(x,p,level,bap,hz,mean,sd):
    # The central bands distinguish vowels. Condition also on register,
    # intensity and breathiness to avoid using a weak tail for a stressed peak.
    z = gaussian_filter1d((x-mean)/(.50+.50*sd),1.35,axis=1)
    w = np.interp(BAND,[0,130,250,500,3000,4000,5500,9800,12000],
                  [.04,.32,.90,1.,1.15,.76,.28,.14,.02])
    pitch = np.log2(np.maximum(60,p)/hz).clip(-.7,.7)
    return np.column_stack((z*np.sqrt(w/w.sum()),.55*pitch,.18*bap[:,0],
                            .14*bap[:,1],np.clip(level/85.,-.4,.15))).astype(np.float32)


class Voiced:
    """Register, harmonic envelope and aperiodicity of voiced frames."""
    def __init__(self, source, reference):
        si = _indices(source,True,np.percentile(source[:,1],95)-24.,3500)
        ti = _indices(reference,True,np.percentile(reference[:,1],95)-24.,6000,contiguous=True)
        if len(ti)<30 or len(si)<30:
            raise ValueError("Not enough voiced sound in enrollment or source")
        s,t = source[si],reference[ti]
        # Use an evenly distributed pitch sample, even when the ordered
        # spectral state pool is capped for long references.
        tone = reference[_indices(reference,True,np.percentile(reference[:,1],95)-24.,2250)]
        self.hz = float(np.clip(np.median(tone[:,0]),68.,390.))
        self.source_hz = float(np.median(s[:,0]))
        self.sl = np.percentile(s[:,1],75)
        self.bap_bias = .55*(tone[:,2:8].mean(0)-s[:,2:8].mean(0))
        width = np.diff(np.percentile(12*np.log2(tone[:,0]/self.hz),[16,84]))[0]
        self.pitch_scale = np.clip(width/7.3,.60,1.32)*1.12
        # H1 tracks the register more closely than vocal tract resonances.
        ratio = self.hz/BASE_HZ
        r = 1.+1.12*(np.clip(ratio**.23,.79,1.10)-1.)
        low = 1.+1.12*(np.clip(ratio,.40,1.20)-1.)
        src = np.array([0.,230.,820.,3600.,6600.,9800.,12000.])
        tgt = src*[1.,low,r,r,.45+.55*r,.8+.2*r,1.]
        self.axis = np.interp(FREQ,tgt,src)
        x = shape(interp(mel_dct_to_log_env(s[:,8:]),FREQ,np.interp(BAND,tgt,src)))
        y = shape(interp(mel_dct_to_log_env(t[:,8:]),FREQ,BAND))
        self.dist = d = _Distribution(x,y,.06,.36)
        a = self.query(x,s[:,0]*BASE_HZ/self.source_hz,s[:,1],s[:,2:8])
        b = _voiced_features(y,t[:,0],t[:,1]-np.percentile(t[:,1],75),t[:,2:8],
                             self.hz,d.target_mu,d.target_sd)
        log_f0 = np.log2(t[:,0])
        micro = log_f0-gaussian_filter1d(log_f0,3.5)
        values = np.column_stack((y,t[:,2:8],t[:,1]-np.percentile(t[:,1],75),
                                  np.log(t[:,0]),micro)).astype(np.float32)
        self.motion = _Motion(a,b,values,ti,.042,.62,.82,20,ridge=.06,full_calibration=True)

    def query(self,x,p,level,bap):
        d = self.dist
        return _voiced_features((x-d.mu)@d.query_map,p,level-self.sl,bap,BASE_HZ,0.,d.query_sd)

    def apply(self, src, out, initial, guard=0.):
        v = src.voiced
        if not v.any():
            return
        warp = interp(src.log_env[v],FREQ,self.axis)
        level = rms_db(src.log_env[v])
        x = shape(interp(warp,FREQ,BAND))
        query = self.query(x,src.f0_hz[v],level,src.bap[v])
        data,sel = self.motion.match(query)
        target = data[:,:96]
        y = target-self.motion.mean
        mapped = .44*(y@self.motion.restore)+.56*y+self.dist.target_mu
        global_shape = self.dist.baseline(x)
        alpha = np.interp(BAND,[0,150,300,1000,1800,3000,5000,12000],
                           [1.05,1.05,.35,.35,.35,1.05,1.05,1.05])
        goal = global_shape+alpha*(mapped-global_shape)
        fine = self.motion.values[sel,:96]-target
        goal += .89*(fine-gaussian_filter1d(fine,2.,axis=1))
        delta = .55*gaussian_filter1d(goal-x,.73,axis=0)+.45*(gaussian_filter1d(goal,.73,axis=0)-x)
        env = warp+interp(delta.clip(-5.,5.),BAND,FREQ)
        if guard:
            prior = interp(global_shape,BAND,FREQ)
            # Preserve the two lowest formants where moving the spectrum
            # toward a different vowel would compromise intelligibility.
            correction = shape(prior-env)
            band = np.interp(FREQ,[0,160,320,850,1700,2400,3500,6800,12000],
                             [.05,.2,.95,1.,1.,.78,.13,.03,0.])
            env += guard*band*gaussian_filter1d(correction,2.,axis=1)
        # Retain tongue motion where the vowel first emerges from the onset.
        weight = np.interp(FREQ,[0,260,420,1300,1800,3000,3700,12000],[0,.28,.75,1.,1.,.6,0.,0.])
        seen = shape(interp(interp(env,FREQ,BAND),BAND,FREQ))
        env += initial[v,None]*weight*(interp(global_shape,BAND,FREQ)-seen)
        level += .45*np.clip(data[:,102]+self.sl-level,-9.,9.)
        out.log_env[v] = env+DB*(level-rms_db(env))[:,None]
        bap = data[:,96:102]
        ap = .6*bap+.4*np.clip(src.bap[v]+self.bap_bias,.004,1.)
        ap[:,:2] = np.clip(1.15*ap[:,:2],.005,.65)
        out.bap[v] = ap
        f0 = np.clip(self.hz*(src.f0_hz[v]/BASE_HZ)**self.pitch_scale,60.,495.)
        f0 *= np.exp(.1*np.clip(data[:,103]-np.log(f0),-.22,.22))
        f0 *= np.exp2(.6*np.clip(data[:,104],-.07,.07))
        weak = ((.8*bap[:,0]+.2*bap[:,1]>.31)&(level<self.sl-6.)) | ((level<self.sl-18.)&(bap[:,0]>.14))
        out.voiced[v] = ~weak
        out.f0_hz[v] = np.where(weak,0.,f0)


def _noise_features(x,level,proximity,mean,sd):
    smooth = gaussian_filter1d(x,.92,axis=1)
    z = (smooth-mean)/(.54+.46*sd)
    w = np.interp(BAND,[0,150,700,1500,3200,6000,8800,12000],[.09,.5,.9,1.3,1.4,1.3,1.,.2])
    power = np.exp(np.clip(2*smooth,-12.,12.))*(BAND+600.)
    power /= np.maximum(power.sum(1,keepdims=True),1.e-8)
    center = np.sqrt(power@BAND/12000.)
    return np.column_stack((z*np.sqrt(w/w.sum()), .434*np.clip(level/19.,-2.,.4),
                            .12*proximity,1.25*power[:,BAND>3200].sum(1),
                            1.25*power[:,BAND>5800].sum(1),1.75*center)).astype(np.float32)


class Unvoiced:
    """Keep fricative and plosive structure separate from the harmonic mapping."""
    def __init__(self,source,reference):
        self.sl = np.percentile(source[:,1],90)
        tl = np.percentile(reference[:,1],90)
        si = _indices(source,False,self.sl-33.,3600)
        ti = _indices(reference,False,tl-33.,4000,contiguous=True)
        self.motion = None
        # A long sustained vowel cannot supply an unvoiced distribution.
        if len(ti)<24 or len(si)<24:
            return
        s,t = source[si],reference[ti]
        ratio = 1.+.5*(np.clip((np.median(reference[reference[:,0]>60,0])/BASE_HZ)**.18,.83,1.08)-1.)
        grid = np.array([0.,3000.,5400.,8500.,12000.])
        self.axis = np.interp(FREQ,grid*[1.,ratio,ratio,.5+.5*ratio,1.],grid)
        self.ref = shape(mel_dct_to_log_env(t[:,8:])).astype(np.float32)
        base = shape(interp(mel_dct_to_log_env(s[:,8:]),FREQ,self.axis))
        x = shape(interp(base,FREQ,BAND))
        y = shape(interp(self.ref,FREQ,BAND))
        self.dist = d = _Distribution(x,y,.10,.42)
        near = gaussian_filter1d((reference[:,0]>0).astype(float),5.)[ti]
        a = self.query(x,s[:,1]-self.sl,np.zeros(len(x)))
        b = _noise_features(y,t[:,1]-tl,near,d.target_mu,d.target_sd)
        data = np.column_stack([y,t[:,1]-tl]).astype(np.float32)
        self.motion = _Motion(a,b,data,ti,.042,.25,.80,15,ridge=.2)

    def query(self,x,level,near):
        d = self.dist
        return _noise_features((x-d.mu)@d.query_map,level,near,0.,d.query_sd)

    def apply(self,src,out):
        if self.motion is None:
            return
        lv = rms_db(src.log_env)
        j = (~src.voiced)&(lv>self.sl-33.)
        if not j.any():
            return
        warp = interp(src.log_env[j],FREQ,self.axis)
        x = shape(interp(warp,FREQ,BAND))
        near = gaussian_filter1d(src.voiced.astype(float),5.)[j]
        m = self.motion
        data,sel = m.match(self.query(x,lv[j]-self.sl,near))
        y = gaussian_filter1d(data[:,:96],.62,axis=0)
        y += .38*((y-m.mean)@m.restore-(y-m.mean))
        target = interp(y,BAND,FREQ)
        fine = self.ref[sel]
        target += .75*(fine-gaussian_filter1d(fine,3.8,axis=1))
        mix = .8*np.interp(FREQ,[0,200,900,2000,3500,9800,12000],[1.,.7,.68,1.,1.,1.,1.])
        env = shape(warp)*(1.-mix)+target*mix
        level = lv[j]+.17*np.clip(data[:,-1]+self.sl-lv[j],-8.,8.)
        out.log_env[j] = env+DB*(level-rms_db(env))[:,None]
