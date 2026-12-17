from tools.naturalness.zh_p9_trajectory_match import *
from tools.naturalness.zh_p9_trajectory_match import _indices,_noise_features,_voiced_features,_Motion,_Distribution
class CustomVoiced:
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
        ratio = self.hz/self.source_hz
        r = 1.+1.12*(np.clip(ratio**.23,.79,1.10)-1.)
        low = 1.+1.12*(np.clip(ratio,.40,1.20)-1.)
        src = np.array([0.,self.source_hz,820.,3600.,6600.,9800.,12000.])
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




class CustomUV:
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
        ratio = 1.+.5*(np.clip((np.median(reference[reference[:,0]>60,0])/np.median(source[source[:,0]>60,0]))**.18,.83,1.08)-1.)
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
