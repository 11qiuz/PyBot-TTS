from exp4_choose import *
from exp4 import _masks
from scipy.ndimage import gaussian_filter1d as gf
from tools.naturalness.zh_p9_trajectory_match import _covariance_map

arms=['sm_a','sm_b','sm_c','sm_d','sm_e','sm_f']
options={'names':['dev10']}
def basis(m,u,c):
 a=u.control
 y=a.log_env.copy()
 v=a.voiced
 for mode,z in ((m.voiced,v),(m.unvoiced,~v)):
  q=interp(a.log_env[z],FREQ,mode.axis)
  mu=interp((mode.dist.target_mu-mode.dist.mu)[None],BAND,FREQ)
  y[z]=q+mu
 if (~v).sum()>0:y[~v]=y[~v]*.73+a.log_env[~v]*.27
 y+=DB*(rms_db(a.log_env)-rms_db(y))[:,None]
 return y

def smooth(m,u,c,y,*,tempo=6.,blend=.64,wide=.14,noisy=.32,restore=.0,cues=.0,level=.0,sil_wt=.0):
 a=u.control
 v=a.voiced
 out=c.copy()
 g=c.log_env
 delta=g-y
 delta-=np.mean(interp(delta,FREQ,BAND),axis=1,keepdims=True)
 stop,obs,sib,ini=_masks(u,.5)
 gesture=gf(ini+.63*obs,1.3)
 hold=np.interp(FREQ,[0,190,450,2700,4600,7500,12000],[.18,.16,.88,1.,.90,.6,.4])
 power=np.clip((rms_db(a.log_env)+52.)/20.,0.,1.)
 z=interp(delta,FREQ,BAND)
 low=gf(z,1.55,axis=1)
 slow=np.zeros_like(z)
 for kind in [v,~v]:
    mask=kind*(power+.08)
    avg=gf(low*mask[:,None],tempo,axis=0)/(gf(mask,tempo)[:,None]+1e-6)
    slow[kind]=avg[kind]
 difference=interp(low-slow,BAND,FREQ)
 attenuation=np.where(v,blend,noisy)
 ramp=wide+gesture*cues
 adj=hold*(attenuation[:,None]*difference+ramp[:,None]*(delta-difference))
 if restore:
    smooth=interp(g-adj,FREQ,BAND)
    range_ok=v & (power>.5)
    tgt=shape(interp(g[range_ok],FREQ,BAND))
    before=shape(smooth[range_ok])
    transform=_covariance_map(before,tgt,.16)
    b=shape(smooth[v])-before.mean(0)
    rec=b@transform-b
    adj[v]-=restore*interp(rec,BAND,FREQ)
 f=g-adj
 want=(1.-level)*rms_db(g)+level*rms_db(a.log_env)
 out.log_env[:]=f+DB*(want-rms_db(f))[:,None]
 return out

def resolve(arm,m,u,params,pre,txt):
 param,loss=params
 m.art=BASE
 if 'prepared' not in pre:
  m.voice.clarity=loss@np.array([.36,.43],dtype='f')
  a=repair(controls(m.voice,txt,m.settings,cadence=m.cadence))
  m.voice.clarity=None
  c=m.convert(a)
  tune(c,m,a,param,pitch=1.,level=.0,body=.0)
  pre['prepared']=a,c,basis(m,a,c)
 a,c,y=pre['prepared']
 opts={
  'sm_a':dict(tempo=4.,blend=.72,wide=.0,noisy=.46),
  'sm_b':dict(tempo=9.,blend=.76,wide=.1,noisy=.45),
  'sm_c':dict(tempo=5.,blend=.53,wide=.17,noisy=.46,restore=.72),
  'sm_d':dict(tempo=12.,blend=.72,wide=.11,noisy=.54,restore=.97,cues=.08),
  'sm_e':dict(tempo=4.5,blend=.32,wide=.11,noisy=.35,restore=.75,cues=.35,level=.32),
  'sm_f':dict(tempo=3.,blend=.44,wide=.01,noisy=.16,restore=.43,cues=.02,level=.21)}
 return smooth(m,a,c,y,**opts[arm]),dict(coh_mix=BASE.phase)
