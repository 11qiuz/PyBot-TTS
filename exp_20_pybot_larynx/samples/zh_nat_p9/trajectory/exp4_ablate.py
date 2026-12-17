from exp4_style import *
from exp4 import _masks
arms=['ab_ref','ab_pitch','ab_pitch_tilt','ab_voiced','ab_noise','ab_soft','ab_nohigh','ab_static']
def resolve(arm,m,u,params,pre,txt):
 if 'pre' not in pre:
  m.art=BASE
  c=m.convert(u)
  tune(c,m,u,params,pitch=1.,level=0.,body=0.)
  a=u.control
  # Equalize a VTL-shifted source to the mean voice profile in two classes.
  y=a.log_env.copy()
  v=a.voiced
  for mode,z in [(m.voiced,v),(m.unvoiced,~v)]:
   q=interp(a.log_env[z],FREQ,mode.axis)
   mu=interp((mode.dist.target_mu-mode.dist.mu)[None],BAND,FREQ)
   y[z]=q+mu
  y+=DB*(rms_db(a.log_env)-rms_db(y))[:,None]
  pre['pre']=c,y
 a=u.control
 o,y=pre['pre']
 c=o.copy()
 v=a.voiced
 if arm in ('ab_pitch','ab_pitch_tilt'):
  c.log_env[:]=a.log_env if arm=='ab_pitch' else y
  c.bap[:]=a.bap
 if arm=='ab_voiced':
  c.log_env[~v]=a.log_env[~v]
 if arm=='ab_noise':
  c.log_env[v]=a.log_env[v]
 if arm=='ab_soft':
  c.log_env[:]=c.log_env*.68+y*.32
  c.log_env+=DB*(rms_db(o.log_env)-rms_db(c.log_env))[:,None]
 if arm=='ab_nohigh':
  wt=np.interp(FREQ,[0,1400,3200,4500,6500,12000],[0.,0.,.55,.85,.65,.3])
  c.log_env[:]=c.log_env*(1.-wt)+y*wt
  c.log_env+=DB*(rms_db(o.log_env)-rms_db(c.log_env))[:,None]
 if arm=='ab_static':
  c.bap[:]=a.bap
  c.jitter_frac[:]=a.jitter_frac
  c.shimmer_frac[:]=a.shimmer_frac
  c.rd[:]=a.rd
  c.glottal_tilt_db_per_oct[:]=0.
  c.log_env+=DB*(rms_db(a.log_env)-rms_db(c.log_env))[:,None]
 return c,dict(coh_mix=BASE.phase)
