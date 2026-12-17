from exp4_choose import *

arms=['cm_raw','cm_control','cm_bridge','cm_steady','cm_mixed','cm_fast','cm_round']
def shield(src,out,u,m,global_mix=.3,ramp=.7,bias=.0,weight=.0,legacy=False):
 v=src.voiced
 lv=rms_db(out.log_env[v])
 x=src.log_env[v]
 if bias:
  # Broad formant warp: H1 remains aligned to the enrollment register.
  alt=np.interp(FREQ,[0,195,420,1300,3100,6800,12000],[0,0,.76,1.,1.,.73,0.])
  axis=m.voiced.axis+bias*alt*(FREQ-m.voiced.axis)
 else:axis=m.voiced.axis
 t=shape(interp(interp(x,FREQ,axis),FREQ,BAND))
 d=m.voiced.dist
 z=t-d.mu
 converted=d.target_mu+z*(.4+.60*(d.target_sd/(d.sd+.02)).clip(.82,1.23))
 converted=interp(converted,BAND,FREQ)
 start=np.zeros(len(v))
 for w,(l,s,r) in zip(u.units,u.spans):
  o=w['onset']
  pos=np.arange(l,r)-s
  p=np.maximum(np.exp(-np.maximum(0,pos)/10.),.13*np.exp(np.minimum(0,pos)))
  if o in ('d','t','p','b','g','k'):start[l:r]=p
  elif o in ('h','f','s','sh','x','zh','ch','j','q','z','c'):start[l:r]=p*.73
  elif o:start[l:r]=p*.53
  if w['final'] in ('uo','ua','uan','uang','iou','ai','ao','ou','iao','uei','ou','uai','ian','ie'):
   start[s:r]=np.maximum(start[s:r],.56)
 y=out.log_env[v]
 w=np.interp(FREQ,[0,180,350,525,1350,2050,2650,3250,4800,12000],[.02,.05,.55,.9,1.,.92,.62,.22,.015,0.])
 amount=np.clip(global_mix+ramp*gaussian_filter1d(start,1.3)[v,None],0.,1.)*w
 # Compare the frequency distribution in bands where the two models overlap.
 delta=(converted-y)
 delta-=np.average(delta,axis=1,weights=np.interp(FREQ,[0,250,3500,6300,12000],[.3,1.,1.,.15,0.]))[:,None]
 env=y+amount*gaussian_filter1d(delta,1.75,axis=1)
 if weight:
  lp=gaussian_filter1d(env,.94,axis=0)
  env+=weight*(lp-env)
 out.log_env[v]=env+DB*(lv-rms_db(env))[:,None]
 return out

def resolve(arm,m,u,params,pre,txt):
 param,loss=params
 m.art=BASE
 if arm=='cm_raw':return u.control.copy(),dict(coh_mix=.62)
 if arm=='cm_control':
  c=m.convert(u);tune(c,m,u,param,pitch=1.,level=.0,body=.0)
  return c,dict(coh_mix=BASE.phase)
 if 'prepared' not in pre:
  m.voice.clarity=loss@np.array([.36,.43],dtype='f')
  a=repair(controls(m.voice,txt,m.settings,cadence=m.cadence))
  m.voice.clarity=None
  c=m.convert(a)
  tune(c,m,a,param,pitch=1.,level=.0,body=.0)
  pre['prepared']=a,c
 a,c=pre['prepared']
 c=c.copy()
 if arm=='cm_steady':shield(a.control,c,a,m,.75,.55,.25,.2)
 if arm=='cm_mixed':shield(a.control,c,a,m,.22,.53,.16,.0)
 if arm=='cm_fast':shield(a.control,c,a,m,.05,.84,.56,.28)
 if arm=='cm_round':shield(a.control,c,a,m,.18,.47,-.22,.12)
 return c,dict(coh_mix=BASE.phase)
