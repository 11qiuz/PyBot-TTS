from exp4_choose import *
from exp4 import _indices, _masks
from tools.naturalness.zh_p9_trajectory_match import _kernel,_matrix_power,_covariance_map,BASE_HZ
from types import SimpleNamespace
from exp4_style import init as register
arms=['inv_low','inv_high','inv_strict','inv_shape','inv_voice','inv_pair']
options={'names':['dev10']}

class Inverse:
 def __init__(self,v,m):
    self.m=g=m.voiced
    s=base_sample(v,19000)
    s=s[_indices(s,True,np.percentile(s[:,1],95)-24.,3500)]
    x=shape(interp(mel_dct_to_log_env(s[:,8:]),FREQ,np.interp(BAND,FREQ,g.axis)))
    q=g.query(x,s[:,0]*BASE_HZ/g.source_hz,s[:,1],s[:,2:8])
    self.x=x
    r=g.motion
    p=_kernel(q,r.keys,r.bias,r.temp)
    p/=p.sum(1,keepdims=True)
    p/=p.sum(0,keepdims=True)+1.e-16
    self.mu=p.T@x
    self.data=r.values[:,:len(BAND)]
    self.origin=self.data.mean(0)
    self.x_mu=self.mu.mean(0)
    self.restore=_covariance_map(self.mu,x,.06)
    self.match_inverse=self.mu
    self.extra=np.column_stack([self.data,self.mu]).astype('f')
    self.gauss=g.dist.map
    self.damp=np.clip(g.dist.target_sd/(g.dist.sd+.1),.74,1.42)
    self.recover=_covariance_map(x,self.data,.2)
    self.cover=x.mean(0)
    print('inv',round(g.hz),np.std(self.mu).round(2),np.std(self.data).round(2),flush=True)
 def features(self,u,c):
    a=u.control
    g=self.m
    r=g.motion
    v=a.voiced
    warp=interp(a.log_env[v],FREQ,g.axis)
    b=shape(interp(warp,FREQ,BAND))
    q=g.query(b,a.f0_hz[v],rms_db(a.log_env[v]),a.bap[v])
    w=r.values
    r.values=self.extra
    match,sel=r.match(q)
    r.values=w
    y,rq=np.split(match,2,axis=1)
    y-=self.origin-g.dist.target_mu
    rq-=self.x_mu-self.cover
    # estimate q excursions that were not covered by the matched neighbors
    e=b-rq
    mean=shape(interp(c.log_env[v],FREQ,BAND))
    fine=self.data[sel]-y
    return SimpleNamespace(q=b,y=y,rq=rq,e=e,sel=sel,mean=mean,fine=fine,
             global_=g.dist.baseline(b),detail=b-gaussian_filter1d(b,1.7,axis=1))
 def apply(self,out,u,f,*,alpha=.6,ratio=.7,slope=.0,full=.33,bright=.0,temporal=.74,start=.2):
    v=u.control.voiced
    c=out.copy()
    env=c.log_env[v]
    norm=rms_db(env)
    z=f.e@self.recover
    offset=(1.-slope)*z+slope*f.e*self.damp
    y=f.y+alpha*offset
    if bright:
        y+=bright*(f.fine-gaussian_filter1d(f.fine,1.7,axis=1))
    if full:
        y+=full*(f.global_-y)
    freq=np.interp(BAND,[0,165,350,750,1400,2350,3150,4550,6600,12000],
                   [.02,.03,.52,.96,1.,.97,.68,.34,.13,.0])
    d=shape(y-f.mean)
    if temporal:
        d=gaussian_filter1d(d,temporal,axis=0)
    if start:
        initial=_masks(u,.75)[-1]
        mix=ratio+start*gaussian_filter1d(initial,2.)[v,None]
    else:mix=ratio
    d=freq*d*mix
    env+=interp(d,BAND,FREQ)
    c.log_env[v]=env+DB*(norm-rms_db(env))[:,None]
    return c

def init(v,e,m):
 return register(v,e,m),np.load(ROOT/'gaps.npy'),Inverse(v,m)

def resolve(arm,m,u,params,pre,txt):
 param,loss,inv=params
 m.art=BASE
 if 'prepared' not in pre:
    m.voice.clarity=loss@np.array([.36,.43],dtype='f')
    a=repair(controls(m.voice,txt,m.settings,cadence=m.cadence))
    m.voice.clarity=None
    c=m.convert(a)
    tune(c,m,a,param,pitch=.96,level=.0,body=.0)
    f=inv.features(a,c)
    pre['prepared']=a,c,f
 a,c,f=pre['prepared']
 opts={'inv_low':dict(alpha=.52,ratio=.42,slope=.37,full=.28,bright=.52),
       'inv_high':dict(alpha=.69,ratio=.8,slope=.48,full=.15,bright=.63),
       'inv_strict':dict(alpha=1.,ratio=1.,slope=.89,full=.05,bright=.25,start=.1),
       'inv_shape':dict(alpha=.83,ratio=.78,slope=1.,full=.25,bright=.9,temporal=1.8),
       'inv_voice':dict(alpha=.43,ratio=.7,slope=.24,full=.1,bright=.82),
       'inv_pair':dict(alpha=.95,ratio=.42,slope=.94,full=.21,bright=.72,temporal=.83,start=.63)}
 out=inv.apply(c,a,f,**opts[arm])
 return out,dict(coh_mix=BASE.phase)
