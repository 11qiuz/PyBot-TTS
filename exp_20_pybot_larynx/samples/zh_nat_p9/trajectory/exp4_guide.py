from exp4_project import *
from exp4 import _indices
from tools.naturalness.zh_p9_trajectory_match import _matrix_power,_Motion
import copy
from types import MethodType
from dataclasses import dataclass

STD=Articulation()
@dataclass
class Guide:
 k:int=4
 weight:float=.57
 spread:float=.8
 kind:str='lda'
 tau:float=.042
 memory:float=.82
 balance:float=.62
 pitch:float=1.
 calib:bool=True
 post:float=0.

variants={
 'gg_standard':None,
 'gg_old':Guide(weight=.0,post=.82),
 'gg_light':Guide(weight=.42),
 'gg_tight':Guide(weight=.84,tau=.048,post=.38),
 'gg_shape':Guide(weight=.6,tau=.047,k=7,post=.35),
 'gg_cca':Guide(weight=.7,tau=.05,k=6,kind='cca',post=.36),
 'gg_soft':Guide(weight=.51,tau=.060,memory=.91,balance=.72,pitch=.74,post=.45),
 'gg_bold':Guide(weight=.54,tau=.032,memory=.86,balance=.68,pitch=1.32,post=.24),
}

def guided(proj,opts):
 g=copy.copy(proj.g)
 if opts is None or not opts.weight:return g
 d=g.dist
 r=g.motion
 q=proj.source
 n=opts.k
 fit=getattr(proj,opts.kind)
 diag,A,B=fit[0][:n],fit[1][:,:n],fit[2][:,:n]
 offset=.10*np.eye(n)
 xx=A.T@proj.sigma_s@A+offset
 yy=B.T@proj.sigma_t@B+offset
 k=(diag/diag.max())**opts.spread
 k*=opts.weight/np.linalg.norm(k)
 a=(_matrix_power(xx,-.5)*k)
 b=(_matrix_power(yy,-.5)*k)
 AX=A@a
 BY=B@b
 def query(self,x,p,level,bap):
  original=proj.g.query(x,p,level,bap)
  original[:,-4]*=opts.pitch
  return np.column_stack((original,(x-proj.mus)@AX)).astype('f')
 g.query=MethodType(query,g)
 query_s=g.query(proj.x,q[:,0]*BASE_HZ/g.source_hz,q[:,1],q[:,2:8])
 tkeys=r.keys.copy()
 tkeys[:,-4]*=opts.pitch
 query_t=np.column_stack([tkeys,(proj.y-proj.mut)@BY]).astype('f')
 g.motion=_Motion(query_s,query_t,r.values,proj.ti,opts.tau,opts.balance,opts.memory,20,ridge=.06,full_calibration=opts.calib)
 return g

arms=list(variants)
options={'names':['dev10']}
def init(v,e,m):
 proj=Articulators(v,e,m)
 return proj,np.load(ROOT/'gaps.npy'),{a:guided(proj,k) for a,k in variants.items()}

def preplan(m,txt,pre,loss):
 if 'u' not in pre:
    m.voice.clarity=loss@np.array([.36,.43],dtype='f')
    pre['u']=repair(controls(m.voice,txt,m.settings,cadence=m.cadence))
    m.voice.clarity=None
 return pre['u']

def resolve(arm,m,u,params,pre,txt):
 proj,loss,models=params
 m.art=STD
 a=preplan(m,txt,pre,loss)
 opt=variants[arm]
 m.voiced=models[arm]
 c=m.convert(a)
 if opt and opt.post:
    c=proj.project(a,c,opt.k,opt.post,kind=opt.kind)
 return c,dict(coh_mix=STD.phase)
