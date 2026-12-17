from tools.naturalness.zh_p9_trajectory_eval import CONVERSATION,PROFILES,corpus
from tools.naturalness.zh_p9_trajectory_voice import *
from tools.naturalness.zh_p9_trajectory_index import ROOT
from tools.naturalness.zh_p9_trajectory import render
from tools.naturalness.zh_p9_trajectory_match import interp,BAND,mel_dct_to_log_env
import time
def inspect(name,cont):
 v=cont[:,0]>55
 n=len(cont)
 y=cont[cont[:,1]>np.percentile(cont[:,1],95)-22.]
 z=y[y[:,0]>55];f=z[:,0]
 mf=np.median(f)
 v=v&(cont[:,1]>np.percentile(y[:,1],85)-20.)
 ok=np.flatnonzero(v)
 env=mel_dct_to_log_env(cont[:,8:]) if cont.shape[1]<89 else cont[:,8:]
 sh=shape(interp(env[ok],FREQ,BAND))/DB
 mu=sh.mean(0);sd=sh.std(0)
 diff=[]
 for dt in [1,4,9,17]:
  ids=np.flatnonzero(np.diff(ok,n=1)==1) if dt==1 else np.flatnonzero(ok[dt:]-ok[:-dt]==dt)
  diff.append(np.mean(np.std(sh[ids]-sh[ids+dt],axis=0)))
 pp=12*np.log2(f/mf)
 tilts=[]
 for a,b in ((60,200),(200,450),(450,1200),(1200,2200),(2200,3500),(3500,6800),(6800,9600)):
  mask=(BAND>a)&(BAND<b)
  tilts.append(np.mean(mu[mask]))
 def r(x):return ','.join(str(round(float(c),1)) for c in x)
 print(name,'hz',r([mf,pp.std()]),'lvl',r([z[:,1].std(),z[:,2].mean()*100,z[:,4].mean()*100]),'v',round(v.mean(),2),'delta',r(diff+[sd.mean()]),'tilt',r(tilts))
def stack(C):return np.vstack([np.column_stack([c.f0_hz,rms_db(c.log_env),c.bap,c.log_env]) for c in C])
def make():
 v=Voice()
 for sp in ('ssb0005','welt','ssb0073','sparkle'):
  e=Enrollment.read(next(PROFILES.glob(sp+'*.npz')))
  m=MandarinVoice(v,e)
  u=[controls(v,t,m.settings,cadence=m.cadence) for t in CONVERSATION[:8]]
  inspect(sp,e.frames)
  inspect('source',stack(q.control for q in u))
  inspect('high',stack(m.convert(q) for q in u))
  m.art=Articulation(formants=.72,sonorants=1,protect=.65,contrast=.79,tone=.85,phase=.64,breath=.026)
  inspect('guard',stack(m.convert(q) for q in u))
if __name__=="__main__":make()
