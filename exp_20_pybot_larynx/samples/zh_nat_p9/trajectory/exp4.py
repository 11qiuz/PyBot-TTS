from probe2 import *
from tools.naturalness.zh_p9_trajectory_eval import EVALUATION,STUDIO_SEED,SR,_write_pcm24
from tools.naturalness.zh_p9_phase2c_eval import _speakers
from tools.naturalness.zh_p9_trajectory_eval import score as formal_score
from concurrent.futures import ProcessPoolExecutor,ThreadPoolExecutor
import importlib,sys,json
from pathlib import Path
from tools.naturalness.zh_p9_trajectory_voice import _masks,_accent
from tools.naturalness.zh_p9_trajectory_match import _indices
from dataclasses import replace
from scipy.ndimage import gaussian_filter1d

def batch(arg):
 sp,script,arms,names=arg
 mod=importlib.import_module(script)
 v=Voice()
 e=Enrollment.read(next(PROFILES.glob(sp+'*.npz')))
 m=MandarinVoice(v,e)
 params=mod.init(v,e,m)
 for name in names:
  tlist=corpus(name)
  paths={arm:EVALUATION/name/sp/arm for arm in arms}
  for f in paths.values():f.mkdir(exist_ok=True,parents=True)
  markup={}
  for i,(uid,txt) in enumerate(tlist):
   moc=controls(v,txt,m.settings,cadence=m.cadence)
   pre={}
   for arm in arms:
    mark=time.perf_counter()
    ctrl,opts=mod.resolve(arm,m,moc,params,pre,txt)
    wav=synthesize_larynx_v2(ctrl,seed=STUDIO_SEED+i,coherent_phasor=m.phasor,uv_level_boost_db=.35,**opts)
    markup.setdefault(arm,[]).append((time.perf_counter()-mark,len(wav)/SR))
    _write_pcm24(paths[arm]/(uid+'.wav'),wav)
  print(sp,name,'RTF excl. planning', {a:round(np.sum(vals,0)[0]/np.sum(vals,0)[1],3) for a,vals in markup.items()},flush=True)

def go(script,arms,names=('dev10','conversation'),workers=3,keys=None,mode='both'):
 speakers=_speakers('dev')
 if keys:speakers={k:speakers[k] for k in keys}
 if mode!='score':
  jobs=[(s,script,arms,names) for s in speakers]
  if workers>1:
   with ProcessPoolExecutor(max_workers=workers) as pool:list(pool.map(batch,jobs))
  else:
   for b in jobs:batch(b)
 if mode!='render':
  for name in names:
   formal_score(speakers,name,arms,'dev')

def duplicate(c):
 return replace(c,**{k:v.copy() for k,v in vars(c).items() if isinstance(v,np.ndarray)})
if __name__=='__main__':
 script=sys.argv[1]
 module=importlib.import_module(script)
 options=getattr(module,'options',{})
 if len(sys.argv)>2:options['mode']=sys.argv[2]
 if len(sys.argv)>3:options['names']=sys.argv[3].split(',')
 go(script,module.arms,**options)
