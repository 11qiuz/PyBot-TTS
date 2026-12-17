from exp4_style import *
from exp4 import _write_pcm24
from scipy.ndimage import maximum_filter1d
def tail(c,fall=6.4,pre=1.,max_db=8.,taper=.9,ap=.22,base=.0):
    c=c.copy();vd=c.voiced;db=rms_db(c.log_env)
    # Smooth only the voiced part of a declining run. Do not weaken bursts.
    trans=np.r_[vd[:-1]&~vd[1:],False]
    exposure=np.zeros(len(db));bound=db.copy()
    for lag in range(1,6):
        # The 5 ms grid is centered at the block origin.
        ahead=np.maximum(db[lag:],-47.)+fall*lag
        bound[:-lag]=np.minimum(bound[:-lag],ahead)
    for lag,w in enumerate([1.,.75,.41,.14]):
        exposure[:len(db)-lag]=np.maximum(exposure[:len(db)-lag],trans[lag:]*w)
    offset=pre*(bound-db)-taper*exposure*np.clip(-(db+22.)/6.,0.,1.)
    adj=np.maximum(offset,-max_db)
    adj=np.minimum(adj,0.)
    c.log_env[vd]+=DB*adj[vd,None]
    air=ap*exposure+base*np.clip((122.-c.f0_hz)/34.,0.,1.)
    c.bap[vd,:3]=np.clip(c.bap[vd,:3]+air[vd,None]*[1.,.72,.4],.005,.77)
    return c
def profile_gaps(y):
 d=20.*np.log10(np.std(y)+1.e-12)
 y=y*.1/(10**(d/20.))
 x=y.reshape(-1,120)
 db=10*np.log10(1.e-12+np.mean(x*x,1))
 vals=[]
 for n,q in ((1,18),(2,24)):
    a=db[:-n]-db[n:]
    mask=db[:-n]>-28.
    vals.extend((np.sum(mask&(a>q)),np.sum(mask&(a>q-4))))
 return np.r_[vals,np.max(abs(y)),(db>-28.).mean(),np.std(db[db>-42.])]
def run(sp):
 v=Voice();e=Enrollment.read(next(PROFILES.glob(sp+'*.npz')))
 m=MandarinVoice(v,e)
 h=init(v,e,m)
 m.art=BASE
 variants={'base':None,'fall':{},'gentle':dict(fall=7.,pre=.68,taper=.6,ap=.14),
          'stable':dict(fall=5.5,taper=1.9,ap=.20,base=.045),
          'mild':dict(fall=6.2,pre=.74,taper=2.3,ap=.1,base=.06),
          'strong':dict(fall=4.25,pre=1.05,taper=2.5,ap=.17,max_db=10.,base=.055)}
 stats={k:[] for k in variants}
 for name in ('conversation','dev10'):
  for i,(uid,t) in enumerate(corpus(name)):
    u=controls(v,t,m.settings,cadence=m.cadence)
    c=m.convert(u);tune(c,m,u,h,pitch=1.,level=0.,body=0.)
    for k,opt in variants.items():
        out=tail(c,**opt) if opt else c
        y=synthesize_larynx_v2(out,seed=STUDIO_SEED+i,coherent_phasor=m.phasor,uv_level_boost_db=.35,coh_mix=BASE.phase)
        stats[k].append(profile_gaps(y))
        if uid in ('talk_05','talk_09','SSB02730289'):
            _write_pcm24(ROOT/'tails'/sp/k/(uid+'.wav'),y)
 print(sp,{k:np.sum(w,0)[::2][:2].astype(int).tolist() for k,w in stats.items()},flush=True)
 return stats
if __name__=='__main__':
 with ProcessPoolExecutor(max_workers=2) as pool:
    out=list(pool.map(run,['ssb0073','welt','ssb0005','sparkle']))
 for key in out[0]:
    a=np.vstack([d[key] for d in out]);print(key,np.sum(a[:,:4],axis=0),np.mean(a[:,4:],axis=0).round(3))
