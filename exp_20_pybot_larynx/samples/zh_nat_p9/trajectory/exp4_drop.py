from exp4_choose import *
import soundfile as sf
v=Voice()
for sp in ['welt','ssb0073','sparkle','ssb0005']:
 m=MandarinVoice(v,Enrollment.read(next(PROFILES.glob(sp+'*.npz'))))
 m.art=BASE
 for j,t in enumerate(CONVERSATION):
  a,sr=sf.read(EVALUATION/'conversation'/sp/'cm_control'/f'talk_{j+1:02d}.wav')
  a=a.reshape(-1,120)
  db=10*np.log10(np.mean(a*a,1)+1.e-12)
  loc=np.flatnonzero((db[:-2]>-28.)&((db[:-2]-db[1:-1]>18.)|(db[:-2]-db[2:]>24.)))
  if not loc.size:continue
  u=controls(v,t,m.settings,cadence=m.cadence);c=m.convert(u)
  for i in loc:
   k=next((k for k,(l,b,r) in enumerate(u.spans) if l<=i<r),-1)
   if k>=0:
    w=u.units[k];s=u.spans[k]
    prog=[i-c for c in s]
   else:w={'hanzi':'_'};prog=[-1]*3
   env=rms_db(c.log_env)
   ids=slice(max(0,i-3),i+6)
   print(sp,j+1,w['hanzi'],*prog,'wave',db[ids].round().astype(int),'env',env[ids].round().astype(int),'f',c.f0_hz[ids].round().astype(int))
