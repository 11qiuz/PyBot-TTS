from exp4 import *
from scipy.signal import find_peaks
import soundfile as sf
from tools.naturalness.zh_p9_trajectory_match import _indices
from scipy.ndimage import gaussian_filter1d as gf

def landmarks(x):
    f=x[:,0];level=x[:,1]
    v=f>50
    hz=np.median(f[v])
    st=np.interp(np.arange(len(x)),np.flatnonzero(v),12*np.log2(f[v]/hz))
    intensity=np.percentile(level,92)
    t=gf(np.maximum(level-intensity,-34.),3.6)
    p,meta=find_peaks(t,distance=20,prominence=3.4,height=-18.)
    rows=[]
    for i,c in enumerate(p):
        if t[c]<-14:continue
        start=max(c-30,p[i-1]+3 if i else 0)
        end=min(c+31,p[i+1]-2 if i+1<len(p) else len(t))
        left=start+int(np.argmin(t[start:c]))
        right=c+int(np.argmin(t[c:end]))
        iv=np.flatnonzero(v[left:right]&(level[left:right]>intensity-22.))+left
        if len(iv)<9:continue
        js=np.round(np.linspace(iv[0],iv[-1],12)).astype(int)
        onset=t[c]-t[left]
        offset=t[c]-t[right]
        attack=(c-left)/max(right-left,1)
        rel=st[js]
        if np.ptp(rel)>16:continue
        rows.append(dict(i=i,idx=int(c),start=left,end=right,voiced=len(iv),n=right-left,
                         f=rel,env=t[js],on=onset,off=offset,attack=attack,level=t[c],
                         before=c-p[i-1] if i else 180,after=(p[i+1]-c if i+1<len(p) else 180),
                         bap=x[iv,2:].mean(0)))
    return rows
def report(rows):
 f=np.array([r['f'] for r in rows])
 p=np.array([r['env'] for r in rows])
 e=np.array([r['level'] for r in rows])
 attack=np.array([r['attack'] for r in rows])
 n=np.array([r['n'] for r in rows])
 print('n',len(rows),'dur',np.percentile(n,[15,50,85]).round(1),'attack',np.percentile(attack,[16,50,84]).round(2),
      'db',np.percentile(e,[16,50,84]).round(1),'pitch',np.percentile(f,[16,50,84]).round(1),
      'Δf',np.percentile(f.std(1),[20,50,80]).round(1),'f/db',round(np.corrcoef(f.mean(1),e)[0,1],2))
def frame(c):
 return np.column_stack([c.f0_hz,rms_db(c.log_env),c.bap])
ts=['我的手机好像落在车上了。你能不能帮我打个电话，看看有没有人接？',
'门铃响了。我走到门口，先从猫眼里看了一眼。站在外面的，是一个好久没见的朋友。',
'我想啊，要是今天能早点下班，就去河边走一走，顺便买两块刚出炉的面包。',
'等一下，你刚刚是不是说，今天下午的会取消了？那可太好了，终于能早点儿回家了！']
def group(m,v,sp):
 for i,t in enumerate(ts):
  u=controls(v,t,m.settings,cadence=m.cadence);c=m.convert(u)
  y=synthesize_larynx_v2(c,seed=2026,coherent_phasor=m.phasor,coh_mix=m.art.phase,uv_level_boost_db=.35)
  sf.write(ROOT/'story'/(sp+f'_{i}.wav'),(.097/np.std(y)*y).clip(-.97,.97),SR)
  if i==0:print('  '.join(w['hanzi']+w['pinyin']+('_'+str(round(w['pause_after_ms'])) if w['pause_after_ms']>=35 else '') for w in u.units))
if __name__=='__main__':
 v=Voice()
 (ROOT/'story').mkdir(exist_ok=True)
 for sp in ['welt','ssb0073','ssb0005','sparkle']:
    e=Enrollment.read(next(PROFILES.glob(sp+'*.npz')))
    m=MandarinVoice(v,e)
    print(sp,m.pitch_hz,m.cadence,'excursion',m.excursion,flush=True)
    report(landmarks(e.frames))
    ref=[]
    for t in CONVERSATION[:11]:
        u=controls(v,t,m.settings,cadence=m.cadence)
        ref.append(frame(m.convert(u)))
    report(landmarks(np.vstack(ref)))
    group(m,v,sp)
