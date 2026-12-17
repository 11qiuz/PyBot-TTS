"""Inspect joins and phrase pitch at known Mandarin boundaries without any ASR."""
from exp5_style import *
from exp5 import _DEFAULT,_neighbors,_F_END
from exp5_track import fc
from scipy.fft import dct
from scipy.ndimage import uniform_filter1d,minimum_filter1d
from concurrent.futures import ProcessPoolExecutor
from collections import defaultdict
from scipy.stats import wasserstein_distance as wd
import importlib

def input_info(u):
    x=u.control
    v=x.voiced
    f=x.f0_hz
    db=rms_db(x.log_env)
    spectra=shape(interp(x.log_env,FREQ,BAND))
    mel=gf(spectra,.76,axis=1)/DB
    pitch=np.interp(np.arange(len(v)),np.flatnonzero(v),12*np.log2(f[v]/np.median(f[v])))
    return db,mel,pitch,v

def measure(u,out=None):
    L=out if out is not None else defaultdict(list)
    db,mel,st,v=input_info(u)
    db=np.maximum(-53.,db)
    scaled=gf(db,1.93)
    active=(db>-36.)
    mark=np.array([s+(r-s)//2 for l,s,r in u.spans])
    vuv=v.astype(float)
    legible=active&v
    join=np.zeros(len(v),dtype=bool)
    in_v=np.zeros(len(v),dtype=bool)
    inner=np.zeros(len(v),dtype=bool)
    core=np.zeros(len(v),dtype=bool)
    edges=np.zeros(len(v),dtype=bool)
    centres=np.zeros(len(v),dtype=bool)
    arr=np.arange(len(v))
    delta=lambda x,d:np.roll(x,-(d//2),0)-np.roll(x,d-(d//2),0)
    pcurve=fc(u)
    q=gf(st,1.4)
    height=np.percentile(db,92)
    prev=None
    for i,(l,s,r) in enumerate(u.spans):
        w=u.units[i]
        lead=not i or u.units[i-1]['pause_after_ms']>=35
        end=i+1==len(u.units) or w['pause_after_ms']>=35
        in_v[s:r]=True
        a=s+int((r-s)*.22)
        b=s+int((r-s)*.82)
        core[a:b]=True
        centres[(s+r)//2]=True
        if not lead and (l-u.spans[i-1][2])<=2:
            prev=u.spans[i-1]
            inner[l]=True
            edges[max(l-4,prev[1]):min(l+5,r)]=True
            if v[l] and v[l-1]:join[l]=True
            L['consecutive_voiced'].append(v[l] and v[l-1])
            L['peak_diff'].append(scaled[l:r].max()-scaled[prev[0]:prev[-1]].max())
            L['valley'].append(min(scaled[l:r].max(),scaled[prev[0]:prev[-1]].max())-np.min(scaled[(prev[1]+prev[-1])//2:(s+r)//2+1]))
            L['step'].append(pcurve[i].mean()-pcurve[i-1].mean())
            L['cross'].append(pcurve[i,0]-pcurve[i-1,-1])
        if len(pcurve[i]) and (w['tone'] in (1,2,3,4,5)):
            L['T'+str(w['tone'])].extend([pcurve[i,-1]-pcurve[i,1]])
        L['syl_dur'].append(r-l)
        L['syl_range'].append(np.ptp(st[s:r]))
        L['syl_voice'].append(v[s:r].mean())
        L['syl_strength'].append(scaled[l:r].max()-height)
        L['syl_gesture'].append(np.ptp(st[s:r])/(r-s))
        if not end:L['inside'].append(r-l)
        else:L['phrase_final'].append(r-l)
    L['syll_rate'].append(len(u.units)*200./(u.spans[-1][-1]-u.spans[0][0]))
    # Inspection at visible joins, moving from full boundaries to rime interiors.
    for distance in [1,4,8]:
        dp=np.abs(delta(st,distance))
        dg=np.abs(delta(db,distance))
        dm=np.sqrt(np.mean(delta(mel,distance)**2,axis=1))
        keep=minimum_filter1d(legible.astype(int),distance+1).astype(bool)
        for tag,where in [('edge',edges),('center',core),('inner',in_v),('join',inner)]:
            use=keep & where
            key=tag+'_'+str(distance)
            L[key+'_pitch'].extend(dp[use])
            L[key+'_energy'].extend(dg[use])
            L[key+'_mel'].extend(dm[use])
            L[key+'_vuv'].extend(np.abs(delta(vuv,distance))[where])
    for distance in (1,4,8):
        dx=delta(mel,distance)
        speed=np.sqrt(np.mean(dx**2,1))
        dx=dx/np.maximum(speed,.25)[:,None]
        theta=np.mean(dx*np.roll(dx,distance,0),1)
        keep=minimum_filter1d(legible.astype(int),2*distance+1).astype(bool)
        for tag,where in [('edge',edges),('center',core),('inner',in_v)]:
            L[tag+'_'+str(distance)+'_direction'].extend(theta[keep&where])
    L['correlation'].append(float(np.corrcoef(q[legible],db[legible])[0,1]))
    L['spread'].append(np.std(st[legible]))
    L['spread_all'].append(np.percentile(st[legible],95)-np.percentile(st[legible],5))
    L['loud'].append(np.ptp(db[legible]))
    return L

def runone(i,v,g,h):
    uid,txt=names()[i]
    a=real(uid)
    raw=controls(v,txt,_DEFAULT)
    first=build(g,txt,trials()['dp'])
    current=generate(g,h,txt,recipes()['wide'])
    return dict(c0=a,raw=raw,first=first,wide=current)
def eval_batch(nameset,func='exp5_bound'):
    v=Voice();g=Graph(v);h=Phrase(v)
    L=defaultdict(lambda:defaultdict(list))
    fn=importlib.import_module(func).runone
    for i in nameset:
        for name,u in fn(i,v,g,h).items():
            measure(u,L[name])
    return {k:dict(w) for k,w in L.items()}
def stats(pack):
    fmt='syll_rate spread spread_all correlation inside phrase_final step cross T1 T2 T3 T4 T5 peak_diff syll_dur syl_range syl_strength syl_voice valley consecutive_voiced'.split()
    for name in ['edge','center']:
        fmt.extend(name+'_'+str(d)+'_'+k for k in ('mel','energy','pitch','direction','vuv') for d in (1,4,8) if not(name=='center' and k=='vuv'))
    print(' '.join(pack.keys()))
    for k in fmt:
        line=[]
        for label,d in pack.items():
            if k not in d:continue
            x=np.array(d[k]).astype(float)
            if not len(x):continue
            mean=x.mean()
            line.append('%5.2f±%4.2f(%4.2f)'%(mean,x.std(),np.percentile(x,90)))
        if line:print(f'{k:>21}: '+' | '.join(line),flush=True)
def panel(tag,fn='exp5_bound',n=60,workers=4):
    L=defaultdict(lambda:defaultdict(list))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks=[pool.submit(eval_batch,ids,fn) for ids in np.array_split(np.arange(n),workers)]
        for job in tasks:
            for k,d in job.result().items():
                for key,x in d.items():L[k][key].extend(x)
    np.savez_compressed(AREA/(tag+'.npz'),**{k+'_'+name:arr for k,M in L.items() for name,arr in M.items()})
    stats(L)
if __name__=='__main__':
    panel(sys.argv[1] if len(sys.argv)>1 else 'trial',sys.argv[2] if len(sys.argv)>2 else 'exp5_bound',int(sys.argv[3]) if len(sys.argv)>3 else 60)
