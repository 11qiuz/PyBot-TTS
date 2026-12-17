from exp4 import *
from tools.naturalness.zh_p9_trajectory_voice import _DEFAULT
from tools.naturalness.zh_p9_trajectory import plan,_neighbors
from tools.naturalness.zh_p9_trajectory_index import unpack,pack
from tools.naturalness.zh_p9_trajectory_bank import extract,AUDIO
from exp_20_pybot_larynx.acoustics.knowledge import get_splits, load_v15_index_cached
from scipy.ndimage import gaussian_filter1d as gf
from scipy.signal import find_peaks
from collections import defaultdict

def raw_job(uid):
 assert uid in get_splits()[1]
 p=ROOT/'dz_controls'/(uid+'.npy')
 if not p.is_file():np.save(p,pack(extract(AUDIO/(uid+'.wav'))))
def real(uid):
    from tools.naturalness.zh_p9_trajectory import Utterance,decode
    index=load_v15_index_cached();meta=index['train_utt_metas'][uid]
    by=index['by_utt_syl']
    row=[index['tokens'][by[(uid,i)]] for i in range(meta['n_syllables']) if (uid,i) in by]
    spans=[(q.start_fr,q.start_fr+q.split_fr,q.end_fr) for q in row]
    units=[dict(hanzi=q.hanzi,onset=q.onset,final=q.final,tone=q.tone,pause_after_ms=q.pause_after_ms,prosodic_break=q.prosodic_break) for q in row]
    x=unpack(np.load(ROOT/'dz_controls'/(uid+'.npy'))).astype(float)
    return Utterance(units,None,spans,decode(x))

def measure(c,spans,units,record,scale=1.):
    L=record
    v=c.voiced.copy()
    lvl=rms_db(c.log_env)
    total=len(lvl)
    if spans:
        sel=slice(spans[0][0],spans[-1][2])
    else:sel=slice(0,len(v))
    pct=np.percentile(lvl[sel],88)
    valid=(lvl>pct-27.)
    strong=(lvl>pct-13.)
    live=v&valid
    base=12.*np.log2(c.f0_hz[live])
    st=np.interp(np.arange(len(v)),np.flatnonzero(live),base-np.median(base))
    lvl=lvl-pct
    L['stdev'].append(base.std())
    L['levdev'].append(lvl[strong].std())
    def durations(mask):
        return np.diff(np.flatnonzero(np.diff(np.r_[False,mask,False])) .reshape(-1,2)).ravel()
    L['voiced'].append(v[sel].mean())
    L['active'].append(valid[sel].mean())
    L['voiced_length'].extend(durations(v[sel]))
    L['uv_length'].extend(durations(~v[sel]))
    L['f_max'].append(np.percentile(st[live],97.))
    L['f_min'].append(np.percentile(st[live],3.))
    t=gf(np.maximum(lvl,-35.),3.4)
    p,metrics=find_peaks(t,distance=19,height=-16.,prominence=3.4)
    L['peakgap'].extend(np.diff(p))
    L['prominence'].extend(metrics['prominences'])
    spectral=shape(interp(c.log_env,FREQ,BAND))
    spectral=gf(spectral,.78,axis=1)
    pitch_sd=np.std(st[live])
    for k in (1,4,10,20):
        ok=(live[k:]&live[:-k])
        L['Δst'+str(k)].extend(abs(st[k:]-st[:-k])[ok])
        L['Δdb'+str(k)].extend(abs(lvl[k:]-lvl[:-k])[ok])
        L['Δsp'+str(k)].extend(np.sqrt(np.mean(np.square(spectral[k:]-spectral[:-k]),1))[ok]/DB)
    L['ap1'].extend(c.bap[live,0]);L['ap3'].extend(c.bap[live,2])
    for i,(a,s,b) in enumerate(spans):
        u=units[i]
        tail=i+1==len(units) or u['pause_after_ms']>=35
        if not tail:
            k=spans[i+1][0]
            if v[b-1] and v[k]:
                L['join_dump'].append(abs(lvl[k]-lvl[b-1]))
                L['join_change'].append(np.sqrt(((spectral[k]-spectral[b-1])**2).mean())/DB)
                L['join_vel'].append(abs(st[k+2]-st[b-3]))
                L['join_outer'].append(abs(st[k+8]-st[max(0,b-8)]))
            L['join_voiced'].append(v[b-1]*v[k])
            L['join_muted'].append(max(lvl[b-1],lvl[k])<-19)
        elif i+1<len(units):
            L['pauses'].append(spans[i+1][0]-b)
        typ='final' if tail else 'plain'
        L['dur_'+typ].append(b-a)
        L['rime_'+typ].append(b-s)
        L['peak_'+typ].append(lvl[a:b].max())
        L['strength_'+typ].append(np.percentile(lvl[a:b],75))
        L['vow_main'].append(v[s:b].mean())
        L['weakvowel'].append((lvl[a:b].max()<-11.)|(v[s:b].sum()<7.))
        xs=np.flatnonzero(live[s:b])+s
        if len(xs)>=5:
            q=st[xs]
            L[f't{u["tone"]}'].append(np.interp(np.linspace(.08,.92,5),np.linspace(0,1,len(q)),q))
            L['pitchmean'].append(q.mean())
            L['pitchrange'].append(q.max()-q.min())
        if u['onset']:
            L['onsets'].append(s-a)
    if len(spans):
        L['peaks/syll'].append(len(p)/len(spans))
        L['syl/s'].append(200.*len(spans)/(spans[-1][2]-spans[0][0]))
def series(store,fmt='all'):
    names=list(store)
    print('columns',names)
    for k in store[names[0]]:
        if fmt!='all' and k not in fmt:continue
        vals=[]
        for name in names:
            ar=np.array(store[name][k],dtype=float)
            if not len(ar):
                vals.append('N/A');continue
            if ar.ndim==2:
                vals.append(' '.join(map(str,ar.mean(0).round(1))));continue
            vals.append('%5.2f±%5.2f (%5.2f)'%(ar.mean(),ar.std(),np.quantile(ar,.90)))
        print('%13s  '%k+' | '.join(vals))
def names():
    return json.loads((ROOT/'dz60.json').read_text(encoding='utf8'))
if __name__=='__main__':
    dz=names()
    folder=ROOT/'dz_controls';folder.mkdir(exist_ok=True)
    if len(list(folder.glob('*.npy')))<len(dz):
        with ProcessPoolExecutor(max_workers=6) as pool:list(pool.map(raw_job,[uid for uid,t in dz]))
    v=Voice()
    cfg=_DEFAULT
    ind=defaultdict(lambda: defaultdict(list))
    for uid,txt in dz:
        for label,u in [('real',real(uid)),('base',controls(v,txt)),('new',controls(v,txt,cfg,cadence=Cadence(1.,1.)))]:
            measure(u.control,u.spans,u.units,ind[label])
            if u.path is not None:
                ind[label]['adjacent'].extend(_neighbors(v.tokens[u.path[:-1]],v.tokens[u.path[1:]]))
    series(ind,list(ind['real'])[24:]+['adjacent'])
    for key in ind: print(key, np.mean(ind[key].get('adjacent',[0.])))
