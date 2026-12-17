"""DEV only: compare characteristic time scales and correlations on original controls."""
from exp15_flow import *
from exp4_survey import real
from exp10 import _write_pcm24
from scipy.signal import find_peaks
from exp5_diag import parallel,borrow
from exp6 import clip
ROOT16=ROOT/'explore16'
ROOT16.mkdir(exist_ok=True)
def save16(name,c,m,i=0):
    y=waveform(c,m,i)
    assert np.isfinite(y).all()
    _write_pcm24(ROOT16/(name+'.wav'),y)
def prop(U,name=None):
    c=U.control
    v=c.voiced
    f=c.f0_hz
    db=rms_db(c.log_env)
    loud=np.percentile(db,92.)
    active=v&(db>loud-25.)
    ix=np.flatnonzero(active)
    hz=np.median(f[ix])
    st=continuous(active,f)-12*np.log2(hz)
    st=st.clip(-16.,16.)
    X=shape(interp(c.log_env,FREQ,BAND))
    X=gf(X,1.51,axis=1)/DB
    x=X[:,9:71]
    low=sample(level(c.log_env),f[:,None]*np.arange(1,5)[None,:])/DB
    h12=low[:,0]-low[:,1]
    ca=c.bap
    aperiodic=ca[:,:4].mean(1)
    tilt=low[:,0]-np.max(X[:,36:56],1)
    stdev={};rows=defaultdict(list)
    def put(k,y):rows[k].extend(np.asarray(y).reshape(-1).tolist())
    lev=db-loud
    sil=lev<-28
    vgood=v&(lev>-14)
    for rep,m in [('voiced',active),('rest',~v),('silent',sil),('loud',lev>-10)]:
        put(rep+'_span',np.diff(np.flatnonzero(np.diff(np.r_[False,m,False])).reshape(-1,2),axis=1))
    put('st',st[vgood]);put('h12',h12[vgood]);put('level',lev[active]);put('voicing',v[lev>-12])
    put('peak',lev[vgood]);put('ap',aperiodic[vgood])
    put('drop',ca[vgood,0])
    for k in [1,3,9]:
        ok=minimum_filter1d(active,2*k+1,mode='constant')
        xx=np.flatnonzero(ok&vgood)
        for tag,data in [('F',st),('D',db),('A',aperiodic),('H',h12),('T',tilt)]:
            vel=data[xx+k]-data[xx-k]
            ac=data[xx+k]+data[xx-k]-2.*data[xx]
            put(f'{tag}{k}',abs(vel));put(f'{tag}{k}a',abs(ac))
        speed=np.sqrt(np.mean((x[xx+k]-x[xx-k])**2,axis=1))
        change=np.sqrt(np.mean((x[xx+k]+x[xx-k]-2*x[xx])**2,axis=1))
        put('S'+str(k),speed);put('S'+str(k)+'a',change)
        for tag,data in [('F',st),('D',db),('H',h12)]:
            def diff(z):return z[xx+k]-z[xx-k]
            for lab,B in [('S',speed),('D',abs(diff(db))),('H',abs(diff(h12))),('A',abs(diff(aperiodic)))]:
                if tag==lab:continue
                if len(B)>10:
                    y=abs(diff(data))
                    if min(y.std(),B.std())>.001:put('corr_'+tag+lab+str(k),np.corrcoef(B,y)[0,1])
    if U.spans:
        yp=[]
        centers=[]
        for j,((l,s,r),w) in enumerate(zip(U.spans,U.units)):
            if s>=r or r>len(v) or len(db[s:r])<3:continue
            ix=np.flatnonzero(active[s:r])+s
            name='t'+str(w['tone'])
            final=w['pause_after_ms']>=35 or j+1==len(U.spans)
            first=j==0 or U.units[j-1]['pause_after_ms']>=35
            g='end' if final else 'start' if first else 'mid'
            peak=s+np.argmax(db[s:r])
            put(g+'_dur',r-l);put(g+'_onset',s-l);put(g+'_rime',r-s)
            put(g+'_db',lev[peak]);put(g+'_drop',np.max(db[s:r])-np.median(db[s:r]))
            put(g+'_attack',db[peak]-db[s]);put(g+'_release',db[peak]-db[r-1])
            put(g+'_voiced',v[s:r].mean());put(g+'_place',(peak-s+.5)/(r-s))
            if len(ix)>=5:
                t=st[ix];Z=lev[ix];clk=np.linspace(.0,1.,len(t))
                p=np.interp([.05,.25,.50,.75,.95],clk,t)
                put(name+'_change',p[-1]-p[0]);put(name+'_range',np.ptp(t));put(name+'_place',t.mean())
                put(g+'_change',p[-1]-p[0]);put(g+'_range',np.ptp(t));put(g+'_place_f',t.mean())
                put(g+'_ap',aperiodic[ix]);put(g+'_v_level',Z)
                if len(ix)>9:
                    if t.std()>.05 and Z.std()>.13:put('corr_fd',np.corrcoef(t,Z)[0,1])
                    put('rhythm_p',np.argmax(Z)/len(t)-np.argmin(t)/len(t))
                if yp and not first:
                    put('step_F',abs(yp[-1][0]-t.mean()));put('step_D',abs(yp[-1][1]-Z.max()))
                    put('step_dur',abs(yp[-1][2]-(r-l)));put('step_lev',abs(yp[-1][3]-Z.mean()))
                yp.append((t.mean(),Z.max(),r-l,Z.mean()))
            if j and not first:
                a,b,end=U.spans[j-1]
                if end==l:
                    msk=slice(max(l-2,0),min(s+2,r))
                    gap=min(np.percentile(db[b:end],88),np.percentile(db[s:r],88))-np.min(db[msk])
                    kind0='open' if w['onset'] in ('','l','m','n','r') else 'shut'
                    put(kind0+'_gap',gap)
                    put(kind0+'_steps',np.sum(v[msk]))
                    put('step_'+kind0,abs(db[end-1]-db[l]))
    return rows
def merge(Q):
    rows=defaultdict(list)
    for q in Q:
        for k,x in q.items():rows[k].extend(x)
    R={}
    for k,x in rows.items():
        x=np.asarray(x,dtype=np.float64)
        if len(x)>0:R[k]=[round(float(a),4) for a in [np.mean(x),np.std(x),*np.percentile(x,[10,50,90])]]
    return R

def batch16(ix):
    p=Planner.load()
    voice=p.voice
    res=defaultdict(list)
    for j in range(ix,60,3):
        uid,text=dev_texts()[j]
        a=real(uid);b=p.prepare(text)
        v=relieve(b.control.copy(),b,p.arcs)
        h=measured_hz(p,b,1.)
        org=b.control.copy();org.f0_hz[org.voiced]=h[org.voiced]
        for name,u in [('real',a),('art',b),('p9',replace(b,control=v)),('raw',replace(b,control=org))]:
            res[name].append(prop(u))
        if j in (0,1,7,22,50,40,55,46) and not (ROOT16/f'bz_real_{j}.wav').is_file():
            for name,u in [('real',a),('art',b),('p9',replace(b,control=v)),('raw',replace(b,control=org))]:
                save16(f'bz_{name}_{j}',clip(u.control,u),voice,j)
            if len(a.units)!=len(b.units):continue
            source=parallel(b,a,clock=True)
            changes=[('art0',source),('newF',borrow(a.control,source,'f')),('newL',borrow(a.control,source,'l')),
                ('fixF',borrow(source,a.control,'f')),('fixL',borrow(source,a.control,'l')),('fixFL',borrow(source,a.control,'fl'))]
            for tag,w in changes:save16(f'bz_{tag}_{j}',clip(w,a),voice,j)
        print(j,flush=True)
    return dict(res)
def test16():
    d=defaultdict(list)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for s in pool.map(batch16,[0,1,2]):
            for key,t in s.items():d[key].extend(t)
    info={k:merge(q) for k,q in d.items()}
    (ROOT16/'comparison.json').write_text(json.dumps(info,indent=1),'utf8')
if __name__=='__main__':test16()
