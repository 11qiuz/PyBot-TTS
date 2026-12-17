"""Development experiment. Preserve one native controller for a full
syllabic effort, including non-modal intervals, rather than forcing a
smooth tone on every frame. Text and labels are from TRAIN only."""
from exp16 import *
from exp10 import _write_pcm24
from tools.naturalness.zh_p9_clone import arcs,accents,motion
from tools.naturalness.zh_p9_clone.predictors import (Predictors,PITCH,VOICING,EFFORT,N_ON,N_VO,RIME,ONSET,LEVEL,uninterrupted)
from tools.naturalness.zh_p9_clone.features import groups,kind
from tools.naturalness.zh_p9_clone.articulation import articulate
from scipy.ndimage import median_filter
ROOT17=ROOT/'explore17'
ROOT17.mkdir(exist_ok=True)
def save17(name,c,m,i=0):
    y=waveform(c,m,i)
    assert np.isfinite(y).all()
    _write_pcm24(ROOT17/(name+'.wav'),y)

@dataclass(frozen=True)
class Config:
    jump:float=1.6
    join:float=1.03
    anchor:float=.31
    penalty:float=.15
    release:float=1.
    locale:float=1.
    rate:float=.95
    h:float=.86
    reg:float=.60
    emphasis:float=.83
    span:float=1.
    tone:float=.93
    voicing:float=.88
    mix:float=.81
    energy:float=.86
    shifts:float=.79
    restore:float=.0
    beam:int=128
    tail:float=1.
    dynamic:float=.98
    level:float=.92
    aperture:float=.87
    length:float=.64
    seeds:int=2026

class Events:
    def __init__(self,p):
        self.p=p
        a=self.a=p.arcs
        v=self.v=p.voice
        t=v.tokens
        self.x=a.features
        self.choices={k:np.flatnonzero(t['tone']==k) for k in range(1,6)}
        j=t['start']+t['split'];r=t['end']
        off=np.arange(24)/23.
        sel=j[:,None]+np.rint((r-j-1)[:,None]*off[None,:]).astype('i')
        obs=v.frames[sel.ravel()].reshape(len(t),-1)
        f=obs['pitch'].astype(float)
        db=obs['level'].astype(float)
        usable=(f>60.)&(db>-43.)
        self.reg=a.ratio
        self.start_voice=usable[:,0];self.end_voice=usable[:,-1]
        self.begin=db[:,0]-t['db']
        self.end=db[:,-1]-t['db']
        self.rel=usable.mean(1)
        self.voice=usable[:,3:16].mean(1)
        self.last=usable[:,-6:].mean(1)
        self.power=np.ptp(db.clip(-32.,-10.),axis=1)
        self.f0=a.F
        self.total=len(t)
        self.tail=t['last']|(t['pause']>=35)
        self.link=np.r_[uninterrupted(t),False]
        self.bad=np.maximum(.26-self.rel,0)*16.+t['penalty']*.28+.66*np.maximum(abs(a.F).max(1)-10.,0.)
    def unary(self,g,X,Y,i,ids,want,c,rng):
        a=self.a;h=self.x
        t=a.t; y=Y[i]
        v=y[VOICING][N_ON:]
        weak=np.clip(1.-v[3:16].mean(),.0,.76)
        l=np.clip(1.-v[-6:].mean(),.0,.95)
        start=X.start[i]
        end=X.end[i]
        exact=(t['hanzi'][ids]==X.hanzi[i])
        dist=.75*(h.kind[ids]!=X.kind[i])+.80*(h.after_v[ids]!=X.after_v[i])+.29*(h.o_grp[ids]!=X.o_grp[i])
        dist+=.31*(h.onset[ids]!=X.onset[i])+.46*(h.final[ids]!=X.final[i])+.40*(h.end_group[ids]!=X.end_group[i])
        dist+=.33*(h.weak[ids]!=X.weak[i])-.87*exact
        dist+=1.29*(h.start[ids]!=start)+2.3*(h.end[ids]!=end)
        dist+=1.10*(h.prev[ids]!=X.prev[i])+1.08*(h.next[ids]!=X.next[i])
        dist+=.32*(h.x0[ids]!=X.x0[i])+.27*(h.x4[ids]!=X.x4[i])
        dist+=.59*abs(h.bg[ids]-X.bg[i])+.45*abs(h.before_brk[ids]-X.before_brk[i])
        dist+=.14*(h.foot[ids]!=X.foot[i])+.23*(h.head[ids]!=X.head[i])
        dist+=.77*abs(h.phase[ids]-X.phase[i])+.35*abs(np.log(h.num[ids]/X.num[i]))
        if end:dist+=.94*(h.punct[ids]!=X.punct[i])+.62*(h.clause[ids]!=X.clause[i])
        dist+=self.bad[ids]+c.penalty*a.bad[ids]
        # Represent a likely loss of periodicity by selecting a real low
        # voice event. Avoid isolated single-frame holes of unknown origin.
        goal=np.clip(weak*1.35-(.12 if weak<.28 else .0),0.,.78)
        dist+=c.release*(2.12*abs((1.-self.voice[ids])-goal)+.78*abs((1.-self.last[ids])-l))
        energy=a.r[ids,LEVEL]
        dur=a.r[ids,RIME]
        base=a.r[ids,:16]
        st=base.mean(1)
        shift=want.reg[i]
        cost=.18*(abs(st-shift*.39)-1.).clip(.0)
        cost+=.31*abs(base-st[:,None]).mean(1)
        cost+=.29*abs(energy-.68*want.prom[i])+.90*abs(dur)
        dist+=c.anchor*cost
        if c.seeds!=2026:dist+=rng.standard_normal(len(ids))*.53
        return dist
    def edges(self,i,A,B,X,Y,w,c):
        a=self.a
        con=((A[:,None]+1)==B[None,:]) & self.link[A,None]
        left=a.F[A,-2:].mean(1)+self.reg[A]*c.reg
        right=a.F[B,:2].mean(1)+self.reg[B]*c.reg
        shift=Y[i+1,:2].mean()-Y[i,-2:].mean()
        open0=(X.kind[i+1]==1)
        gain=a.r[A,LEVEL][:,None]-a.r[B,LEVEL]
        dur=a.r[A,RIME][:,None]-a.r[B,RIME]
        pace=left[:,None]-right
        pos=pace+shift
        thresh=1.32 if open0 else 3.4
        charge=.21*np.maximum(0.,abs(pos)-thresh)+.042*np.maximum(0.,abs(pos)-2.*thresh)**2
        if open0:
            # Consecutive voiced syllables share a register in the absence of a stop.
            charge+=.44*np.maximum(0.,abs(pace)-2.10)
        charge+=.052*np.maximum(0.,abs(gain)-2.)+.37*abs(dur)
        charge+=.13*abs((self.reg[A,None]-self.reg[B]))+.25*(self.x.next[A,None]!=X.tone[i+1])+.23*(self.x.prev[B]!=X.tone[i])
        return np.where(con,-c.jump,c.join*charge)
    def choose(self,g,c):
        n=len(g);a=self.a
        X=Predictors.phrase(g)
        Y=a.model.apply(X)
        want=a.prior(g,X,self.p.contour)
        pool=[]
        rng=np.random.default_rng(c.seeds)
        for i in range(n):
            ids=self.choices[X.tone[i]]
            z=self.unary(g,X,Y,i,ids,want,c,rng)
            order=np.argsort(z,kind='stable')[:c.beam]
            pool.append((ids[order],z[order]))
        # Include continuations across a pruned layer if the two tones match.
        scores=pool[0][1]
        trace=[]
        for i in range(n-1):
            A=pool[i][0]
            B,rank=pool[i+1]
            trans=self.edges(i,A,B,X,Y,want,c)
            table=trans+scores[:,None]
            best=table.argmin(0)
            scores=rank+table[best,np.arange(len(best))]
            trace.append(best)
        path=[scores.argmin()]
        for h in reversed(trace):path.append(h[path[-1]])
        ids=np.array([k[0][z] for k,z in zip(pool,reversed(path))])
        return X,Y,want,ids
    def offsets(self,ids,Y,X,want,c):
        n=len(ids);a=self.a
        f=self.f0[ids]+self.reg[ids,None]*c.reg
        target=Y[:,:16].mean(1)+want.reg*.37
        d=f.mean(1)-target
        err0=(d*.20).clip(-1.8,1.8)
        mat=np.eye(n)
        rhs=-err0
        for i in range(n-1):
            if ids[i]+1==ids[i+1] and self.link[ids[i]]:
                weight=7.;adj=0.
            else:
                open0=X.kind[i+1]==1
                weight=1.42 if open0 else .14
                natural=f[i+1,0]-f[i,-1]
                shift=Y[i+1,0]-Y[i,15]
                adj=natural-shift*(.29 if open0 else 1.)
                adj=np.clip(adj,-4.8,4.8)
            mat[i,i]+=weight;mat[i+1,i+1]+=weight
            mat[i,i+1]-=weight;mat[i+1,i]-=weight
            rhs[i]+=adj*weight;rhs[i+1]-=adj*weight
        return np.linalg.solve(mat,rhs).clip(-3.0,3.0)*c.shifts
    def plan(self,text,c=Config()):
        p=self.p;a=self.a
        words=p.phrasing.plan(text)
        for g in groups(words):
            X,Y,want,ids=self.choose(g,c)
            adjust=self.offsets(ids,Y,X,want,c)
            for i,(w,k) in enumerate(zip(g,ids)):
                w['motion']=int(k)
                w['pair']=(int(k),int(k),np.zeros(2),np.zeros(2))
                w['expect']=y=Y[i]
                w['adjust']=h=adjust[i]+self.reg[k]*c.reg+.21*want.reg[i]
                w['arc_raise']=want.reg[i]
                w['target_db']=y[LEVEL]+c.level*np.clip(a.r[k,LEVEL],-5.8,5.8)+.27*want.prom[i]
                w['gain_db']=w['target_db']+21.5
                w['f0_3pt_st']=(a.C[k]+h).clip(-11.,10.).tolist()
                d=np.exp(y[RIME]+c.length*np.clip(a.r[k,RIME],-.51,.52))
                on=np.expm1(y[ONSET]+c.length*np.clip(a.r[k,ONSET],-.27,.31)) if w['onset'] else 0.
                w['onset_ms']=np.clip(on,0.,41.)*5.
                w['duration_ms']=w['onset_ms']+np.clip(d,8.,78.)*5.
            accents.apply(g,c.emphasis)
        return words

def grid(m,u,i,c):
    x=u.control
    w=u.units[i]
    k=w['motion'];row=m.v.tokens[k]
    z=m.v.read(k).astype(float)
    f=z[:,0];d=z[:,1]
    s=int(row['split'])
    l,q,r=u.spans[i]
    h=q-l
    d0=rms_db(x.log_env[l:r])
    # Match the audible part of the source, then parameterize the residual
    # warp using the vowel's cumulative energy rather than phoneme length only.
    a=np.arange(r-l)
    def profile(y):
        e=max(-39.,np.percentile(y,76))
        p=.32+.68*np.exp(np.clip((y-e)*.104,-2.55,.63))
        return (np.cumsum(p)-.5*p)/p.sum()
    if h:
        t=np.maximum(.0,s*(a[:h]+.5)/h-.5)
    else:t=[]
    b=len(z)-s
    ca=profile(d[s:])
    cb=profile(d0[h:])
    expanded=np.interp(cb,ca,np.arange(b))
    linear=np.clip((np.arange(len(cb))+.5)*b/len(cb)-.5,.0,b-1)
    at=np.r_[t,s+linear+c.aperture*(expanded-linear)]
    iv=np.flatnonzero((f>60)&(d>-43.))
    if not len(iv):iv=np.flatnonzero(f>60.)
    if not len(iv):raise ValueError(k)
    st=12.*np.log2(f[iv]/row['register'])
    stable=median_filter(st,size=3,mode='nearest')
    st=stable+(st-stable).clip(-1.5,1.5)
    st=st.clip(-12.45,11.55)
    val=np.interp(at,iv,st)
    # Reject short octave-tracking excursions while retaining genuine spans
    # on both sides of a nonperiodic interval.
    level=np.interp(at,np.arange(len(z)),d)
    vv=f[np.rint(at).astype(int)]>60
    ap=np.stack([np.interp(at,np.arange(len(z)),z[:,j]) for j in range(2,8)],axis=1)
    compare=(a-h+.5)/max(1,r-q)
    y=np.interp(compare,np.linspace(.0,1.,16),w['expect'][:16])
    pitch=y+c.tone*(val+w['adjust']-y)
    return vv,level,ap,pitch,compare

def transfer17(m,u,c,show=False):
    out=u.control
    n=len(out.voiced)
    db=rms_db(out.log_env)
    origin=out.voiced.copy()
    new=origin.copy()
    f0=continuous(origin,out.f0_hz)-12.*np.log2(238.)
    fresh=f0.copy()
    delta=np.zeros(n)
    ap=out.bap.copy()
    unsteady=np.zeros(n)
    hazard=np.zeros(n)
    for i,((l,s,r),w) in enumerate(zip(u.spans,u.units)):
        k=w['motion']
        row=m.v.tokens[k]
        orig=out.voiced[l:r];ix=slice(l,r)
        vv,d,air,p,phase=grid(m,u,i,c)
        final=w['pause_after_ms']>=35 or i+1==len(u.units)
        aligned=kind(w['onset'])==kind(row['onset'])
        overlap=orig & vv
        weak=np.clip((phase+.085)/.12,0.,1.)
        same=(w['onset']==row['onset'])
        fac=np.where(phase<0.,.72 if same else (.32 if aligned else .10),1.)
        # Preserve the original unvoiced release and the presence of the vowel.
        loss=(~vv)&(phase>=.0)
        edge=np.clip((phase-.74)/.26,.0,1.)
        permit=(w['tone']==3 or final or w['tone']==2)
        age=minimum_filter1d(loss.astype(float),2)
        loss=(maximum_filter1d(age,2,origin=-1)>.3)&loss
        score=np.where((phase>=.05)&(phase<=.81),1.,.7)+edge*.44
        score*=c.voicing*(1. if permit else .47)
        off=loss&(score>.60)&orig
        if np.sum(orig&~off&(phase>=.0))<max(4,.22*(r-s)):
            off[:]=False
        new[ix]&=~off
        # Couple the selected native BAP to its level and pitch.
        usable=overlap&(phase>-.02)
        local=ap[ix]
        local[usable]=np.clip(local[usable]+c.mix*(air[usable]-local[usable]),.005,.92)
        noisy=loss&~off&orig
        local[noisy]=np.clip(local[noisy]+c.voicing*(.4+.26*edge[noisy,None])*(.97-local[noisy]),.004,.86)
        local[off]=1.
        hazard[ix]=loss
        contour=p.copy()
        dmas=contour-f0[ix]
        fresh[ix]=f0[ix]+np.where(phase>=.0,1.,.93 if same else .71)*dmas
        # Retain amplitude contrast around both ends of a real gesture.
        uold=db[ix]
        baseline=np.percentile(uold,75)
        natural=row['db']
        gain=np.clip(w['target_db']-baseline,-9.,8.)
        change=(d-natural)-(uold-baseline)
        profile=fac*change.clip(-10.,9.)*c.energy
        if not final:
            profile*=1.-edge*.58*(row['next_onset']!=u.units[i+1]['onset'])
        delta[ix]=(c.dynamic*gain*np.where(phase<0.,.76,1.)+profile)
        if show:print(w['hanzi'],w['tone'],k,str(row['hanzi']),np.round(p[phase>.0][::7],1),sum(off),flush=True)
    if not new.any():raise ValueError('no speech')
    fresh=np.interp(np.arange(n),np.flatnonzero(new),fresh[new])
    dest=gf(fresh,.92)
    shifts=np.clip(fresh-dest,-1.,1.)
    pitch=dest+.15*shifts
    gain=gf(delta,1.03).clip(-12.,10.)*np.clip((db+58.)/14.,.0,1.)
    out.log_env[:]+=DB*gain[:,None]
    out.bap[:]=ap
    out.voiced[:]=new
    out.f0_hz[:]=np.where(new,238.*np.exp2((c.span*pitch).clip(-12.4,11.45)/12.),.0)
    accents.inflect(u)
    return u

def prep17(m,text,opt,rate,show=False):
    words=m.plan(text,opt)
    speed=rate*opt.rate
    u=articulate(m.p.phones,words,speed)
    hz=measured_hz(m.p,u,speed)
    transfer17(m,u,opt,show)
    return u,hz
def convert17(p,cl,r,u,hz):
    out=cl.speaker.convert(u)
    restore_level(u.control,out,amount=.82)
    # No secondary V/UV selection here: the voicing events are already present.
    cc=r.paint(u.control,out,hz,Tone(low=1.,body=1.,high=1.,detail=1.,air=.0))
    return smooth_env(cc,hz,1.,.0,.85,1.)
def choices17():
    return dict(native=Config(),soft=Config(anchor=.68,jump=.83,penalty=.27,reg=.46,energy=.61,voicing=.68,mix=.51,span=.97),
        tide=Config(anchor=.08,jump=2.34,emphasis=.92,length=.93,level=1.12,dynamic=1.,tone=1.,release=1.46,seeds=1220,shifts=.52),
        flow=Config(anchor=.14,jump=2.01,emphasis=.67,reg=.87,release=.27,length=.73,dynamic=1.,tone=1.,penalty=.0,mix=.96,energy=.94,shifts=.59))
def go17(sp,ids=None):
    p=Planner.load();m=Events(p)
    if sp!='bz':
        e,cl=bind(p,sp)
        rate=1.+.48*(cl.speaker.cadence.rate(1.)-1.)
        r=Color(part(p.voice),e.frames)
    if ids is None:ids=[22,50,7,0,1,40,46,55] if sp=='bz' else [4,7,26,28,0,31,32,8]
    for i in ids:
        txt=dev_texts()[i][1] if sp=='bz' else testset()[i]
        for k,opt in choices17().items():
            u,hz=prep17(m,txt,opt,1. if sp=='bz' else rate)
            if sp=='bz':save17(f'{sp}_{k}_{i}',clip(u.control,u),p.voice,i)
            else:save17(f'{sp}_{k}_{i}',convert17(p,cl,r,u,hz),e,i)
        print(sp,i,flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(go17,['bz','welt','ssb0005','ssb0073','sparkle']))
