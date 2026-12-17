"""Link low-register movements while matching a separately rendered utterance."""
from exp15 import *
from exp10 import _write_pcm24
from exp11 import _covariance_map
def playback(y,h,center,target):
    stretch=np.clip((target/center)**.225,.82,1.25)
    pos=target+.94*np.clip(h-target,-.51*target,target*.7)
    ill=np.interp(FREQ,[.0,750.*stretch,3100.*stretch,5100.*(.43+.57*stretch),8900.*(.8+.2*stretch),12000.],[.0,750.,3100.,5100.,8900.,12000.])
    z=np.where(FREQ<=pos[:,None],FREQ*center/pos[:,None],
               np.where(FREQ<750.*stretch,center+(FREQ-pos[:,None])*(750.-center)/(750.*stretch-pos[:,None]),ill))
    C=np.clip(np.log1p(z/600.)/np.log(21.)*143.,0.,143.)
    k=C.astype(int).clip(0,142)
    i=np.arange(len(y))[:,None]
    return y[i,k]+(C-k)*(y[i,k+1]-y[i,k])

def receptor(X):
    # Twelve broad resonances and a set of upper narrow contrasts.
    a=gf(X,2.32,axis=1)
    z=interp(a,band15,np.array([153.,255.,343.,435.,508.,595.,688.,776.,875.,965.,1090.,1240.,1410.,1590.,1810.,2000.,2210.,2450.,2640.,2880.,3140.,3450.,3950.,4560.,5360.,6200.]))
    wide=gf(z,4.,axis=1)
    centered=shape(z)
    tilt=shape(wide)
    w=np.array([.75,.88,.94,1.,1.,1.,1.,1.,1.,.97,.93,.90,.90,.90,.93,.95,.94,.94,.90,.85,.78,.64,.58,.54,.5,.44])
    return ((centered-.53*tilt)*w*.63).astype('f')
class Reference:
    def __init__(self,ref):
        e=ref.frames;self.e=e
        valid=(e[:,0]>60)&(e[:,1]>np.percentile(e[:,1],90)-20.)
        self.f0=float(np.median(e[valid,0]))
        self.center=np.percentile(e[valid,1],76.)
        self.air=np.mean(e[valid,2:8],axis=0)
        self.x=draw15(e,self.f0)
        self.mean=self.x.mean(0)
class Index:
    def __init__(self,b,r,pool=SOURCES,mix=.62):
        self.bank=b
        self.t=t=b.tokens
        self.ref=r
        store=defaultdict(list)
        for k in pool:
            with np.load(DATA/(str(k)+'.npz')) as d:
                y=d['audio'].astype('f')
                f=d['hz']
                level=d['db']
                start=np.percentile(level,76.)
                ix=np.flatnonzero(level>start-21.)[::17]
                u=y[ix].astype(float)
                mean=u.mean(0).astype('f')
                M=np.eye(y.shape[1])+mix*(_covariance_map(u,r.x,.17)-np.eye(y.shape[1]))
                val=((y-mean)@M.astype('f')+r.mean.astype('f'))
                store['cols'].append(val)
                store['fr'].append(d['fr'])
                store['word'].append(d['word'])
                store['speaker'].append(np.full(len(y),int(k)))
                store['db'].append(level-start)
                air=d['ap'];offset=r.air-air[ix].mean(0)
                store['ap'].append(np.clip(air+.62*offset,.004,.90))
                store['f'].append(12*np.log2(f/float(d['median'])))
        for key,value in store.items():setattr(self,key,np.concatenate(value))
        self.key=np.concatenate([receptor(y) for y in np.array_split(self.cols,16)])
        self.db=self.db.astype(float)
        self.f=self.f.astype(float)
        idx=self.word
        self.start=t['start'][idx]
        self.split=self.start+t['split'][idx]
        self.valid=t['end'][idx]
        self.norm=(self.fr-self.split+.5)/np.maximum(2.,self.valid-self.split)
        self.degree=(self.fr-self.split+.5)/np.maximum(2.,self.split-self.start)
        self.norm=np.where(self.fr>=self.split,self.norm,.54*self.degree)
        self.bad=t['penalty'][idx].clip(0.,1.)
        self.keys={}
        for s in np.unique(t['final']):
            self.keys[s]=np.flatnonzero((t['final'][idx]==s)&(self.db>-22.)&(abs(self.f)<11.))

@dataclass(frozen=True)
class Flow:
    spectra:float=1.
    pitch:float=.17
    level:float=.086
    phase:float=3.72
    onset:float=.40
    tone:float=.30
    hold:float=1.74
    jump:float=18.
    edge:float=.5

def trace(C,F,T,opt):
    # Rows are a short source movement. Columns are genuine measured frames
    # of the same rime, ordered by recording. A jump resets the physical clock.
    n,m=C.shape
    k=F
    stay=C[0].copy()
    valid=np.r_[False,(np.diff(k)==1)&(np.diff(T)==0)]
    j=np.arange(m,dtype='i')
    one=np.where(valid,.0,1e6).astype('f')
    two=np.where(valid&np.roll(valid,1),opt.hold,1.e6).astype('f')
    back=np.empty((n,m),dtype='i')
    for i in range(1,n):
        a1=np.roll(stay,1)+one
        a2=np.roll(stay,2)+two
        ac=stay+opt.hold*1.25
        h=np.where(a1<=a2,j-1,j-2)
        arr=np.minimum(a1,a2)
        h=np.where(arr<=ac,h,j)
        cost=np.minimum(arr,ac)
        l=stay.argmin()
        jump=stay[l]+opt.jump
        back[i]=np.where(cost<=jump,h,l)
        stay=C[i]+np.minimum(cost,jump)
    out=np.empty(n,dtype='i')
    out[-1]=stay.argmin()
    for i in reversed(range(1,n)):out[i-1]=back[i,out[i]]
    return out,C[np.arange(n),out]

class Query:
    def __init__(self,t,c,r):
        self.units=t.units;self.spans=t.spans;self.c=c
        self.f=12*np.log2(np.maximum(c.f0_hz,60.)/r.f0)
        self.db=rms_db(c.log_env)
        self.db-=np.percentile(self.db[c.voiced],76.)
        self.probe=observed(c.log_env,c.f0_hz,r.f0)
        self.key=receptor(self.probe)
    def seek(self,b,opt=Flow()):
        z=np.full(len(self.db),-1,dtype='i')
        dist=np.full(len(z),np.inf)
        errors=dist.copy()
        for mot,(l,s,h) in zip(self.units,self.spans):
            voice=mot['onset'] in ('','l','m','n','r')
            first=l if voice else max(l,s-1)
            ids=np.arange(first,h)
            ids=ids[self.c.voiced[ids]&(self.db[ids]>-26.)]
            if len(ids)<3:continue
            J=b.keys.get(mot['final'],[])
            if len(J)<10:continue
            if not voice:
                J=J[b.norm[J]>-.12]
            if len(J)<8:continue
            a=self.key[ids]
            y=b.key[J]
            score=np.maximum(.0,(a*a).sum(1)[:,None]+(y*y).sum(1)[None,:]-2.*a@y.T)
            row=b.word[J]
            pos=(ids-s+.5)/max(2,h-s)
            pos=np.where(ids>=s,pos,.54*(ids-s+.5)/max(1,s-l))
            diff=(pos[:,None]-b.norm[J][None,:])
            M=opt.spectra*score
            M+=(opt.phase*diff)**2
            M+=(opt.pitch*(self.f[ids,None]-b.f[J]))**2
            M+=(opt.level*(self.db[ids,None]-b.db[J]))**2
            M+=opt.tone*(b.t["tone"][row]!=mot['tone'])+b.bad[J]*1.17
            rate=opt.onset*(.5+(1.-np.clip(pos*2,.0,1.))*1.60)
            M+=rate[:,None]*(b.t["onset"][row]!=mot['onset'])
            if np.any(pos<0.):
                left=(b.t['onset'][row]!=mot['onset'])
                M+=2.55*(pos[:,None]<0)*left
            win,value=trace(M,b.fr[J],row,opt)
            z[ids]=J[win]
            dist[ids]=value;errors[ids]=score[np.arange(len(ids)),win]
        self.path=z
        self.dist=dist
        self.errors=errors
        return self
    def show(self,b):
        k=self.path
        good=k>=0
        mode=b.fr[k]
        native=good[1:]&good[:-1]&(np.diff(mode)==1)
        skip=good[1:]&good[:-1]&(np.diff(mode)==2)
        stop=good[1:]&good[:-1]&(np.diff(mode)==0)
        jump=good[1:]&good[:-1]&~native&~skip&~stop
        return dict(voiced=int(self.c.voiced.sum()),mapped=int(good.sum()),step=int(native.sum()),skip=int(skip.sum()),
            stop=int(stop.sum()),jump=int(jump.sum()),quality=float(self.errors[good].mean()),p=float(np.mean(abs(self.f[good]-b.f[k[good]]))))

@dataclass(frozen=True)
class Stage:
    mix:float=.97
    pitch:float=.24
    energy:float=.19
    slow:float=.95
    body:float=.86
    high:float=.97
    detail:float=.93
    air:float=.84
    risk:float=.26
    seam:float=.82
    tail:float=.0
    reg:float=.61

def voice15(q,b,m=Stage()):
    out=q.c.copy()
    k=q.path
    hit=k>=0
    j=np.flatnonzero(hit)
    r=b.ref
    f=out.f0_hz
    source=b.fr[k]
    same=np.r_[False,(np.diff(source)>=0)&(np.diff(source)<=2)]
    jump=(~hit)|~same
    taper=gf(jump.astype(float),1.34)
    enter=1.-m.seam*np.clip(taper*1.95,.0,1.)
    fail=np.clip((q.errors-1.8)/4.,0.,1.)
    weight=(1.-m.risk*fail)*m.mix
    variation=(b.f[k]-q.f).clip(-6.,6.)
    delta=variation-m.reg*lowpass(variation,hit,5.)
    f[j]*=np.exp2((m.pitch*delta*weight)[j]/12.)
    f[j]=f[j].clip(60.,457.)
    native=b.cols[k]
    error=native-q.probe
    wide=gf(error,3.2,axis=1)
    mask=np.interp(band15,[0,220.,490.,1050.,2300.,3100.,6600.,12000.],[m.slow,m.slow,m.body,m.body,m.body,m.high,m.high,m.high])
    hue=wide*mask+(error-wide)*m.detail
    hue=(hue*weight[:,None])*hit[:,None]
    core=lowpass(hue,hit,1.25)
    change=(core+(hue-core)*enter[:,None])
    true=b.cols[k[j]]
    assembled=q.probe[j]+change[j]
    env=playback(assembled,f[j],139.,r.f0)
    old=rms_db(out.log_env)
    lev=old[j]+m.energy*(b.db[k[j]]-q.db[j]).clip(-7.,7.)*enter[j]
    out.log_env[j]=level(env)+DB*lev[:,None]
    air=out.bap[j]
    out.bap[j]=np.clip(air+(b.ap[k[j]]-air)*(m.air*weight[j,None]),.005,.95)
    return out
def opts15():
    return dict(full=Stage(),native=Stage(mix=1.,pitch=.58,energy=.64,body=1.,slow=1.,risk=.0,seam=.76,reg=.35),
         pose=Stage(mix=.85,pitch=.27,energy=.18,body=.54,high=.82,detail=1.,risk=.64),
         light=Stage(mix=.68,pitch=.35,energy=.49,body=.14,high=.43,detail=.68,risk=.52))
def test(sp,ids=None):
    p=Planner.load();e,cl=bind(p,sp)
    r=Color(part(p.voice),e.frames)
    b=Index(Voice(ROOT/'male'),Reference(e))
    if ids is None:ids=[4,7,26,28,0,31,32,8]
    print('ready',sp,flush=True)
    for i in ids:
        u,old,x=prep14(p,cl,r,i)
        q=Query(u,x,b.ref).seek(b)
        if i in [4,7,26]:print(sp,i,q.show(b),flush=True)
        for label,opt in opts15().items():
            z=voice15(q,b,opt)
            save15(f'{sp}_{label}_{i}',z,e,i)
        save15(f'{sp}_start_{i}',x,e,i)
        print(sp,i,flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(test,['welt','ssb0073']))
