from exp5_stats import *
from exp5 import _DEFAULT

@dataclass(frozen=True)
class Move:
    natural:float=.91
    contour:float=.85
    range:float=1.09
    length:float=.80
    local:float=.41
    db:float=.78
    volume:float=.86
    texture:float=.0
    pause:float=.0
    phrase:float=1.0
    bridge:bool=False
    strategy:str='whole'
    which:int=0

def bound(utt):
    a=0
    for i,w in enumerate(utt):
        if w['pause_after_ms']>=35 or i+1==len(utt):
            yield utt[a:i+1]
            a=i+1

class Motion:
    def __init__(self,v,h):
        self.v=v;self.h=h;self.d=Estimate(v,h)
        self.t=self.d.train
        self.m=self.d.pred
        self.r=self.d.resid
        self.pool={}
        self.energy=h.t['db']
        self.dur_mean=float(h.measures.mean())
        self.motion=float(np.median(np.std(self.d.values[:,:16],axis=1)))
        self.cost=np.maximum(h.bad-.4,.0)
    def window(self,n):
        if n not in self.pool:
            self.pool[n]=np.flatnonzero(self.t.tail>=n-1)
        return self.pool[n]
    def select_donor(self,x,Y,a,b,c):
        t=self.t
        n=b-a
        ends=b==len(x.tone)
        starts=a==0
        idx=self.window(n)
        if starts:idx=idx[t.start[idx]]
        if ends:idx=idx[t.end[idx+n-1]]
        if len(idx)<140:idx=self.window(n)
        cost=np.zeros(len(idx))
        for i in range(a,b):
            j=idx+(i-a)
            cost+=np.minimum(self.cost[j],3.)*.94
            cost+=.52*(t.tone[j]!=x.tone[i])+.69*((t.tone[j]==5)!=(x.tone[i]==5))
            cost+=.23*(t.kind[j]!=x.kind[i])+.22*(t.after_v[j]!=x.after_v[i])
            cost+=.26*(t.weak[j]!=x.weak[i])
            cost+=.52*np.minimum(abs(t.bg[j]-x.bg[i]),2)
            cost+=1.17*(t.start[j]!=x.start[i])+1.32*(t.end[j]!=x.end[i])
            cost+=.17*np.abs(t.phase[j]-x.phase[i])
            cost+=.37*(t.hanzi[j]!=x.hanzi[i])
            cost+=.13*np.abs(self.m[j,2:16:4]-Y[i,2:16:4]).mean(1)
            cost+=.78*np.abs(self.m[j,49]-Y[i,49])
            cost+=.07*np.abs(self.m[j,48]-Y[i,48])
            if i+1==len(x.tone):cost+=.86*(t.clause[j]!=x.clause[i])
            if i==0:cost+=.20*np.abs(np.log(t.num[j]/x.num[i]))
        K=min(85,len(idx))
        selected=idx[np.argsort(cost,kind='stable')[:K]]
        cost=np.sort(cost)[:K]
        orders=selected[:,None]+np.arange(n)
        f0=self.r[orders,:16]
        targets=Y[None,a:b,:16]
        same=(x.tone[None,a:b]==t.tone[orders])
        offset=gf(f0.mean(2),.86,axis=1)
        tone=targets+offset[:,:,None]+np.where(same,1.,.42)[:,:,None]*(f0-offset[:,:,None])
        # Avoid both flat fragments and strange register excursions.
        z=tone.reshape(K,-1)
        if n>=3:
            cost+=.63*np.maximum(2.75-np.std(z,axis=1),0.)
            cost+=.24*np.maximum(np.std(z,axis=1)-4.68,0.)
            cost+=.15*np.maximum(0.,1.15-np.std(self.r[orders,48],axis=1))
        err=np.sum(np.maximum(0.,abs(tone[:,:-1,-1]-tone[:,1:,0])-np.where(x.kind[a+1:b]==1,3.4,6.)),axis=1)
        cost+=.10*err+.17*np.maximum(np.max(abs(z),axis=1)-10.,.0)
        return orders[np.argsort(cost)[min(c.which,K-1)]]
    def movements(self,x,Y,c):
        n=len(x.tone)
        a=0;fragments=[]
        while n-a>10:
            first=3;last=min(9,n-a-3)
            cut=np.arange(a+first,a+last+1)
            b=cut[np.argmax(x.bg[cut-1]-.22*np.abs(cut-(a+6)))]
            fragments.append((a,b))
            a=b
        fragments.append((a,n))
        return np.concatenate([self.select_donor(x,Y,u,v,c) for u,v in fragments])
    def resolve(self,group,c):
        x=ProsodyData.phrase(group)
        Y=self.d.apply(x)
        if c.strategy=='parts':
            j=self.h.choose(group,Say())
        else:
            j=self.movements(x,Y,c)
        R=self.d.resid[j]
        same=(self.t.tone[j]==x.tone)
        compatible=(self.t.kind[j]==x.kind)
        mix=np.where(same,1.,.4)
        # Preserve a natural phrase's broad shape even if a local tone differs.
        A=R[:,:16]
        macro=gf(A.mean(1),.69)
        bias=A.mean(1)
        offset=macro+.55*mix*(bias-macro)
        f=Y[:,:16]+c.natural*offset[:,None]+c.contour*(A-bias[:,None])*mix[:,None]
        f=f*c.range
        # Tone constraints apply to the shape, leaving the register of the
        # utterance free to vary. Some loss of voicing at T3 is natural.
        energ=Y[:,48]+c.db*np.clip(R[:,48],-5.,5.)
        log_rime=Y[:,49]+c.length*np.clip(R[:,49],-.36,.39)
        log_onset=Y[:,50]+c.length*np.clip(R[:,50],-.31,.33)*np.where(compatible,1.,.37)
        local=Y[:,16:32]+c.natural*R[:,16:32]*mix[:,None]
        air=Y[:,32:48]+c.natural*R[:,32:48]*mix[:,None]
        return j,f,energ,log_rime,log_onset,local,air

    def plan(self,units,c,show=False):
        for h,group in enumerate(bound(units)):
            j,f,db,lr,lo,effort,air=self.resolve(group,c)
            if show:
                t=self.h.t[j]
                print(target_chars(group),''.join(w['hanzi']+str(w['tone']) for w in t),flush=True)
            for i,w in enumerate(group):
                w['at']=j[i]
                w['motion']=(f[i],db[i],effort[i],air[i])
                w['f0_3pt_st']=f[i,[3,8,13]].tolist()
                w['gain_db']=db[i]+21.5
                on=float(np.maximum(1.,np.exp(lo[i])-1.)) if w['onset'] else 0.
                w['onset_ms']=5.*on
                w['duration_ms']=w['onset_ms']+5.*float(np.exp(lr[i]).clip(8.,82.))
            if show:
                print(' '.join(f"{w['hanzi']}{w['tone']}({w['duration_ms']:.0f})" for w in group))
    def paint(self,u,c):
        x=u.control
        v=x.voiced.copy()
        f=x.f0_hz
        db=rms_db(x.log_env)
        a=[];p=[];g=[];e=[];ap=[]
        for i,(w,(l,s,r)) in enumerate(zip(u.units,u.spans)):
            pitch,level,effort,air=w['motion']
            valid=np.flatnonzero(v[s:r]&(db[s:r]>-42.))+s
            if len(valid)<3:valid=np.arange(s,r)
            js=np.linspace(valid[0],valid[-1],16)
            a.extend(js);p.extend(pitch)
            value=np.interp(js,np.arange(l,r),db[l:r])
            diff=effort-(value-value.mean())
            g.extend(diff.clip(-6.,6.))
            hi=np.percentile(db[l:r],75)
            gain=level-hi
            e.extend(np.full(len(js),gain))
            ap.extend(air)
        loc=np.arange(len(v))
        target=np.interp(loc,a,p)
        phrase=gf(target,1.33)
        # Some fine-scale motion around the control path remains from the source.
        if c.texture:
            src=np.interp(loc,loc[v],12*np.log2(f[v]/238.))
            phrase+=c.texture*(src-gf(src,2.2)).clip(-1.,1.)
        f[v]=np.clip(238.*np.exp2(phrase[v]/12.),72.,475.)
        gain=c.volume*gf(np.interp(loc,a,e),3.3)+c.local*gf(np.interp(loc,a,g),1.36)
        add=gain.clip(-6.5,6.5)*np.clip((db+55.)/19.,0.,1.)
        x.log_env[:]+=DB*add[:,None]
        return u
    def generate(self,g,txt,c=Move(),p=None,show=False):
        units=repair(plan(txt))
        self.plan(units,c,show)
        p=p or replace(trials()['dp'],duration=.84,level=.44)
        u=build(g,txt,p,cfg=replace(_DEFAULT,bridge=c.bridge),planned=units)
        return self.paint(u,c)
def tests():
    return dict(plain=Move(natural=.0,contour=.0,length=.0,db=.0,range=1.25,bridge=True),
        motion=Move(),parts=Move(strategy='parts',natural=.86,contour=.89,range=1.085,bridge=True))
def go():
    v=Voice();g=Graph(v);h=Phrase(v);m=Motion(v,h)
    for i in [50,22,46,54,55,1,40,7,15,104,107,108,126,129,131,133,130,134]:
        txt=names()[i][1] if i<100 else textset()[i-100]
        for arm,c in tests().items():
            u=m.generate(g,txt,c,show=arm=='motion' and i in (50,22,46,126))
            emit(arm+'_'+str(i),u,v)
        print('ok',i,txt,flush=True)
def runone(i,v,g,h):
    if not hasattr(g,'m'):g.m=Motion(v,h)
    return {arm:g.m.generate(g,names()[i][1],c) for arm,c in tests().items()}
if __name__=='__main__':go()
