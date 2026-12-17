"""Pair arcs: a second path for articulation-independent melodic gestures.
A change of gesture is allowed at a vowel's center, never at a word boundary.
Each selected edge keeps measurements on both sides of a true tone transition.
"""
from exp8_ret import *
from scipy.linalg import solve

@dataclass(frozen=True)
class Air:
    beam:int=92
    length:float=.88
    phase:float=.37
    rhythm:float=1.
    contour:float=.92
    local:float=.45
    dynamic:float=1.04
    focus:float=1.
    emphasis:float=.0
    balance:float=.8
    neutral:float=.49
    color:float=.27
    spread:float=1.11
    rise:float=.0
    pace:float=.0
    tilt:float=.0
    anchor:float=.5
    chain:float=2.10
    loose:float=.0
    word:float=1.
    guard:float=.8
    couple:float=1.
    vol:float=.79
    reg:float=.42
    vowel:float=.0
    onset:float=1.
    pitch_shift:float=.0
    mouth:float=.0
    temp:float=.0
    revoice:bool=False

def zscore(t,arr,field):
    keys,sub=np.unique(t[field],return_inverse=True)
    mu=np.bincount(sub,weights=arr)/np.bincount(sub)
    return mu[sub],dict(zip(keys,mu))
def flex(x,a=.7):
    return np.sqrt(np.asarray(x)**2+a*a)-a

def highpass(a,n):
    return a-gf(a,n,axis=0)

def roll(x,mask,pad=0):
    return np.where(mask,pad,np.roll(x,1))

class Arcs:
    def __init__(self,v,h,reg=None):
        self.v=v
        self.h=h
        self.model=reg if reg is not None else Estimate(v,h)
        t=h.t;self.t=t
        self.features=X=self.model.train
        self.y=self.model.pred;self.observed=self.model.values
        self.r=self.model.resid
        self.edges={}
        z=h.tone*10+h.right
        valid=(~h.end) & np.r_[~h.start[1:],False]
        for k in set(z[valid].tolist()):
            self.edges[k]=np.flatnonzero((z==k)&valid)
        self.groups=np.minimum(h.breaks,3)
        self.precut=np.where(h.start,3,np.roll(self.groups,1))
        self.level,self.average=zscore(t,h.energy,'final')
        self.relative=h.energy-self.level
        self.F=self.h.pitch
        self.rm=self.h.measures
        self.breath=np.maximum(.0,h.air.mean(1)-.12)
        self.C=np.column_stack([self.F[:,2:5].mean(1),self.F[:,6:10].mean(1),self.F[:,11:14].mean(1)])
        self.reliability= np.maximum(.0,np.max(abs(np.diff(self.F,axis=1)),axis=1)-1.85)
        self.excess=np.abs(self.F).max(1)
        self.weak= np.where(t['tone']==5,.42,1.)
        self.bad=h.bad*.57+.6*self.reliability+.28*np.maximum(0.,self.excess-10.6)
        self.dur=np.column_stack([np.log(self.rm),np.log1p(t['split'].astype(float))])
        self.ratio=12.*np.log2(t['register']/245.)
        self.timing=np.column_stack([h.dur,h.pos,h.tail])
        distance=np.arange(len(t))
        k=distance-np.maximum.accumulate(np.where((self.precut>=2)|h.start,distance,0))
        b=np.minimum.accumulate(np.where((h.breaks>=2)|h.end,distance,len(t)-1)[::-1])[::-1]-distance
        self.word_l=k
        self.word_r=b

    def lookup(self,X,i):
        key=X.tone[i]*10+X.tone[i+1]
        return self.edges[key]
    def prior(self,g,X,Y,c):
        n=len(g)
        # Basic sentence declination and breath-group stress.
        idx=np.arange(n)
        head=(X.before_brk>=2)
        tail=X.bg>=2
        position=idx-np.maximum.accumulate(np.where(head,idx,0))
        remaining=np.minimum.accumulate(np.where(tail,idx,n-1)[::-1])[::-1]-idx
        words=np.array([u['word_len'] for u in g])
        role=np.array([1. if u['focus'] else .24 if u['word_len']>=2 else .0 for u in g])
        weak=X.weak.astype(float)
        rel=1.-2*X.phase
        strength=-.58*weak+.33*tail+.47*role+.34*head+.30*(position==1)
        importance=strength+c.emphasis*(.42*rel-.48*weak+.65*role+.82*tail)
        tilt=.94*rel+.43*head-.3*(remaining==1)
        height=importance*np.where(X.tone==3,-1.4,.95)+tilt
        if X.q[-1]:height+=1.8*X.phase**4
        return SimpleNamespace(l=position,r=remaining,prom=importance,reg=height,tilt=tilt)
    def unary(self,X,Y,j,i,c,p):
        h=self.h;t=self.t
        a=self.features
        same=t['hanzi'][j]==X.hanzi[i]
        # Phonetic manner matters for the voicing at tone transitions.
        cost=(.43*(a.kind[j]!=X.kind[i])+.37*(a.after_v[j]!=X.after_v[i])
             +.35*(a.onset[j]!=X.onset[i])+.32*(a.final[j]!=X.final[i])
             +.27*(a.end_group[j]!=X.end_group[i])+.28*(a.weak[j]!=X.weak[i])-.68*same)
        cost+=1.06*((a.start[j]!=X.start[i]).astype(float))+1.65*(a.end[j]!=X.end[i])
        cost+=.61*(a.prev[j]!=X.prev[i])+.73*(a.next[j]!=X.next[i])
        cost+=.51*(a.x0[j]!=X.x0[i])+.52*(a.x4[j]!=X.x4[i])
        cost+=c.word*(.65*np.abs(a.bg[j]-X.bg[i]).clip(0,2)
                       +.43*np.abs(self.precut[j]-X.before_brk[i])
                       +.18*np.minimum(abs(self.word_l[j]-p.l[i]),3)+.18*np.minimum(abs(self.word_r[j]-p.r[i]),3))
        cost+=.55*abs(a.phase[j]-X.phase[i])+.23*np.abs(np.log(a.num[j]/X.num[i]))
        if X.end[i]:
            cost+=.64*(a.clause[j]!=X.clause[i])+.55*(a.punct[j]!=X.punct[i])
        cost+=c.guard*self.bad[j]
        z=self.r[j]
        height=(self.F[j]-Y[i,:16]).mean(1)
        shape=np.mean(abs((self.F[j]-Y[i,:16])-height[:,None]),axis=1)
        cost+=c.anchor*(.25*flex(height-.73*p.reg[i])+.32*flex(shape,.4)
                +.19*flex(z[:,48]-p.prom[i])+.94*flex(z[:,49]-.056*p.prom[i],.1))
        return cost

    def agreement(self,left,right,c):
        # The shared syllable must agree in pitch, slope, strength and length.
        z=left+1
        a=self.C[z]
        b=self.C[right]
        height=flex(a[:,1,None]-b[None,:,1])
        slope=flex((a[:,2]-a[:,0])[:,None]-(b[:,2]-b[:,0])[None,:],1.)
        gesture=cdist(self.F[z,2:-2],self.F[right,2:-2],"euclidean")/np.sqrt(12.)
        energy=flex(self.r[z,48,None]-self.r[right,48][None,:])
        tempo=abs(self.r[z,49,None]-self.r[right,49][None,:])
        bias=abs(self.ratio[z,None]-self.ratio[right][None,:])
        same=z[:,None]==right[None,:]
        cost=c.couple*(.23*height+.31*slope+.24*gesture+.14*energy+1.23*tempo+.07*bias)
        return np.where(same,-c.chain,cost)

    def choose(self,group,c,show=False):
        X=ProsodyData.phrase(group)
        Y=self.model.apply(X)
        h=self.h
        want=self.prior(group,X,Y,c)
        n=len(group)
        if n==1:
            ids=h.unigram[X.tone[0]]
            score=self.unary(X,Y,ids,0,c,want)
            seq=np.array([ids[score.argmin()]])
            return seq,seq,X,Y,want
        layers=[]
        for i in range(n-1):
            ids=self.lookup(X,i)
            a=self.unary(X,Y,ids,i,c,want)
            b=self.unary(X,Y,ids+1,i+1,c,want)
            discount=(1. if i==0 else .54)*a+(1. if i==n-2 else .54)*b
            # Prefer original movement through the same type of word boundary.
            discount+=.84*(self.groups[ids]!=X.bg[i])+.35*(h.onset[ids+1]!=X.kind[i+1])
            discount+=.54*(self.t['pause'][ids]>15.)
            layers.append((ids,discount))
        pool=[]
        for i,(ids,cost) in enumerate(layers):
            local=cost.copy()
            if i:local-=.62*c.chain*np.isin(ids-1,layers[i-1][0])
            if i+1<len(layers):local-=.62*c.chain*np.isin(ids+1,layers[i+1][0])
            order=np.argsort(local,kind='stable')[:c.beam]
            pool.append((ids[order],cost[order]))
        back=[]
        score=pool[0][1]
        for (left,_),(right,nextcost) in zip(pool,pool[1:]):
            z=self.agreement(left,right,c)
            table=score[:,None]+z
            best=table.argmin(0)
            score=table[best,np.arange(len(right))]+nextcost
            back.append(best)
        end=[int(score.argmin())]
        for row in reversed(back):end.append(int(row[end[-1]]))
        take=np.array([k[0][i] for k,i in zip(pool,reversed(end))])
        A=np.r_[take[0],take+1];B=np.r_[take,take[-1]+1]
        if show:
            print(notation(group),''.join(self.t['hanzi'][a]+('' if a==b else '~'+self.t['hanzi'][b]) for a,b in zip(A,B)),flush=True)
        return A,B,X,Y,want

    def offsets(self,A,B,X,Y,want,c):
        # Solve one offset for each whole real pair. Pair slopes stay as
        # recorded. A data term and a soft register target bound the solution.
        n=len(A)
        shape=self.F+self.ratio[:,None]*c.reg if False else None
        da=np.column_stack([self.C[A,1]+self.ratio[A]*c.reg,self.relative[A]])
        db=np.column_stack([self.C[B,1]+self.ratio[B]*c.reg,self.relative[B]])
        if n==1:return np.zeros((1,2)),np.zeros((1,2))
        D=np.diff(np.eye(n-1),axis=0)
        mismatch=(da-db)[1:-1]
        target=Y[:,:16].mean(1)+want.reg*c.emphasis
        pose=(self.F[B[:-1]].mean(1)+self.F[A[1:]].mean(1))*.5+self.ratio[B[:-1]]*c.reg
        gain=(self.r[B[:-1],48]+self.r[A[1:],48])*.5
        correct=np.column_stack([.5*(target[:-1]+target[1:])-pose,.5*(want.prom[:-1]+want.prom[1:])*c.emphasis-gain])
        active=(A[1:-1]==B[1:-1])
        w=np.where(active,6.,1.)
        W=.64*np.eye(n-1)+D.T@(w[:,None]*D)
        rhs=D.T@(w[:,None]*mismatch)+.11*c.anchor*correct
        offset=solve(W,rhs,assume_a='pos')*c.balance
        offset[:,0]=offset[:,0].clip(-3.2,3.2)
        offset[:,1]=offset[:,1].clip(-4.,4.)
        return np.vstack([offset[0],offset]),np.vstack([offset,offset[-1]])

    def plan(self,words,c,show=False):
        for z,group in enumerate(bound(words)):
            A,B,X,Y,want=self.choose(group,c,show)
            L,R=self.offsets(A,B,X,Y,want,c)
            n=len(group)
            for i,(w,a,b) in enumerate(zip(group,A,B)):
                bias=X.weak[i]
                w['pair']=(a,b,L[i],R[i])
                w['expect']=Y[i]
                w['strong']=want.prom[i]
                w['arc_raise']=want.reg[i]
                tail=i+1==n
                gain=Y[i,48]+(.5*c.dynamic)*(self.r[a,48]+L[i,1]+self.r[b,48]+R[i,1])+want.prom[i]*c.emphasis
                w['target_db']=float(gain)
                w['gain_db']=float(gain+21.5)
                log_r=Y[i,49]+.5*c.length*(self.r[a,49]+self.r[b,49]).clip(-.68,.78)
                log_r+=c.emphasis*.072*want.prom[i]+c.pace*.17*(float(tail)-.4)
                log_o=Y[i,50]+c.length*np.clip(self.r[a,50],-.35,.42)
                dur=np.clip(np.exp(log_r),8.,82.)
                onset=np.clip(np.exp(log_o)-1.,2.,45.) if w['onset'] else 0.
                w['duration_ms']=5.*float(onset+dur)
                w['onset_ms']=5.*float(onset)
                f=np.array([self.C[a,0]+L[i,0],.5*(self.C[a,1]+L[i,0]+self.C[b,1]+R[i,0]),self.C[b,2]+R[i,0]])
                w['f0_3pt_st']=np.clip(c.spread*(f+c.emphasis*want.reg[i]),-11.,10.).tolist()
        return words

    def sample(self,u,j,k):
        # Align both voiced rime endpoints while retaining the measured
        # motion of the onset. The original controls never become excitation.
        c=u.control
        l,s,r=u.spans[j]
        row=self.t[k]
        a=int(row['start']);b=int(row['end']);m=a+int(row['split'])
        h=self.v.frames[a:b]
        levels=h['level'].astype(float)
        f=h['pitch'].astype(float)
        vv=(f>60.)&(levels>-43.)
        ix=np.flatnonzero(vv)
        valid=ix[ix>=m-a]
        where=np.flatnonzero(c.voiced[s:r])+s
        pos=np.arange(l,r)
        if len(valid)>=3 and len(where)>=3:
            xd=np.array([l-.5,s-.5,where[0],where[-1],r-.5])
            yd=np.array([a-.5,m-.5,valid[0]+a,valid[-1]+a,b-.5])
            moved=np.interp(pos,xd,yd)-a
        else:
            moved=np.interp(pos,[l-.5,s-.5,r-.5],[a-.5,m-.5,b-.5])-a
        moved=moved.clip(.0,len(f)-1)
        if len(ix):
            pitch=12.*np.log2(f[ix]/row['register'])
            stable=median_filter(pitch,3,mode='nearest')
            pitch=stable+(pitch-stable).clip(-1.3,1.3)
            p=np.interp(moved,ix,pitch.clip(-11.5,11.))
            cover=np.interp(moved,np.arange(len(h)),vv.astype(float))
        else:
            p=np.zeros(len(moved))
            cover=np.zeros(len(moved))
        db=np.interp(moved,np.arange(len(h)),levels.clip(-52.,-10.))
        return p,db,cover
    def paint(self,u,c):
        src=u.control
        v=src.voiced;f=src.f0_hz
        pos=np.arange(len(v))
        db=rms_db(src.log_env)
        st=np.interp(pos,pos[v],12.*np.log2(f[v]/238.))
        goal=st.copy();delta=np.zeros(len(f));wgt=np.zeros(len(f))
        residual=st-gf(st,1.5)
        air=np.zeros(len(f))
        left=0
        for i,(w,(l,s,r)) in enumerate(zip(u.units,u.spans)):
            a,b,L,R=w['pair']
            h=self.h
            A=self.sample(u,i,a)
            B=self.sample(u,i,b) if b!=a else A
            phase=((np.arange(l,r)-s+.5)/(r-s)).clip(0.,1.)
            right=.5-.5*np.cos(np.pi*np.clip((phase-.25)/.51,0.,1.))
            y=w['expect']
            pred=np.interp(phase,np.linspace(.0,1.,16),y[:16])
            p=(A[0]+L[0]+c.reg*self.ratio[a])*(1.-right)+(B[0]+R[0]+c.reg*self.ratio[b])*right
            prominence=c.emphasis*w['arc_raise']
            body=pred+c.contour*(p-pred)+prominence
            goal[l:r]=body*c.spread+c.pitch_shift
            delta_db=w['target_db']-np.percentile(db[l:r],75.)
            x=db[l:r]
            d=(A[1]-self.t['db'][a])*(1.-right)+(B[1]-self.t['db'][b])*right
            env=d-(x-np.percentile(x,75))
            on=np.arange(l,r)<s
            similar=self.features.kind[a]==kind(w['onset'])
            gain=np.where(on,.39 if similar else .0,1.)
            gain*=np.where(x<-38.,.0,1.)
            level=c.vol*np.clip(delta_db,-7.,7.)+c.local*gain*env.clip(-6.,6.)
            level[on]*=.74
            delta[l:r]=level
            wgt[l:r]=1.
            air[l:r]=1.-A[2]*(1.-right)-B[2]*right
        # Interpolate through unvoiced gaps before smoothing. Retain only
        # small source-dependent high-frequency deviations in the vowel.
        run=np.interp(pos,pos[v],goal[v])
        shift=gf(run,1.25)+c.phase*residual.clip(-1.15,1.15)
        f[v]=238.*np.exp2(shift[v].clip(-11.85,11.25)/12.)
        level=gf(delta,1.65)*np.clip((db+54.)/15.,.0,1.)
        src.log_env[:]+=DB*level[:,None]
        pressure=c.tilt*np.clip(gf(level,2.),-4.,4.)
        if c.tilt:
            tilt=np.log2(np.clip(FREQ,130.,7600.)/1100.)
            x=src.log_env
            q=rms_db(x)
            x+=DB*pressure[:,None]*tilt[None,:]
            x+=DB*(q-rms_db(x))[:,None]
        if c.color:
            ap=gf(air,1.8)
            src.bap[v,:4]=np.clip(src.bap[v,:4]+c.color*ap[v,None]*[.56,.47,.32,.15],.004,.82)
        return u

def build_arcs(v):
    h,P,G,M=build8(v)
    A=Arcs(v,h,M.d)
    return h,P,G,A
def deliver(P,G,A,txt,c=Air(),track=Track(lanczos=.93,native=.65,texture=.29),cfg=ParseCfg(),rate=1.,show=False):
    words=P.plan(plan(txt),cfg)
    A.plan(words,c,show=show)
    u=mixed(G,words,rate,track,bridge=c.revoice,render_fn=rime8)
    return A.paint(u,c)
def variations():
    return dict(arc=Air(),flow=Air(chain=3.46,anchor=.29,contour=1.,balance=1.,local=.51,reg=.61,dynamic=1.05),
           read=Air(chain=1.27,contour=.76,spread=1.12,reg=.38,dynamic=1.,anchor=.89,emphasis=.65,revoice=True,tilt=.14))
def runone(i,v,g,h):
    if not hasattr(g,'model8'):g.model8=build_arcs(v)
    h,P,G,A=g.model8
    return {key:deliver(P,G,A,text8(i),c) for key,c in variations().items()}
def demo():
    v=Voice();h,P,G,A=build_arcs(v)
    for i in [50,22,46,1,40,15,7,104,107,108,113,126,129,130,131,132,133,134]:
        t=text8(i)
        for tag,c in variations().items():
            u=deliver(P,G,A,t,c,show=tag=='arc' and i in [50,22,46,126])
            save8('bz_'+tag+'_'+str(i),u.control,v)
        print(i,t,flush=True)
if __name__=='__main__':demo()
