from exp5 import *
from exp5 import _neighbors,_F_END

@dataclass(frozen=True)
class Policy:
    beam:int=52
    source:float=1.
    tone:float=1.
    duration:float=.54
    coupler:float=1.
    contiguous:float=1.35
    guard:float=.0
    scalar:float=.0
    cut:float=1.
    shift:float=1.
    pitch:float=.48
    anchor:float=1.
    level:float=.32
    outer:float=.0
    blend:float=1.

@dataclass
class Edges:
    left:np.ndarray
    right:np.ndarray
    costs:np.ndarray
    kind:str

@dataclass
class Match:
    head:int
    tail:int
    incoming:float
    outgoing:float
    cost:float
    kind:str

class Graph:
    def __init__(self,voice):
        self.v=voice
        self.t=t=voice.tokens
        self.p=voice.penalties
        self.choices=defaultdict(list)
        self.forFinal=defaultdict(list)
        self.forOnset=defaultdict(list)
        self.pair=defaultdict(list)
        self.end=t['last']|(t['pause']>=35)
        self.start=t['initial']|(t['prev_pause']>=35)
        self.legal=np.flatnonzero(_neighbors(t[:-1],t[1:])&(t['pause'][:-1]<35))
        f=t['final'].tolist(); o=t['onset'].tolist()
        for k in self.legal:
            key=f[k],o[k+1],f[k+1]
            self.choices[key].append(k)
            self.pair[(f[k],o[k+1],f[k+1][:1])].append(k)
            self.forFinal[(_F_END.get(f[k],f[k]),o[k+1],f[k+1])].append(k)
            self.forOnset[(f[k],o[k+1])].append(k)
        for table in [self.choices,self.pair,self.forFinal,self.forOnset]:
            for key,value in table.items():table[key]=np.array(value,dtype=np.int32)
        self.inc=t['split'].astype(float)
        self.dur=(t['end']-t['start']).astype(float)
        self.len=self.dur-self.inc

    def single(self,w,ids,p,att):
        t=self.t[ids]
        target=np.clip(w['duration_ms']/5,14,88)
        onset=w['onset_ms']/5 if w['onset'] else 0.
        actual=self.dur[ids]
        # Favor the natural contour near the edge that will be retained.
        part=slice(0,2) if att else slice(1,3)
        st=np.asarray(w['f0_3pt_st'])
        cost=p.tone*((t['tone']!=w['tone'])*1.65+((t['tone']==5)!=(w['tone']==5))*.6)
        cost+=.32*np.abs(t['pitch'][:,part]-st[part]).mean(1)
        cost+=.27*(t['hanzi']!=w['hanzi'])+.52*(t['onset']!=w['onset'])
        cost+=.19*np.abs(t['db']+21.5-w['gain_db'])
        cost+=.11*np.abs(t['gain']-w['gain_db'])
        cost+=1.4*np.abs(np.log(actual/target))
        cost+=1.55*np.abs(np.log(np.maximum(5.,self.len[ids])/max(8.,target-onset)))
        cost+=.066*np.abs(self.inc[ids]-onset)
        cost+=2.5*np.maximum(0.,.56-t['voiced'])
        cost+=1.38*t['penalty']+1.18*self.p[ids]
        cost+=.36*np.abs(np.minimum(3,t['break']).astype(float)-min(3,w['prosodic_break']))
        cost+=.63*(self.start[ids] != w['_first'])+.93*(self.end[ids] != w['_last'])
        return cost

    def node(self,a,b,p):
        if a is None:
            tt=self.v.lookup[(b['onset'],b['final'])]
            cost=self.single(b,tt,p,True)
            cost+=2.8*~self.start[tt]
            l=tt;r=tt
            kind='entry'
        elif b is None:
            tt=self.v.lookup[(a['onset'],a['final'])]
            cost=self.single(a,tt,p,False)
            cost+=2.7*~self.end[tt]+.44*(self.t['punct'][tt]!=a['punct_after'])
            l=tt;r=tt
            kind='exit'
        else:
            key=a['final'],b['onset'],b['final']
            ids=self.choices.get(key)
            if ids is None or not len(ids):
                f=_F_END.get(a['final'],a['final'])
                ids=self.forFinal.get((f,b['onset'],b['final']))
                if ids is None or not len(ids):raise KeyError(key)
                kind='coda'
            else:kind='pair'
            l,r=ids,ids+1
            cost=self.single(a,l,p,False)*.45+self.single(b,r,p,True)*.70
            cost+=.25*(self.t['onset'][l]!=a['onset'])
            cost+=.15*(self.t['next_tone'][l]!=b['tone'])
        idx=np.argsort(cost,kind='stable')[:p.beam]
        return Edges(l[idx],r[idx],cost[idx]*p.source,kind)

    def view(self,ids,fractions):
        q=self.t[ids]
        s=q['start']+q['split']
        r=q['end']
        k=s[:,None]+np.rint((r-s-1)[:,None]*fractions).astype(int)
        sample=(k[:,:,None]+np.array([-3,-2,-1,0,1,2,3])).clip(s[:,None,None],r[:,None,None]-1)
        z=unpack(self.v.frames[sample.ravel()]).reshape((*sample.shape,-1))
        w=np.array([.05,.12,.2,.26,.2,.12,.05])
        pitch=z[:,:,:,0]
        v=pitch>60
        st=12.*np.log2(np.maximum(pitch,52.)/q['register'][:,None,None])
        occ=(v*w).sum(2)
        ht=(v*st*w).sum(2)/np.maximum(occ,.012)
        features=np.concatenate([z[:,:,:,9:37]*np.r_[np.full(12,.093),np.full(16,.059)],z[:,:,:,1:2]*.17,
                                 np.where(v,st,ht[:,:,None])[:,:,:,None]*.19,z[:,:,:,2:5]*.86,v[:,:,:,None]*2.6],axis=3)
        value=np.einsum('idjk,j->idk',features,w)
        slope=np.einsum('idjk,j->idk',features,[-.11,-.2,-.19,0.,.19,.2,.11])
        # Favor material that has enough room and a stable vowel.
        risk=1.95*(1.-occ)+.54*np.linalg.norm(slope[:,:,:28],axis=2)
        risk+=.85*np.maximum(0.,1.-(r-s)[:,None]/12.)
        risk+=.12*np.maximum(-28.-np.einsum('idj,j->id',z[:,:,:,1],w),0.)
        return np.concatenate([value,.90*slope],2),risk

    def links(self,prev,cur,w,p):
        a,b=prev.right,cur.left
        pos=.52+p.cut*np.array([-.235,-.122,.0,.122,.235])
        same=a[:,None]==b[None,:]
        if cur.kind=='coda':
            xa=np.clip(.68+p.cut*np.array([-.08,-.04,0,.06,.12]),.58,.8)
            xb=xa+.045
        else:xa=xb=pos
        left,lbad=self.view(a,xa)
        right,rbad=self.view(b,xb)
        f=len(pos)
        c=cdist(left.reshape(len(a)*f,-1),right.reshape(len(b)*f,-1)).reshape(len(a),f,len(b),f)
        n1=self.len[a,None,None,None]*xa[None,:,None,None]
        n2=self.len[b][None,None,:,None]*(1.-xb[None,None,None,:])
        expect=max(9.,(w['duration_ms']-w['onset_ms'])/5.)
        off=1.12*np.abs(np.log((n1+n2)/expect))
        # In the same rime, an exact common token allows no cut.
        fcost=(c+p.guard*(lbad[:,:,None,None]+rbad[None,None,:,:])*.52+
               3.2*np.abs(xa[:,None]-xb)[None,:,None,:]+.9*np.abs(xa[None,:,None,None]-.5))
        val=(p.coupler*fcost+off*.78).transpose(0,2,1,3).reshape(len(a),len(b),-1)
        best=val.argmin(2)
        cost=val.min(2)
        cost[same]=-p.contiguous
        return cost,xa[best//f],xb[best%f]

    def route(self,units,p):
        for i,w in enumerate(units):
            w['_first']=i==0
            w['_last']=i+1==len(units)
        edges=[self.node(a,b,p) for a,b in zip([None]+units,units+[None])]
        back=[]
        prior=edges[0].costs
        for w,a,b in zip(units,edges,edges[1:]):
            cost= self.links(a,b,w,p)
            joint=prior[:,None]+cost[0]
            k=joint.argmin(0)
            prior=joint[k,np.arange(len(k))]+b.costs
            back.append((k,cost))
        j=prior.argmin()
        result=[]
        for i in range(len(units)-1,-1,-1):
            opts,(d,pa,pb)=back[i]
            k=opts[j]
            a,b=edges[i:i+2]
            result.append(Match(int(a.right[k]),int(b.left[j]),float(pa[k,j]),float(pb[k,j]),float(d[k,j]),b.kind))
            j=k
        return result[::-1]
