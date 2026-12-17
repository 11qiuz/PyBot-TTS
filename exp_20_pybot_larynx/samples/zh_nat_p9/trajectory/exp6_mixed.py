"""Allow a cut at a consonant boundary OR in a stable vowel, or no cut.
For Mandarin, keep the onset and attack of a given rime indivisible.
"""
from exp6_speaker import *
from exp5 import _DEFAULT,_F_END,_neighbors,_silence,_fade,_blend,_stretch
from tools.naturalness.zh_p9_trajectory import _ON_GROUP,_syllable,_split_phone
from scipy.spatial.distance import cdist

@dataclass(frozen=True)
class Mix(Policy):
    beam:int=46
    tone:float=.85
    source:float=1.
    duration:float=.78
    coupler:float=1.30
    contiguous:float=1.25
    guard:float=.82
    shift:float=1.
    pitch:float=.77
    level:float=.41
    blend:float=.76
    seam:float=1.10
    neighbor:float=1.92
    coda:float=1.
    unvoiced:float=1.
    strictness:float=1.
    unify:float=.5
    cross:float=.35
    joincost:float=1.
    final_cost:float=1.
    control:float=.0

@dataclass
class Choices:
    ids:np.ndarray
    cost:np.ndarray
    size:int=0

class MixGraph(Graph):
    def __init__(self,v):
        super().__init__(v)
        self.final=defaultdict(list)
        for key,ids in v.lookup.items():
            self.final[key[1]].extend(ids)
        for key,ids in self.final.items():
            self.final[key]=np.sort(np.array(ids,dtype=np.int32))
        self.left=np.r_[False,_neighbors(self.t[:-1],self.t[1:])] & (self.t['prev_pause']<35.)
        self.right=np.r_[_neighbors(self.t[:-1],self.t[1:]),False] & (self.t['pause']<35.)
        self.group=np.array([_ON_GROUP.get(k,5) for k in self.t['onset']])
        self.family=np.array([_F_END.get(k,k) for k in self.t['final']])
        self.who=self.t['uid']//10000
        self.uid=self.t['uid']
    def candidates(self,group,p):
        t=self.t;heads=[];tails=[]
        for i,w in enumerate(group):
            a=group[i-1] if i else None
            b=group[i+1] if i+1<len(group) else None
            w['_first']=a is None;w['_last']=b is None
            ids=self.v.lookup.get((w['onset'],w['final']))
            if ids is None:
                ids=_split_phone(self.v,w)
            head=.66*self.single(w,ids,p,True)
            if a:
                off=self.left[ids]
                head+=.18*(t['prev_final'][ids]!=a['final'])+.45*~off
                same=(t['prev_final'][ids]==a['final'])&off
                priority=1.*same+.6*same*(t['onset'][np.maximum(ids-1,0)]==a['onset'])
            else:
                head+=1.8*~self.start[ids]
                priority=.35*self.start[ids]
            if b:
                priority+=.8*(t['next_onset'][ids]==b['onset'])*self.right[ids]
                priority+=.7*(t['final'][np.minimum(ids+1,len(t)-1)]==b['final'])*self.right[ids]
            else:
                priority+=.72*self.end[ids]
            ranking=np.argsort(head-priority,kind='stable')[:p.beam]
            ids=ids[ranking]
            heads.append(Choices(ids,p.source*head[ranking],len(ids)))
            finals=self.final[w['final']]
            tail=.44*self.single(w,finals,p,False)
            if b:
                r=np.minimum(finals+1,len(t)-1)
                off=self.right[finals]
                group_ok=self.group[r]==_ON_GROUP[b['onset']]
                same=(t['onset'][r]==b['onset'])&off
                pair=same&(t['final'][r]==b['final'])
                next_voice=kind(b['onset'])==1
                tail+=.24*~off
                bias=.45*off*group_ok+1.1*same+(3.8 if next_voice else 2.6)*pair
            else:
                tail+=p.final_cost*(1.8*~self.end[finals]+.24*(t['punct'][finals]!=w['punct_after']))
                bias=.31*self.end[finals]
            keep=np.argsort(tail-bias,kind='stable')[:p.beam]
            chosen=finals[keep]
            add=ids[~np.isin(ids,chosen)]
            choice=np.concatenate((chosen,add))
            tails.append(Choices(choice,p.source*tail[np.searchsorted(finals,choice)],len(choice)))
        return heads,tails
    def middle(self,a,b,w,p):
        left=Edges(a.ids,a.ids,None,'in')
        right=Edges(b.ids,b.ids,None,'out')
        cost,xa,xb=super().links(left,right,w,p)
        if p.unify:
            cost+=p.unify*(self.who[a.ids,None]!=self.who[b.ids][None,:])
        return cost,xa,xb
    def edge(self,a,b,first,next_,p):
        t=self.t
        i=a.ids
        j=b.ids
        x,y=t['right'][i],t['left'][j]
        after=np.minimum(i+1,len(t)-1)
        before=np.maximum(j-1,0)
        real=(i[:,None]+1==j[None,:])&self.right[i,None]
        level=np.abs(x[:,2:3]-y[None,:,2])
        color=cdist(x[:,3:],y[:,3:])/14.
        voice=np.abs(x[:,1:2]-y[None,:,1])
        across=np.minimum(x[:,1:2],y[None,:,1])
        low=(x[:,2:3]<-32.) & (y[None,:,2]<-32.)
        tag=kind(next_['onset'])
        active=tag==1
        onset=_ON_GROUP[next_['onset']]
        coda=_F_END.get(first['final'],first['final'])
        match_left=(t['onset'][after]==next_['onset']) & self.right[i]
        match_right=(t['final'][before]==first['final']) & self.left[j]
        quality=(.66*(1. if active else p.unvoiced))*(color+.074*level+2.2*voice)
        # Lower risk at a stop closure or during sustained noise.
        quality*=1.-.67*low
        quality+=.68*(self.group[after]!=onset)[:,None]
        quality+=.56*(self.family[before]!=coda)[None,:]
        bad_left=(~match_left).astype(float)
        bad_right=(~match_right).astype(float)
        quality+=(.65 if active else .29)*(bad_left[:,None]+bad_right[None,:])
        quality+=.54*(~self.right[i])[:,None]+.55*(~self.left[j])[None,:]
        quality+=.21*(self.who[i,None]!=self.who[j][None,:])
        quality+=p.strictness*((1.35 if active else .37)+across*.65)
        cost=np.where(real,-p.neighbor,p.seam*quality)
        return cost
    def route(self,group,p):
        A,B=self.candidates(group,p)
        states=A[0].costs if hasattr(A[0],'costs') else A[0].cost
        trace=[]
        for i,(head,tail,w) in enumerate(zip(A,B,group)):
            if i:
                jump=self.edge(B[i-1],head,group[i-1],w,p)
                chain=states[:,None]+jump
                h=chain.argmin(0)
                states=chain[h,np.arange(len(h))]+head.cost
            else:h=None
            d,a,b=self.middle(head,tail,w,p)
            chain=states[:,None]+d
            k=chain.argmin(0)
            states=chain[k,np.arange(len(k))]+tail.cost
            trace.append((h,k,d,a,b))
        j=states.argmin()
        path=[]
        next_id=None
        for i in reversed(range(len(group))):
            h,k,d,a,b=trace[i]
            l=k[j]
            left=A[i].ids[l]
            right=B[i].ids[j]
            tag='end' if next_id is None else ('cont' if next_id==right+1 and self.right[right] else 'change')
            path.append(Match(int(left),int(right),float(a[l,j]),float(b[l,j]),float(d[l,j]),tag))
            j=h[l] if i else 0
            next_id=left
        return path[::-1]

def smooth_join(a,b,o):
    if o in ('','m','n','l','r'):
        _blend(a,b)
        return
    n=min(5,len(b)//2,len(a)//2)
    if not n:return
    # Keep closures, high-frequency bursts, aspiration, and their relative timing.
    if max(a[-1,1],b[0,1])<-35. or min(a[-1,1],b[0,1])<-41.:
        return
    if a[-1,0]>60 and b[0,0]>60:_blend(a,b);return
    if a[-1,0]<60 and b[0,0]<60:_blend(a,b);return

def mixed(g,units,rate,p=Mix(),bridge=True,render_fn=rime):
    v=g.v
    parts=[_silence(9)];frames=9
    ids=[];spans=[];matches=[];marks=[]
    for group in bound(units):
        route=g.route(group,p)
        for j,(w,s) in enumerate(zip(group,route)):
            if 'onset_from' in w:
                x,k=_syllable(v,s.head,w,replace(_DEFAULT,rate=rate,duration_mix=p.duration))
                mark=None
            else:x,k,mark=render_fn(v,w,s,p,rate)
            if not j:_fade(x,True)
            elif route[j-1].kind=='change':smooth_join(parts[-1],x,w['onset'])
            if j+1==len(group):_fade(x,False)
            parts.append(x)
            ids.append(s.head)
            spans.append((frames,frames+k,frames+len(x)))
            matches.append(s)
            marks.append(None if mark is None else frames+mark)
            frames+=len(x)
        pause=10 if group[-1] is units[-1] else max(1,round(group[-1]['pause_after_ms']/5./rate))
        parts.append(_silence(pause));frames+=pause
    c=decode(np.concatenate(parts))
    if bridge:bridge_vowels(c,spans)
    u=Utterance(units,np.asarray(ids),spans,c)
    u.joins=matches
    u.marks=marks
    return u

def diagnose(u):
    return dict(whole=round(np.mean([m.head==m.tail for m in u.joins]),2),
                kept=round(np.mean([m.kind=='cont' for m in u.joins if m.kind!='end']),2),
                splices=sum(m.kind=='change' for m in u.joins))
def methods():
    return dict(mix=Mix(),flow=Mix(seam=2.35,neighbor=3.2,coupler=1.16,source=.89,guard=.9,blend=.62),
                crisp=Mix(seam=1.,neighbor=1.6,coupler=1.64,source=1.45,guard=1.18,unify=1.35,blend=.52))
def demo(b,g,h,m,y,txt):
    c=suite()['long']
    units=repair(plan(txt));m.plan(units,c)
    R={}
    for tag,p in methods().items():
        u=mixed(g,units,y.cadence.rate(1.),p)
        m.paint(u,c)
        R[tag]=expressive(u,y)
        if txt==textset()[4]:print(tag,diagnose(u),' '.join('%s%d%s%d%s'%(w['hanzi'],w['tone'],'~' if k.head!=k.tail else '_',b.tokens[k.head]['tone'],'>' if k.kind=='cont' else '|') for w,k in zip(u.units,u.joins)),flush=True)
    return R
if __name__=='__main__':
    trial(SPEAKERS[:2],[0,4,7,8,13,26,30],demo,MixGraph)
