"""Learn joint energy, timing and register on TRAIN using explicit acoustic tables."""
from exp8_arc import *
from scipy.sparse import coo_matrix,diags
from scipy.linalg import solve
from scipy.ndimage import gaussian_filter1d
class AccentData(ProsodyData):
    def expand(self):
        n=len(self.tone)
        idx=np.arange(n)
        def groups(k):
            front=self.start|(self.before_brk>=k)
            last=self.end|(self.bg>=k)
            previous=np.maximum.accumulate(np.where(front,idx,0))
            next_=np.minimum.accumulate(np.where(last,idx,n-1)[::-1])[::-1]
            a=np.minimum(idx-previous,6);b=np.minimum(next_-idx,6)
            return a,b,np.minimum(7,next_-previous+1)
        self.wl,self.wr,self.wn=groups(1)
        self.fl,self.fr,self.fn=groups(2)
        self.families=np.array([family(ch) for ch in self.hanzi])
        self.head=np.minimum(self.wl,2)*3+np.minimum(self.wr,2)
        self.foot=np.minimum(self.fl,4)*5+np.minimum(self.fr,4)
        self.consonant=np.array([1 if o in 'bdg' and o else 2 if o and o in 'ptk' else
          3 if o in ('zh','j','z') else 4 if o in ('ch','q','c') else
          5 if o in ('f','s','x','h','sh') else 6 if o in ('l','m','n','r') else 7 for o in self.onset])
        self.nxt=np.where(self.end,0,np.roll(self.consonant,-1))
        self.last_type=np.where(self.end,0,np.roll(self.weak.astype(int)+1,-1))
        return self
    def terms(self):
        yield from super().terms()
        self.expand()
        t=self.tone
        C=self.consonant
        yield 'id',self.hanzi,1.14
        yield 'next character',np.where(self.end,'$',np.roll(self.hanzi,-1)),.82
        yield 'previous character',np.where(self.start,'^',np.roll(self.hanzi,1)),.81
        yield 'class',self.families,1.63
        yield 'previous class',np.where(self.start,'^',np.roll(self.families,1)),1.12
        yield 'next class',np.where(self.end,'$',np.roll(self.families,-1)),1.22
        yield 'type pair',np.char.add(np.char.add(self.families,'/'),t.astype('U1')),1.25
        yield 'class and left/right',np.char.add(np.char.add(self.families,'/'),self.head.astype('U1')),1.
        yield 'word length',self.wn,1.12
        yield 'position in word',self.head,1.57
        yield 'position word and tone',t*10+self.head,1.12
        yield 'foot length',self.fn,1.17
        yield 'position in foot',self.foot,1.32
        yield 'maximum foot length',np.minimum(3,self.fl)*100+np.minimum(self.fr,3)*10+t,.9
        yield 'kind',C,1.
        yield 'before coda',self.nxt,1.9
        yield 'closing class',self.nxt*10+t,1.58
        yield 'closure and ending',self.nxt*10+self.bg,1.42
        yield 'phonetic context',C*10+self.nxt,.82
        yield 'voiced after tone',self.nxt*100+t*10+self.next,1.03
        yield 'voiced before tone',C*100+t*10+self.prev,1.03
        yield 'after weight',self.last_type*10+self.bg,1.12
        yield 'final tone and word length',self.bg*100+self.head*10+t,.67
        yield 'articulation',np.char.add(self.final,C.astype('U1')),.90
        yield 'after articulation',np.char.add(self.final,self.nxt.astype('U1')),.90
        yield 'tail',np.char.add(self.final,self.bg.astype('U1')),.72

N_ON=12
N_VO=24
N=N_ON+N_VO
PEAK=51
EFFORT=slice(52,52+N)
VOICING=slice(52+N,52+2*N)
PERIOD=slice(52+2*N,52+3*N)
BRIGHT=slice(52+3*N,52+4*N)
def features(frames,t):
    left=t['start'];split=t['start']+t['split'];finish=t['end']
    def segment(a,b,n):
        return a[:,None]+np.floor(np.maximum(0,b-a)[:,None]*(np.arange(n)+.5)[None,:]/n).astype(int)
    k=np.column_stack([segment(left,split,N_ON),segment(split,finish,N_VO)])
    k=np.maximum(left[:,None],np.minimum(finish[:,None]-1,k))
    z=frames[k]
    db=z['level'].astype(float)
    v=z['pitch']>60.
    air=z['bap'][:,:,0].astype(float)/255.
    peak=np.percentile(db[:,N_ON:],90,axis=1)
    slope=z['shape'][:,:,0].astype(float)*.44
    slope-=np.mean(slope[:,N_ON:],axis=1,keepdims=True)
    E=gf(db.clip(-58.,-7.),.76,axis=1)-t['db'][:,None]
    return np.column_stack([peak,E.clip(-30.,10.),v.astype(float),air,slope.clip(-26.,26.)])
class JointModel:
    def __init__(self,v,h):
        path=AREA8/'joint_v3.npz'
        self.train=X=AccentData.learned(h)
        self.keys=[]
        if not path.exists():
            self.fit(v,h,path)
        with np.load(path,allow_pickle=False) as z:
            self.weights=z['weights'];self.pred=z['pred']
            self.values=z['truth']
            self.keys=[z[k].tolist() for k in sorted(z.files) if k.startswith('var')]
        self.resid=self.values-self.pred
        self.table=[];offset=0
        for keys in self.keys:
            self.table.append({k:offset+j for j,k in enumerate(keys)})
            offset+=len(keys)
        self.train.expand()
        self.meta=offset
    def fit(self,v,h,path):
        y,bias=Estimate.targets(None,h)
        aux=np.concatenate([features(v.frames,h.t[i:i+5120]) for i in range(0,len(h.t),5120)])
        y=np.column_stack([y,aux])
        w=np.maximum(.4,bias)
        n=len(h.t);keys={};rows=[];cols=[];values=[];begin=0
        for i,(name,value,weight) in enumerate(self.train.terms()):
            idx,inv,count=np.unique(value,return_inverse=True,return_counts=True)
            low=20 if 'character' in name else 12 if name=='id' else 2
            take=count>=low
            lookup=np.cumsum(take)-1
            keep=take[inv]
            keys['var%03d'%i]=idx[take]
            rows.append(np.flatnonzero(keep));cols.append(begin+lookup[inv[keep]])
            values.append(np.full(np.count_nonzero(keep),weight))
            begin+=np.count_nonzero(take)
        print('matrix',n,begin,y.shape,flush=True)
        mat=coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),shape=(n,begin)).tocsr()
        del rows,cols,values
        X=mat.multiply(w[:,None])
        cov=(mat.T@X).toarray()
        cov.flat[::begin+1]+=74.
        rhs=X.T@y
        print('solve',flush=True)
        W=solve(cov,rhs,assume_a='pos',overwrite_a=True)
        print('pred',flush=True)
        pred=mat@W
        np.savez(path,weights=W.astype('f'),pred=pred.astype('f'),truth=y.astype('f'),**keys)
    def apply(self,x):
        z=AccentData(x.tone,x.onset,x.final,x.hanzi,x.bg,x.start,x.end,x.pos,x.tail,x.punct)
        return Estimate.apply(self,z)

if __name__=='__main__':
    v=Voice();h=Phrase(v);p=Scan(v,limit=0)
    J=JointModel(v,h)
    print('done',J.weights.shape,flush=True)
    for i in [50,22,46]:
        for words in bound(p.plan(plan(text8(i)))):
            Y=J.apply(AccentData.phrase(words))
            print(notation(words))
            print(np.rint(np.column_stack([Y[:,[4,12,48,51]],np.exp(Y[:,49]),np.exp(Y[:,50])-1,(Y[:,VOICING][:,N_ON:]>.5).sum(1)])).astype(int))
