"""A Mandarin unit index with original boundary identities and a reduced readout."""
import numpy as np
from scipy.spatial.distance import cdist
import weave
from weave import Cut, limits, st, end, family
import zstandard as zstd
from functools import lru_cache
from pathlib import Path
import json

BINS=np.array([3,5,7,9,11,14,17,20,24,28,32,37,43,50,59,69,82,96,120,150])
TYPE=np.dtype([('hz','<f2'),('level','<f2'),('db','u1',201),('noise','u1',41)])
CUTS=np.array([-12,-8,-5,-3,-1,0,1,3,5,8,11])
def bands():
    # Same perceptual axis as the 72-band pressure projection, plus all search bins.
    return np.unique(np.r_[BINS,np.rint(1700*np.expm1(np.linspace(0,np.log1p(12000/1700),72))/60).astype(int),0,200])

class SearchView:
    def __init__(self,db):self.db=db
    def __getitem__(self,idx):return self.db.hot[idx]
    def __len__(self):return len(self.db.hot)

def interp(x,grid):
    if len(grid)==201:return x
    p=np.arange(201)
    i=np.searchsorted(grid,p,side='right').clip(1,len(grid)-1)
    w=(p-grid[i-1])/(grid[i]-grid[i-1])
    return np.rint(x[:,i-1]*(1-w)+x[:,i]*w).clip(0,255).astype('u1')

HOT=np.dtype([('hz','<f2'),('level','<f2'),('db','u1',20)])
class Table:
    def __init__(self,root):
        root=Path(root)
        spec=json.loads((root/'grid.json').read_text('utf8'))
        self.grid=np.array(spec['bins'])
        n=spec['frames']
        self.hot=np.frombuffer(zstd.ZstdDecompressor().decompress((root/'search.zst').read_bytes(),
                          max_output_size=n*HOT.itemsize),HOT,count=n)
        self.off=np.load(root/'offsets.npy',allow_pickle=False)
        self.f=(root/'bands.zst').open('rb')
        self.read_block=lru_cache(maxsize=16)(self._read)
    def _read(self,i):
        a,b,x,y=self.off[i]
        self.f.seek(x)
        c=self.f.read(y-x)
        width=len(self.grid)-len(BINS)
        raw=np.frombuffer(zstd.ZstdDecompressor().decompress(c,max_output_size=(b-a)*(width+41)),dtype='u1').reshape(b-a,-1)
        hot=self.hot[a:b]
        out=np.empty(b-a,TYPE)
        out['hz']=hot['hz']
        out['level']=hot['level']
        short=np.empty((b-a,len(self.grid)),dtype='u1')
        join=np.isin(self.grid,BINS)
        short[:,join]=hot['db']
        short[:,~join]=raw[:,:width]
        out['db']=interp(short,self.grid)
        out['noise']=raw[:,width:]
        return out
    def __getitem__(self,idx):
        if not isinstance(idx,slice):return self.hot[idx]
        i=np.searchsorted(self.off[:,1],idx.start,side='right')
        a,b=self.off[i,:2]
        if not (a<=idx.start<idx.stop<=b):raise IndexError('bad range in trajectory')
        return self.read_block(i)[idx.start-a:idx.stop-a]
    def __len__(self):return len(self.hot)
    def close(self):
        self.read_block.cache_clear()
        self.f.close()

class Graph(weave.Graph):
    def __init__(self,root,db=None):
        root=Path(root)
        self.opt=weave.Options()
        self.corpus='bz'
        self.db=db if db is not None else Table(root)
        with np.load(root/'index.npz',allow_pickle=False) as z:
            for k in ('t','quality','lower','upper','canleft','canright','left','right','nextf','nextr','orig'):
                setattr(self,k,z[k])
        t=self.t
        self.register=np.full(len(t),246.)
        self.initial=t['initial']|(t['prev_pause']>=35)
        self.last=t['last']|(t['pause']>=35)
        self.total=t['end']-t['start']
        self.ri=self.total-t['split']
        self.end=np.array([end(f) for f in t['prev_final']])
        self.family=np.array([family(o) for o in t['next_onset']])
        self.index={}
        for i,(o,f)in enumerate(zip(t['onset'].tolist(),t['final'].tolist())):
            self.index.setdefault((o,f),[]).append(i)
        self.index={k:np.array(v,dtype=int) for k,v in self.index.items()}
        self.sentences={s:set(v) for s,v in json.loads((root/'exclude.json').read_text('utf8')).items()}
        self.fallbacks=[]
    def candidates(self,p,i,blocked):
        try:return super().candidates(p,i,blocked)
        except ValueError as exc:
            if not blocked or 'No eligible candidate' not in str(exc):raise
            w=p.words[i]
            key=w['onset'],w['final']
            if key not in self.index:raise
            self.fallbacks.append((i,*key))
            self.index.pop(key)
            try:return super().candidates(p,i,blocked)
            finally:
                self.index[key]=np.flatnonzero((self.t['onset']==key[0]) & (self.t['final']==key[1]))
    def features(self,idx,block):
        lo=self.lower[block.rows]
        hi=self.upper[block.rows]-1
        # Sort the union of offsets. Adjacent cuts use many of the same observations.
        offsets,back=np.unique((CUTS[:,None]+[-3,-1,0,2]).ravel(),return_inverse=True)
        n=len(idx)
        at=(idx[None,:]+offsets[:,None]).clip(lo,hi)
        a=self.db[at.ravel()]
        db=a['db']
        lev=a['level'].astype(float)+np.tile(block.gain,len(offsets))
        hz=a['hz'].astype(float)
        v=hz>0
        shape=(db*.5-144-a['level'][:,None]).clip(-57,-8)
        shape-=shape.mean(1,keepdims=True)
        voiced=np.where(v,st(hz)+np.tile(block.adj,len(offsets)),0.)
        conf=np.clip((lev+54)/24,.08,1.)
        x=np.column_stack([np.maximum(lev,-55)/5,conf[:,None]*shape/(8*np.sqrt(10)),v*1.85,voiced*.32])
        q=x.reshape(len(offsets),n,-1)[back.reshape(-1,4)]
        return np.concatenate([.53*(q[:,1]+q[:,2]),.37*(q[:,3]-q[:,0])],axis=2)
    def join(self,p,i,A,B):
        t=self.t
        ar=A.rows
        br=B.rows
        an,bn=p.words[i:i+2]
        w=bn['onset']
        f=an['final']
        same=(self.orig[ar,None]+1==self.orig[br][None,:])&self.canright[ar,None]
        best=np.full(same.shape,np.inf)
        time=np.zeros(same.shape,dtype=int)
        x=self.features(A.right,A)
        y=self.features(B.left,B)
        for j,cut in enumerate(CUTS):
            if cut<0:
                okA=self.ri[ar]>=-2*cut+2
                okB=self.canleft[br]&(self.left[br]>=-2*cut+2)
                okB&=(t['prev_final'][br]==f)|((self.end[br]==end(f)) & (cut>=-5))
            elif cut>0:
                okA=self.canright[ar]&(t['next_onset'][ar]==w)
                if w:
                    okA&=self.right[ar]>=cut+1
                    okB=t['split'][br]>=cut+1
                else:
                    okA&=(self.nextf[ar]==bn['final']) & (self.nextr[ar]>=2*cut+2)
                    okB=self.ri[br]>=2*cut+2
            else:
                okA=np.ones(len(ar),bool)
                okB=np.ones(len(br),bool)
            if not okA.any() or not okB.any():continue
            a,b=np.flatnonzero(okA),np.flatnonzero(okB)
            d=cdist(x[j,a],y[j,b],'sqeuclidean')
            z=.78*np.sqrt(d+.01)+.06*d+.065*abs(cut)
            u,v=np.nonzero(z<best[np.ix_(a,b)])
            best[a[u],b[v]]=z[u,v]
            time[a[u],b[v]]=cut
        best[same]=0
        time[same]=0
        return Cut(best,time,same)
    def close(self):self.db.close()
