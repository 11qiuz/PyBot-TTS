"""Decode only the short windows actually used in the selected path."""
import numpy as np
from functools import lru_cache
from compact import BINS,TYPE,Table,interp
import zstandard as zstd
class Windows(Table):
    def __init__(self,root):
        super().__init__(root)
        self.decoder=zstd.ZstdDecompressor()
        self.join=np.isin(self.grid,BINS)
        self.width=len(self.grid)-len(BINS)
        if not np.array_equal(self.grid[self.join],BINS):raise ValueError('unexpected speech bands')
        p=np.arange(201)
        self.ix=np.searchsorted(self.grid,p,side='right').clip(1,len(self.grid)-1)
        self.r=(p-self.grid[self.ix-1])/(self.grid[self.ix]-self.grid[self.ix-1])
        self.l=1-self.r
    def _read(self,i):
        a,b,x,y=self.off[i]
        self.f.seek(x)
        c=self.f.read(y-x)
        n=(b-a)*(self.width+41)
        blob=self.decoder.decompress(c,max_output_size=n)
        if len(blob)!=n:raise ValueError('invalid frame count')
        return np.frombuffer(blob,np.uint8).reshape(b-a,-1)
    def __getitem__(self,idx):
        if not isinstance(idx,slice):return self.hot[idx]
        i=np.searchsorted(self.off[:,1],idx.start,side='right')
        a,b=self.off[i,:2]
        if not(a<=idx.start<idx.stop<=b)or idx.step not in (1,None):raise IndexError('bad range in trajectory')
        cold=self.read_block(i)[idx.start-a:idx.stop-a]
        hot=self.hot[idx]
        n=len(hot)
        out=np.empty(n,TYPE)
        out['hz']=hot['hz']
        out['level']=hot['level']
        short=np.empty((n,len(self.grid)),dtype='u1')
        short[:,self.join]=hot['db']
        short[:,~self.join]=cold[:,:self.width]
        out['db']=np.rint(short[:,self.ix-1]*self.l+short[:,self.ix]*self.r)
        out['noise']=cold[:,self.width:]
        return out
