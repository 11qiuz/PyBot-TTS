"""Bounded interpolation. Preserve every exceptional scalar at its source precision."""
import numpy as np
from scipy.interpolate import CubicSpline
from functools import lru_cache
import compact,native
from pathlib import Path
import zstandard as zstd,struct
JOIN=compact.BINS
AUX=np.setdiff1d(np.arange(0,201,4),JOIN)
BAND=np.r_[JOIN,AUX]
W=len(AUX)
@lru_cache(None)
def kernel():
    idx=BAND.argsort()
    return np.ascontiguousarray(CubicSpline(BAND[idx],np.eye(len(idx))[:,idx],axis=1,bc_type='natural')(np.arange(201)))
def quant(x):
    z=np.empty((len(x),W+11),'u1')
    z[:,:W]=np.rint(x['db'][:,AUX]*.5).clip(0,127).astype('u1')
    z[:,W:]=x['noise'][:,::4]
    return z
def decode(hot,cold):
    y=np.empty(len(hot),compact.TYPE)
    y['hz']=hot['hz']
    y['level']=hot['level']
    sample=np.column_stack([hot['db'],2*cold[:,:W]])
    y['db']=np.rint(sample.astype(float)@kernel()).clip(0,255).astype('u1')
    y['noise']=np.rint(native.rowinterp(cold[:,W:],np.arange(41)[None,:]/4)).clip(0,255).astype('u1')
    return y
def encode(x,hot):
    raw=quant(x)
    y=decode(hot,raw)
    # A reconstruction error approaching a factor two in amplitude is stored exactly.
    exceptions=np.flatnonzero(abs(y['db'].astype('i2')-x['db'])>12).astype('<u4')
    db=x['db'].ravel()[exceptions]
    d=raw[:,0:W].copy()
    raw[:,1:W]-=d[:,:-1]
    raw[:,2:W]-=d[:,1:-1]-d[:,:-2]
    return struct.pack('<I',len(db))+exceptions.tobytes()+db.tobytes()+raw.T.copy().tobytes()
def unpack(hot,c):
    n=struct.unpack_from('<I',c)[0]
    index=np.frombuffer(c,dtype='<u4',count=n,offset=4)
    db=np.frombuffer(c,dtype='u1',count=n,offset=4+4*n)
    z=np.frombuffer(c,dtype='u1',offset=4+5*n).reshape(W+11,len(hot)).T.copy()
    np.cumsum(z[:,1:W],axis=1,dtype='u1',out=z[:,1:W])
    np.cumsum(z[:,:W],axis=1,dtype='u1',out=z[:,:W])
    result=decode(hot,z)
    result['db'][index//201,index%201]=db
    return result
class Table(compact.Table):
    def _read(self,i):
        a,b,x,y=self.off[i]
        self.f.seek(x)
        data=self.f.read(y-x)
        z=zstd.ZstdDecompressor().decompress(data,max_output_size=8<<20)
        return unpack(self.hot[a:b],z)
