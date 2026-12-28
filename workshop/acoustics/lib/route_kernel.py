"""Shape-checked CPU kernels for the existing two-pass phonetic shortlist and motion graph."""
from pathlib import Path
import os,ctypes as ct
import numpy as np
_dll=ct.CDLL(str(Path(__file__).with_name('routes.dll'if os.name=='nt'else'routes.so')))
def _bind(name,types,result=None):
    f=getattr(_dll,'rx_'+name)
    table={'n':ct.c_int32}
    for k,t in zip('ifd',(np.int32,np.float32,np.float64)):
        table[k]=np.ctypeslib.ndpointer(dtype=t,flags=('C_CONTIGUOUS','ALIGNED'))
    f.argtypes=[table[s]for s in types]
    f.restype=result
    return f
_assign=_bind('assign','nnffffff')
_prefix=_bind('prefix','nnfid')
_suffix=_bind('suffix','nnnfidiffff')
_transit=_bind('transit','nnniiffddf')
_decode=_bind('decode','nnffiffi',ct.c_float)
def _bound(*dims):
    c=1
    for v in dims:
        c*=int(v)
        if v<1 or c>400000000:raise ValueError('invalid route extent')
def _a(x,dtype,shape=None):
    a=np.require(x,dtype=dtype,requirements='CA')
    if shape is not None and a.shape!=shape:raise ValueError((a.shape,shape))
    _bound(*a.shape)
    return a
def _i(a,shape=None):return _a(a,np.int32,shape)
def _f(a,shape=None):return _a(a,np.float32,shape)
def _d(a,shape=None):return _a(a,np.float64,shape)
def prefix(z,group,r):
    n,m=z.shape
    _bound(n,m)
    z=_f(z)
    if not z.flags.writeable:raise ValueError('route workspace must be writeable')
    _prefix(n,m,z,_i(group,(m,)),_d(r,(n,)))
    return z
def suffix(z,group,r,K):
    n,m=z.shape
    k=int(K)
    if not 1<=k<=m:raise ValueError('invalid shortlist')
    _bound(n,m)
    idx=np.empty((n,k),np.int32)
    loss=np.empty((n,k),np.float32)
    _suffix(n,m,k,_f(z),_i(group,(m,)),_d(r,(n,)),idx,loss,np.empty(m,np.float32),np.empty(m,np.float32),np.empty(k,np.float32))
    return idx,loss
class Prepared:
    def __init__(self,keys,ling,row):
        self.ref=keys
        m,h=keys.shape
        _bound(m,4)
        self.keys=_f(keys)
        self.norm=(self.keys*self.keys).sum(1)
        self.terms=_f(ling.T,(4,m))
        self.row=_i(row,(m,))
    def cost(self,enc,c):
        n,w=enc.shape
        m,h=self.keys.shape
        if w!=h:raise ValueError('incompatible observation coordinates')
        _bound(n,m)
        c=_f(c,(n,4))
        out=np.empty((n,m),np.float32)
        for i in range(0,n,47):
            x=_f(enc[i:i+47]);q=len(x)
            d=x@self.keys.T
            _assign(q,m,d,(x*x).sum(1),self.norm,c[i:i+q],self.terms,out[i:i+q])
        return out
    def find(self,enc,c,prior,K):
        z=self.cost(enc,c)
        prefix(z,self.row,prior)
        return suffix(z,self.row,prior,min(K,len(self.keys)))
def transitions(I,group,L,R,importance,prior):
    n,k=I.shape
    w=L.shape[2]
    _bound(n,k,k)
    ix=_i(I);rows=_i(group,(len(group),))
    if int(ix.min())<0 or int(ix.max())>=len(rows):raise ValueError('invalid reference frame')
    e=np.empty((n,k,k),np.float32)
    _transit(n,k,w,ix,rows,_f(L,(n,k,w)),_f(R,(n,k,w)),_d(importance,(n,)),_d(prior,(n,)),e)
    return e
def decode(I,cost,edge):
    n,k=I.shape
    _bound(n,k,k)
    x=np.empty(n,np.int32)
    score=_decode(n,k,_f(cost,(n,k)),_f(edge,(n,k,k)),np.empty((n,k),np.int32),
                  np.empty(k,np.float32),np.empty(k,np.float32),x)
    return x,score
