"""Small local array kernels. Validate sizes, types and indices before crossing the ABI."""
from pathlib import Path
import ctypes as c
import os
import numpy as np
_array=np.ctypeslib.ndpointer(flags=('C_CONTIGUOUS','ALIGNED'))
_I=c.c_int
_D=c.c_double
_dll=c.CDLL(str(Path(__file__).with_name('mathkern.dll'if os.name=='nt'else 'mathkern.so')))
def _method(name,params,returns=None):
    fn=getattr(_dll,name)
    fn.argtypes=[{'x':_array,'i':_I,'d':_D}[q]for q in params]
    fn.restype=returns
    return fn
_interp=_method('rowinterp','xxxiiii')
_overlap=_method('overlap','xxxii')
_evidence=_method('evidence','xxxiiii')
_dual=_method('dual','xxxiid',_I)
_short=_method('shortest','xxxxxxxddiiiixxx',_D)
_restore=_method('restore','xxxxi')
def req(x,dtype=np.float64):
    a=np.require(x,dtype=dtype,requirements=['A','C'])
    if a.size>=2**31:raise ValueError('control tensor too large')
    return a

def rowinterp(x,index):
    x=req(x)
    idx=req(index)
    n,m=x.shape
    r,w=idx.shape
    if r not in (1,n)or m<2 or n*w>=2**31 or not np.isfinite(idx).all():raise ValueError('invalid row grid')
    z=np.empty((n,w))
    _interp(x,idx,z,n,m,w,w if r!=1 else 0)
    return z

def overlap(at,x,n):
    x=req(x)
    at=req(at,np.int64)
    k,w=x.shape
    if at.shape!=(k,) or n<0 or n+w>=2**31 or (k and (at.min()<0 or at.max()>n)):raise ValueError('invalid overlap')
    a=np.zeros(n+w)
    _overlap(at,x,a,k,w)
    return a[w//2:w//2+n]

def harmonic_sum(pos,B):
    pos=req(pos)
    B=req(B)
    n,h=pos.shape
    m,b=B.shape
    if not np.isfinite(pos).all() or n*b>=2**31:raise ValueError('invalid harmonic grid')
    out=np.zeros((n,b))
    _evidence(pos,B,out,n,m,h,b)
    return out

def dual(G,c,maxiter,tol):
    G=req(G)
    e=req(c).copy()
    n=len(e)
    if e.ndim!=1 or G.shape!=(n,n):raise ValueError('invalid correction shape')
    u=np.zeros(n)
    count=_dual(G,e,u,n,maxiter,tol)
    return u,e,count

def shortest(d,A,B,edge,idx,restart,grip,rate,weight):
    d,A,B,restart,grip=map(req,(d,A,B,restart,grip))
    edge=req(edge,np.int32)
    idx=req(idx,np.int64)
    n,m=d.shape
    l=A.shape[1]
    k=edge.shape[1]
    if min(n,m,l,k)<=0 or A.shape!=(n,l) or B.shape!=(m,l) or edge.shape!=(m,k) or idx.shape!=(m,):
        raise ValueError('incompatible lattice')
    if restart.shape!=(n,) or grip.shape!=(n,) or edge.min()<0 or edge.max()>=m:
        raise ValueError('invalid predecessor')
    parents=np.empty((n,m),np.int32)
    work=np.empty(2*m+l)
    path=np.empty(n,np.int32)
    cost=_short(d,A,B,edge,idx,restart,grip,rate,weight,n,m,l,k,parents,work,path)
    return path,cost

def restore(hot,cold,bins,out):
    hot=req(hot,np.uint8)
    cold=req(cold,np.uint8)
    bins=req(bins,np.uint8)
    n=len(out)
    if hot.shape!=(n,20) or cold.shape!=(n,222) or bins.shape!=(201,)or np.count_nonzero(bins)!=20:
        raise ValueError('invalid band archive')
    if out.shape!=(n,) or out.dtype.itemsize!=246 or not out.flags.writeable:raise ValueError('invalid destination')
    _restore(hot,cold,bins,out,n)
