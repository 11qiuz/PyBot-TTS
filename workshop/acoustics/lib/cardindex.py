"""Exact byte-key lookups without building 300,000 Python objects."""
from bisect import bisect_right
from functools import lru_cache
import json,struct
import numpy as np
import zstandard as zstd
from frontdata import DATA,unpack

class Index:
    def __init__(self,name):
        self.data=(DATA/(name+'.cards')).read_bytes()
        meta=unpack(name)
        self.starts=meta['starts']
        self.offsets=meta['offsets']
        self.cols=meta['columns']
        self.decode=zstd.ZstdDecompressor()
    @lru_cache(maxsize=120)
    def block(self,i):
        a,b=self.offsets[i:i+2]
        raw=self.decode.decompress(self.data[a:b],max_output_size=1<<20)
        k=struct.unpack_from('<I',raw,0)[0]
        key=raw[4:4+k].decode().split('\0')
        x=np.frombuffer(raw,dtype='<f8',offset=k+4).reshape(self.cols,len(key)).T
        return {v:n for n,v in enumerate(key)},x
    def get(self,key,default=None):
        i=bisect_right(self.starts,key)-1
        if i<0:return default
        keys,z=self.block(i)
        j=keys.get(key)
        if j is None:return default
        return float(z[j,0])if self.cols==1 else z[j]

class Part:
    def __init__(self,obj,head):self.obj,self.head=obj,head
    def get(self,k,default=None):return self.obj.get(self.head+k,default)
@lru_cache(None)
def language():
    m=unpack('boundaries')
    db=Index('marks')
    m['scores']={head:Part(db,head+'|')for head in m.pop('heads')}
    return m
@lru_cache(None)
def rules():
    def expand(d):return tuple(d)if isinstance(d,list)else d
    return {n:{expand(k):expand(v)for k,v in items}for n,items in unpack('parameters').items()}
