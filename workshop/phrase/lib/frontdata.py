"""Lazy dictionary blocks and cached statistical tables. No project tree required."""
from pathlib import Path
from functools import lru_cache
from bisect import bisect_right
import json
import numpy as np
import zstandard as zstd
ROOT=Path(__file__).resolve().parent.parent
DATA=ROOT.parent/'assets'

def unpack(stem):
    return json.loads(zstd.ZstdDecompressor().decompress((DATA/(stem+'.zst')).read_bytes(),max_output_size=32<<20))

class Dictionary:
    def __init__(self,data,meta):
        self.blob=data
        self.starts=meta['starts']
        self.off=meta['offsets']
        self.decoder=zstd.ZstdDecompressor()
    @lru_cache(48)
    def block(self,i):
        a,b=self.off[i:i+2]
        return json.loads(self.decoder.decompress(self.blob[a:b],max_output_size=1<<20))
    def get(self,key,default=None):
        i=bisect_right(self.starts,key)-1
        if i<0:return default
        v=self.block(i).get(key,default)
        return v.copy() if isinstance(v,list) else v
    def __contains__(self,key):
        return self.get(key) is not None
    def __getitem__(self,key):
        v=self.get(key)
        if v is None:raise KeyError(key)
        return v

@lru_cache(1)
def tables():
    b=(DATA/'dictionary.bin').read_bytes()
    cards=unpack('dictionary')
    return (None,*(Dictionary(b,c)for c in cards))
def _load_optional_external_lexicons(load_phrases=True):
    return tables()
class Segment:
    def __init__(self):
        meta=unpack('phrases')
        self.d=tables()[2]
        self.only=frozenset(meta['only'])
        self.skip=frozenset(meta['skip'])
    def __contains__(self,key):
        return key in self.only or (1<len(key)<7 and key not in self.skip and key in self.d)
@lru_cache(1)
def dictionary():
    return Segment()
@lru_cache(1)
def load_model():
    from cardindex import language
    return language()
@lru_cache(1)
def table():
    return unpack('contexts')
@lru_cache(1)
def models():
    from phrasing import Phrasing
    from flow_language import Forest
    from cardindex import Index
    prior=Phrasing.__new__(Phrasing)
    prior.table=Index('syntax')
    prior.hist={}
    prior.hints=unpack('hints')
    return prior,Forest.read(DATA/'phrase.npz')
