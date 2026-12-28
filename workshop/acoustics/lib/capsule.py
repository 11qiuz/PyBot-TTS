"""Lossless per-speaker real-valued fields. No audio, training documents or serialised Python objects."""
from pathlib import Path
from types import SimpleNamespace as Bag
import io,numpy as np,zstandard as zstd
import bank
FIELDS={
'a':'ampl hz width V U c.rho c.sx c.mx weight phys ling row at',
'maker':'falls fitted',
'maker.k':'air alpha body center dynamic hiss hz mapping noise width',
'maker.map':'bias coef mean',
'model':'roots left right feature threshold output',
'phase':'avg root coef typical',
'phase.reader':'w intercept scale',
'correct':'mode W m',
'boundary':'temp root',
'boundary.model':'beta read inner counts'}
HEAD='head tags beta intercept scale accuracy'
RECORD='tracks midpoints curvature'
MAX=256<<20
FORMAT=1
def keys():
    for a,fields in FIELDS.items():
        for b in fields.split():yield a+'.'+b
    for j in range(4):
        for a in HEAD.split():yield 'head'+str(j)+'.'+a
NAMES=frozenset([*keys(),'a.gap','length','version',*RECORD.split()])
def field(x,path):
    for k in path.split('.'):x=getattr(x,k)
    return x
def pack(v):
    root=v.a
    vals={k:field(v,k)for k in keys()if not k.startswith('head')}
    for j,h in enumerate(h for pair in v.maker.readers for h in pair):
        for a in HEAD.split():vals['head'+str(j)+'.'+a]=field(h,a)
    if not hasattr(root,'gap'):
        raise ValueError('speaker needs precomputed pause spacing')
    vals.update({'a.gap':root.gap,'tracks':np.concatenate(root.tracks),
                 'midpoints':np.concatenate(v.midpoints),'curvature':np.concatenate(v.curvature),
                 'length':np.array(list(map(len,root.tracks)),dtype='<i4'),'version':np.int32(FORMAT)})
    if vals.keys()!=NAMES:raise ValueError('unexpected fields')
    if any(np.asarray(x).dtype.hasobject for x in vals.values()):raise TypeError('numeric arrays only')
    out=io.BytesIO()
    np.savez(out,**vals)
    if out.tell()>MAX:raise ValueError('voice too large')
    return zstd.ZstdCompressor(level=7,write_checksum=True).compress(out.getbuffer())
def unpack(blob):
    if len(blob)>MAX or not 0<zstd.frame_content_size(blob)<=MAX:raise ValueError('voice extent')
    data=zstd.ZstdDecompressor(max_window_size=MAX>>10).decompress(blob,max_output_size=MAX)
    with np.load(io.BytesIO(data),allow_pickle=False)as store:
        if len(store.files)!=len(NAMES)or set(store.files)!=NAMES:raise ValueError('voice fields')
        if any(f.compress_type!=0 for f in store.zip.infolist()):raise ValueError('unexpected encoding')
        vals={k:store[k]for k in store.files}
    if vals['version'].item()!=FORMAT:raise ValueError('voice format')
    for k,x in vals.items():
        if k=='tracks':
            if x.dtype!=bank.KINDS or x.ndim!=1:raise TypeError('invalid cell format')
        elif x.dtype.kind=='U':
            if not (k=='correct.mode' or k.startswith('head')):raise TypeError('text in acoustic field')
        elif x.dtype.kind not in 'fiu' or not np.isfinite(x).all():raise ValueError('invalid values for '+k)
    length=vals['length']
    if length.dtype!=np.int32 or length.ndim!=1 or not 1<=len(length)<=1024 or length.min()<=0:raise ValueError('bad utterance extents')
    n=int(length.sum());m=int(((length+1)//2).sum())
    if n!=len(vals['tracks']) or vals['midpoints'].shape!=(n+len(length),72) or vals['curvature'].shape!=(n+len(length),71):
        raise ValueError('inconsistent control grids')
    rows=vals['a.row'];times=vals['a.at']
    if rows.shape!=(m,)or times.shape!=(m,)or rows.dtype.kind not in 'iu' or times.dtype.kind not in 'iu':raise ValueError('invalid frame index')
    if not np.array_equal(rows,np.repeat(np.arange(len(length)),(length+1)//2)):raise ValueError('invalid clip index')
    if not np.array_equal(times,np.concatenate([np.arange(0,h,2)for h in length])):raise ValueError('invalid time index')
    return vals
def restore(blob,classes):
    d=unpack(blob)
    def obj(name):
        cls=classes.get(name,Bag)
        return cls.__new__(cls)
    def parts(tag):
        p=obj(tag)
        for k,x in d.items():
            if k.startswith(tag+'.') and k.count('.')==tag.count('.')+1:
                val=(x[()] if k=='a.gap' else x.item()) if not x.ndim and not tag.startswith('head')else x
                if tag.startswith('head')and k.endswith('.head'):val=str(x)
                object.__setattr__(p,k.split('.')[-1],val)
        return p
    v=obj('root')
    a=v.a=parts('a')
    a.c=parts('a.c')
    n=d['length'];at=np.cumsum(n)[:-1];off=np.cumsum(n+1)[:-1]
    a.tracks=np.split(d['tracks'],at)
    v.midpoints=np.split(d['midpoints'],off)
    v.curvature=np.split(d['curvature'],off)
    a.powers=[x[::2]for x in v.midpoints]
    a.keys=classes['embed'](a.U,a.V,a.weight,*a.phys.T,a.hz)
    del a.U
    q=v.maker=parts('maker');q.a=a
    q.k=parts('maker.k');q.map=parts('maker.map')
    q.readers=[tuple(parts('head'+str(k+j))for j in range(2))for k in (0,2)]
    v.model=parts('model');v.correct=parts('correct')
    v.boundary=parts('boundary');v.boundary.model=parts('boundary.model')
    v.phase=parts('phase');v.phase.reader=parts('phase.reader')
    v.mode='follow';v.sparse=False
    return v
