"""One enrolled Mandarin speaker. Simple real arrays + JSON, no executable objects."""
from types import SimpleNamespace as Bag
import json, struct
import numpy as np
import zstandard as zstd
from pathlib import Path

def restore(path,shared):
    import flowpath, pressure, engine
    raw=zstd.ZstdDecompressor().decompress(Path(path).read_bytes(),max_output_size=32<<20)
    length=struct.unpack_from('<I',raw,0)[0]
    pos=4+length
    spec=json.loads(raw[4:pos])
    if spec['version']!=1:raise ValueError('unsupported speaker format')
    a={}
    for key,(typ,shape)in spec['layout'].items():
        if typ not in ('<f8','<f4','<f2','<i8','<i4','<i2','|u1','|b1','<u2'):raise ValueError('unexpected field')
        if any(type(v)!=int or v<0 or v>500000 for v in shape):raise ValueError('unexpected dimensions')
        count=1
        for n in shape:count*=n
        if count>2000000:raise ValueError('oversize table')
        x=np.frombuffer(raw,dtype=typ,count=count,offset=pos).reshape(shape)
        pos+=x.nbytes
        a[key]=x.copy() if x.ndim else x[()]
    if pos!=len(raw):raise ValueError('trailing bytes')
    def part(prefix):
        return Bag(**{k[len(prefix)+1:]:v for k,v in a.items() if k.startswith(prefix+'.')})
    profile=part('profile')
    end=part('end')
    obs=part('obs')
    if obs.shape.dtype==np.int16:
        miss=obs.shape==-32768
        obs.shape=obs.shape*.5-obs.level[:,None]
        obs.shape[miss]=-77.
    prog=part('program')
    ratios=a['ratios']
    if spec['precision']=='small':
        from native import rowinterp
        prog.center=prog.center.astype(float)*.5
        ratios=rowinterp(ratios.astype(float)/255.,np.arange(201)[None,:]/5.)**2
    prog.shape=pressure.centerdb(prog.center)
    db=Bag(obs=obs,ids=a['ids'].astype(np.int64))
    net=Bag(db=db,keys=flowpath.describe(obs),links=a['links'].astype(np.int32))
    states=Bag(network=net,ratios=ratios)
    voice=Bag(profile=profile,states=states,group=spec['group'],end=end)
    score=part('score')
    score.groups=a['groups'].tolist()
    score.actor=part('performer')
    score.actor.air=part('breath')
    score.plan=Bag(words=[dict(tone=int(i)) for i in a['tones']])
    counter=Bag(program=prog,mean=a['mean'])
    personal=engine.Personal(*shared,a['bias'],a['factors'])
    return (voice,score,counter),personal

def pack(model,bias,factors,precision='exact'):
    v,s,c=model
    spec=dict(version=1,group=v.group,precision=precision,layout={})
    a={}
    def store(tag,obj,keys=None):
        for k in keys or vars(obj):
            a[tag+'.'+k]=getattr(obj,k)
    store('profile',v.profile)
    store('end',v.end)
    store('breath',s.actor.air)
    store('performer',s.actor,('active_period','pause','register'))
    store('score',s,('strength','width','center','delta','duration','pause'))
    store('program',c.program,('active','center'))
    net=v.states.network
    obs=net.db.obs
    store('obs',obs)
    a['groups']=np.asarray(s.groups,np.int32)
    a['tones']=np.asarray([w['tone']for w in s.plan.words],np.uint8)
    a['mean']=c.mean
    a['bias']=bias
    a['factors']=factors
    if len(net.db.ids)>32767:raise ValueError('too many reference frames')
    a['ids']=net.db.ids.astype(np.int32)
    a['links']=net.links.astype(np.int16)
    a['ratios']=v.states.ratios
    q=np.rint(2*(obs.shape+obs.level[:,None])).astype('<i2')
    q[obs.shape==-77.]=-32768
    back=q*.5-obs.level[:,None]
    back[q==-32768]=-77.
    if back.tobytes()==obs.shape.tobytes():a['obs.shape']=q
    if precision=='small':
        a['program.center']=np.rint(c.program.center*2.).astype('<i2')
        a['ratios']=np.rint(255*np.sqrt(np.clip(a['ratios'][:,::5],0.,1.))).astype('u1')
        a['factors']=factors.astype('<f2')
    elif precision!='exact':raise ValueError('unknown precision')
    blocks=[]
    for k,x in a.items():
        x=np.asarray(x)
        if x.dtype.kind not in 'fiub' or not np.isfinite(x).all():raise ValueError('non-real control '+k)
        spec['layout'][k]=[x.dtype.str,x.shape]
        blocks.append(x.tobytes())
    meta=json.dumps(spec,allow_nan=False,separators=(',',':')).encode()
    return zstd.ZstdCompressor(level=11,write_checksum=True).compress(struct.pack('<I',len(meta))+meta+b''.join(blocks))
