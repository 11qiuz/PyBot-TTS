"""Mandarin word-level performance score and prosody controls."""
from __future__ import annotations
from dataclasses import dataclass,replace
from pathlib import Path
import re,math,json
import numpy as np
from rd_voice3 import take,pronounce,chunks,MIN_RATE,MAX_RATE,MAX_PITCH
from rd_voice2 import Stream,warp_time
CHAR=re.compile('[一-鿿㐀-䶿]+')
# Performance/score.py 633f14a43c15d035cddcd0678b6b9ca5f3a1a8c634d41479724ceb3c1ab37d6c
# Prosody/express.py 59d870a71702595e023307fb20a696e1f53f918ddb9b253026d49a5c8acb5dd9
def check_fields(obj,keys):
    if not isinstance(obj,dict):raise ValueError('需要 JSON 对象')
    unknown=set(obj)-set(keys)
    if unknown:raise ValueError('不认识的字段 '+'、'.join(sorted(map(str,unknown))))

def number(x,name,lo,hi):
    if type(x)not in (int,float)or not lo<=x<=hi or not math.isfinite(x):
        raise ValueError(f'{name} 必须在 {lo:g} 到 {hi:g} 之间')
    return float(x)

def triplet(x,*spec):
    if isinstance(x,list):
        if len(x)!=3:raise ValueError(spec[0]+' 请给单值或开始、中点、结束三个数')
        return tuple(number(v,*spec)for v in x)
    return (number(x,*spec),)*3

def read_score(file):
    def unique(items):
        keys={}
        for k,v in items:
            if k in keys:raise ValueError('重复字段 '+k)
            keys[k]=v
        return keys
    return json.loads(Path(file).read_text('utf-8-sig'),object_pairs_hook=unique)

@dataclass(frozen=True)
class Cue:
    order:int
    start:int
    stop:int
    word:str
    occurrence:int
    pitch:tuple
    db:tuple
    rate:float

@dataclass
class Part:
    text:str
    reading:object
    cues:list

@dataclass
class Score:
    parts:list
    pitch:float
    rate:float
    seed:int

def compile_score(data):
    check_fields(data,('text','pitch','rate','seed','cues'))
    src=data.get('text')
    if not isinstance(src,str)or not src.strip():raise ValueError('需要非空的普通话文字 text')
    rate=number(data.get('rate',1),'rate',MIN_RATE,MAX_RATE)
    pitch=number(data.get('pitch',0),'pitch',-MAX_PITCH,MAX_PITCH)
    seed=data.get('seed',3025)
    if type(seed)is not int or not 0<=seed<2**31:raise ValueError('seed 请用非负 31 位整数')
    cmds=data.get('cues',[])
    if not isinstance(cmds,list):raise ValueError('cues 应为数组')
    parts=[Part(phrase,pronounce(phrase),[])for phrase in chunks(src)]
    offsets=[0]
    full=''
    for part in parts:
        seq=''.join(w['hanzi']for w in part.reading.words)
        if len(seq)!=len(part.reading.words)or not seq:raise ValueError('本段无法逐字定位')
        full+=seq
        offsets.append(len(full))
    for i,obj in enumerate(cmds,1):
        check_fields(obj,('word','occurrence','pitch','gain_db','rate'))
        word=obj.get('word')
        if not isinstance(word,str)or not CHAR.fullmatch(word):raise ValueError('word 请填实际朗读的连续汉字')
        if not set(obj)&{'pitch','gain_db','rate'}:raise ValueError('请给“'+word+'”至少指定一个动作')
        intervals=[m.start() for m in re.finditer('(?='+word+')',full)]
        if not intervals:raise ValueError(f'找不到“{word}”，朗读用字为“{full}”')
        hit=obj.get('occurrence',1)
        if 'occurrence'not in obj and len(intervals)>1:
            raise ValueError(f'“{word}”有 {len(intervals)} 处，请用 occurrence 指定第几处')
        if type(hit)is not int or not 1<=hit<=len(intervals):
            raise ValueError(f'“{word}”的 occurrence 需在 1 到 {len(intervals)} 之间')
        start=intervals[hit-1]
        j=next(k for k in range(len(parts))if start<offsets[k+1])
        if start+len(word)>offsets[j+1]:raise ValueError('动作跨越了自动分段，请分开标注')
        left=start-offsets[j];right=left+len(word)
        if any(c.start<right and left<c.stop for c in parts[j].cues):
            raise ValueError('同一个字只能标一次，请合并涉及“'+word+'”的动作')
        cue=Cue(i,left,right,word,hit,triplet(obj.get('pitch',pitch),'pitch',-MAX_PITCH,MAX_PITCH),
                triplet(obj.get('gain_db',0.),'gain_db',-6.,6.),
                number(obj.get('rate',rate),'rate',MIN_RATE,MAX_RATE))
        parts[j].cues.append(cue)
    return Score(parts,pitch,rate,seed)

def ease(x):
    x=np.clip(x,0.,1.)
    return (3.-2.*x)*x*x

def shape(positions,values):
    # Zero slopes at knots, no extrapolation or overshoot.
    a,b,c=values
    return a+(b-a)*ease(2.*positions)+(c-b)*ease(2.*positions-1.)

def drives(plan,part,track):
    n=len(track.s);spans=np.asarray(track.spans)
    assert len(spans)==len(part.reading.words)
    lo=spans[:,0].copy();hi=spans[:,2].copy()
    for i in range(len(spans)-1):
        if hi[i]>lo[i+1]:
            k=(lo[i+1]+hi[i]+1)//2
            hi[i]=k;lo[i+1]=k
    assert np.all(hi>lo) and np.all(lo>=0) and np.all(hi<=n)
    st=np.full(n,plan.pitch);db=np.zeros(n);duration=np.full(n,1./plan.rate)
    mask=np.zeros(n,int);owners=np.zeros(len(spans),int)
    for cue in part.cues:
        a=int(lo[cue.start]);b=int(hi[cue.stop-1])
        assert b>a and not mask[a:b].any()
        owners[cue.start:cue.stop]=cue.order
        # Separate words may include a genuine pause. Do not draw through it.
        for first,last in active_ranges(lo[cue.start:cue.stop],hi[cue.start:cue.stop]):
            sl=slice(first,last)
            x=np.arange(first,last)+.5
            progress=(x-a)/(b-a)
            # Four control samples (20 ms) at each edge at most.
            ramp=min(4.,(last-first)/4.)
            fade=ease(np.minimum(x-first,last-x)/ramp)
            st[sl]+=fade*(shape(progress,cue.pitch)-plan.pitch)
            db[sl]=fade*shape(progress,cue.db)
            duration[sl]+=fade*(1./cue.rate-1./plan.rate)
            mask[sl]=cue.order
    assert np.all(abs(st)<=MAX_PITCH+1.e-9) and np.all(abs(db)<=6.+1.e-9)
    assert duration.min()>=1./MAX_RATE-1.e-9 and duration.max()<=1./MIN_RATE+1.e-9
    assert np.all(st[mask==0]==plan.pitch)and not np.any(db[mask==0])and np.all(duration[mask==0]==1./plan.rate)
    return st,db,duration,owners,mask

def active_ranges(lo,hi):
    a=int(lo[0])
    for left,right in zip(hi[:-1],lo[1:]):
        if right>left:
            yield a,int(left)
            a=int(right)
    yield a,int(hi[-1])

def level(z,db):
    if not np.any(db):return z
    t=z.track
    s=Stream(t.s.f0,t.s.db+db[:,None],t.s.noise)
    tr=replace(t,s=s,level=t.level+db)
    return replace(z,track=tr,goal=z.goal+take(db,2.*np.arange(len(z.goal)))[:,None])

def timed(z,fine,db,duration):
    z=level(z,db)
    if np.all(duration==1.):return z,fine
    tr=warp_time(z.track,duration)
    edges=np.r_[0.,np.cumsum(duration)]
    d=np.arange(len(tr.s)//2+1)*2.+.5
    at=.5*(np.interp(d,edges,np.arange(len(edges)))-.5)
    out=replace(z,track=tr,goal=take(z.goal,at))
    return out,take(fine,at)if fine is not None else None
