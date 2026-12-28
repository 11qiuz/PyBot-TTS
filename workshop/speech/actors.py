"""Prepare the original paired exploration plan, then realize a word score on its controls."""
from collections import OrderedDict
from dataclasses import replace
from types import SimpleNamespace
from time import perf_counter
import numpy as np
import hashlib
from shared import roster

def freeze(x):
    if isinstance(x,np.ndarray):x.flags.writeable=False
def route(args):
    return args['key'],args['text'],args['seed'],tuple(args['pauses'])

class Actions:
    def __init__(self):
        import stage_a
        self.a=stage_a
        self.stage=stage_a.Stage()
    def close(self):self.stage.close()
    def prepare(self,args):
        a=self.a
        key,text,seed,pauses=route(args)
        s=self.stage
        if not pauses:
            ref,notes,_=s.render(key,text,seed,('vlx',),False)
            return ref,notes
        voice,score,c=s.load(key,False)
        s.g.fallbacks.clear()
        p=a.surface.pronounce(text)
        if ''.join(w['hanzi']for w in p.words)!=args['spoken']:raise ValueError('分词发生变化。')
        e=a.engine
        plan,air=e.acting.place(p,score)
        words=[dict(w)for w in plan.words]
        edits=[]
        for j,ms in pauses:
            assert j+1<len(words)
            edits.append(dict(at=j,before_ms=float(words[j]['pause_after_ms']),after_ms=ms))
            # Preserve a usable transition even for very short marked holds.
            words[j]['pause_after_ms']=max(ms,65.)if ms else 0.
        placed=replace(plan,words=words)
        changed={j for j,_ in pauses}
        air=[i for i in air if i not in changed]
        native=e.trace_path(s.g,placed,s.g.select(placed))
        q,_=e.acting.staged(native,voice,p,score,seed,air,pitch=0.,energy=0.,mood=0.,tempo=1.,offset=0.)
        raw=a.actor.wave(q,seed,breath=1.)
        data=a.tiles.readout(a.measure(raw,a.M),q.s)
        draw=a.actor.Draw(voice.states,q,raw,data,None,None,None,seed)
        chosen,_=a.analogy.choose(draw,voice,p,c,hint=6.)
        z=a.physical(chosen,p,voice,c)
        phone=np.asarray([[w['onset'],w['final'],str(w['tone'])]for w in p.words])
        ref={k:z[k]for k in ('wide','noise','f0','level','spans')}
        ref.update(phone=phone,path=chosen.path.astype('i4'),count=len(voice.states.network.db.ids))
        a.runtime.check()
        return ref,dict(mode='directed',span=z['spans'].tolist(),placement=edits)

class Sound:
    def __init__(self):
        import stage_b as b
        import directions
        self.directions=directions
        self.mod=b;self.stage=b.Stage();self.v=b.v
        self.cache=OrderedDict()
        self.key=None
    def close(self):self.cache.clear();self.stage.close()
    def compile(self,key,spec):
        if key not in roster:raise ValueError('没有这条声线。')
        if key!=self.key:self.cache.clear();self.key=key
        self.plan,self.tasks=self.directions.compile(spec)
        for req in self.tasks:req['key']=key
        return self.tasks
    def prep(self,t,ref,notes):
        k,text,seed,pauses=route(t)
        m=self.mod;v,v2,cc=m.v,m.v2,m.cc
        s=self.s=self.stage.load(k,ref['count'])
        a=s.a
        p,n=v.guide(a,v.pronounce(text),s.model)
        if not np.array_equal(cc.phone(p),ref['phone']):raise ValueError('两路发音标注不一致。')
        nt=len(ref['f0'])
        b0=cc.warp(n,dict(n=nt,spans=ref['spans'].tolist()))
        native=v.price(a,p,b0,v.lattice(a,p,b0),s.maker.readers)[0][0]
        ab=self.stage.map[ref['path']]
        path=np.where(ab>=0,ab,native).astype('i4')
        assert len(path)==len(native)==nt//2+1 and 0<=path.min() and path.max()<len(a.row)
        assert np.array_equal(b0.spans,ref['spans'])
        b=m.voiced(b0,ref)
        info=v2.query(a,p,b)
        sel=(path,info[3],0.)
        part,source,adj=v2.selected(a,b,sel,s.midpoints)
        body,_=m.pressure(part,ref)
        assisted=s.maker.attach(p,b,sel,body,seed).resolve()
        primary=s.correct.act(s.maker,replace(assisted,goal=ref['wide'].astype(float)))
        refined,_=s.phase.correction(primary,v2.nominal(info[5]))
        tuned=v2.tone_control(s.a,p,b,refined,'bound')
        boundary=s.boundary.adjust(tuned,p,'local')[0]
        z=v2.preserve(boundary,v2.retarget(source,b,adj,body,tuned,None))
        _,fine,_=v.selected_contrasts(s.a,b,sel,s.midpoints,s.curvature,z)
        assert np.array_equal(z.track.s.f0>0,ref['f0']>0) and len(z.track.s)==nt
        for x in (fine,z.track.s.f0,z.track.s.noise,z.track.s.db,z.track.level,z.track.spans,z.goal):freeze(x)
        return SimpleNamespace(p=p,b=b,sel=sel,adj=adj,source=source,body=body,tuned=tuned,boundary=boundary,z=z,fine=fine,
            placement=notes.get('placement',[]),padding=int((ab<0).sum()),path=hashlib.sha256(path.tobytes()).hexdigest())
    def emit(self,j,input_a=None):
        start=perf_counter()
        job=self.tasks[j];key=route(job)
        cached=key in self.cache
        if not cached and input_a is None:return None
        if not cached:
            self.cache[key]=self.prep(job,*input_a)
            if len(self.cache)>6:self.cache.popitem(last=False)
        elif input_a is not None:raise RuntimeError('意外的重复动作。')
        self.cache.move_to_end(key)
        source=self.cache[key]
        spec=self.plan.parts[j]
        z,fine,owner,values,clipped=self.directions.apply(self.plan,spec,self,source)
        marked=perf_counter()
        info=self.describe(source,z,fine,owner,values)
        info.update(cached=cached,clip_frames=list(clipped),prepare_ms=round((marked-start)*1000,3))
        p=self.mod.reader.pcm(self.v.emit_phrase(z,fine,self.s.a,job['seed']))
        self.mod.reader.check()
        info.update(emit_ms=round(1000*(perf_counter()-marked),3))
        return p,info
    def describe(self,source,z,fine,owner,values):
        cues=self.directions
        t=z.track;orig=source.z.track
        command=dict(f0=t.s.f0,level=t.level,db=t.s.db,noise=t.s.noise,wide=z.goal,fine=fine,spans=t.spans)
        info=dict(command=self.mod.cc.sig(command),path=source.path,placement=source.placement,padding=source.padding,
                  steps=len(fine),frames=len(t.s),events=[])
        st,db,speed,mask=values
        low,high=cues.bounds(np.asarray(orig.spans))
        lo,hi=cues.bounds(np.asarray(t.spans))
        for i,w in enumerate(source.p.words):
            left,right=int(low[i]),int(high[i])
            a,b,c=map(int,t.spans[i]);sp=slice(left,right)
            if not (c>a>=0 and left<right):raise ValueError('动作过短，无法定位字音。')
            times=range(a,c)
            voiced=t.s.f0[a:c];voiced=voiced[voiced>0]
            info['events'].append(dict(char=w['hanzi'],syllable=w['onset']+w['final']+str(w['tone']),
                start=a*120,nucleus=b*120,end=c*120,net_ms=int(hi[i]-lo[i])*5,source_ms=(right-left)*5,
                cue=int(owner[i]),pitch_st=round(float(np.mean(st[sp])),4),
                gain_db=round(float(np.mean(db[sp])),4),level_db=round(float(np.percentile(t.level[a:c],80)),3),
                f0_hz=round(float(np.median(voiced)),2)if len(voiced)else None,
                pitch_range=[round(float(v),4)for v in (st[sp].min(),st[sp].max())],
                gain_range=[round(float(v),4)for v in (db[sp].min(),db[sp].max())]))
        info['f0_hz']=np.round(t.s.f0.astype(float),2).tolist()
        info['level_db']=np.round(t.level.astype(float),2).tolist()
        return info
