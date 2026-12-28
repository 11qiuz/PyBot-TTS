"""Optional word-onset substitution in the paired reader. CPU operations, no file inputs."""
from dataclasses import replace
from types import SimpleNamespace
from time import perf_counter
from hashlib import sha256
import re
import numpy as np
from actors import Actions,Sound,route

class VoiceGuide(Actions):
    def prepare(self,job):
        ref,notes=super().prepare(job)
        if not job.get('guided'):return ref,notes
        # Only a requested part needs a second look at the native query. No selected states.
        k,t,seed,pause=route(job)
        a=self.a;s=self.stage
        v,score,_=s.load(k,False)
        s.g.fallbacks.clear()
        p=a.surface.pronounce(t)
        e=a.engine
        plan,air=e.acting.place(p,score)
        if pause:
            ws=[dict(w)for w in plan.words]
            change=dict(pause)
            for j,ms in pause:ws[j]['pause_after_ms']=max(ms,65.)if ms else 0.
            plan=replace(plan,words=ws)
            air=[j for j in air if j not in change]
        native=e.trace_path(s.g,plan,s.g.select(plan))
        q,_=e.acting.staged(native,v,p,score,seed,air,pitch=0.,energy=0.,mood=0.,tempo=1.,offset=0.)
        if not np.array_equal(q.spans,ref['spans'])or not np.array_equal(q.s.f0>0,ref['f0']>0):
            raise ValueError('这个字的引导时钟不同，请去掉试验字头。')
        notes['guide']=dict(level=q.level.copy(),db=q.s.db.copy(),air=q.s.noise.copy())
        return ref,notes

def locations(spec,blocks):
    if not isinstance(spec,list):raise ValueError('onsets 应为数组。')
    full=''.join(q['spoken']for q in blocks)
    order=[];seen=set()
    for cue in spec:
        if not isinstance(cue,dict)or not set(cue)<=set(('word','occurrence')):
            raise ValueError('onsets 每项只接收 word 和 occurrence。')
        char=cue.get('word')
        if not isinstance(char,str)or not re.fullmatch('[\u3400-\u9fff]',char):raise ValueError('试换字头一次选一个汉字。')
        offsets=[i for i,k in enumerate(full)if k==char]
        if not offsets:raise ValueError(f'朗读文字中没有“{char}”。')
        if len(offsets)>1 and 'occurrence'not in cue:raise ValueError(f'“{char}”有 {len(offsets)} 个，请指定第几处。')
        occ=cue.get('occurrence',1)
        if type(occ)is not int or not 1<=occ<=len(offsets):raise ValueError('字头的 occurrence 超出范围。')
        k=offsets[occ-1]
        if k in seen:raise ValueError('请勿重复选择同一个字头。')
        seen.add(k)
        for j,q in enumerate(blocks):
            if k<len(q['spoken']):
                order.append((j,k));break
            k-=len(q['spoken'])
    return [tuple(sorted(i for j,i in order if j==u))for u in range(len(blocks))]

def weight(n,i,j,hop):
    x=np.arange(n)*hop
    a=np.clip((j-x)/2.,0.,1.)
    return (x>=i)*a*a*(3.-2.*a)
def offset(x,y):
    return float(10*np.log10((10.**(x*.1)).sum()/(10.**(y*.1)).sum()))
def overlay(x,y,w):
    high=w==1.;edge=(w>0)&(w<1.)
    a=x.copy();a[high]=y[high]
    b=w[edge]if x.ndim==1 else w[edge,None]
    a[edge]=(1.-b)*x[edge]+b*y[edge]
    return a

def guide_phrase(state,voice,z,fine,seed,ids,drive):
    import radiate
    from rd_render_core import State,pack,NARROW,Stream
    from rd_bandsplit import process,operator
    from rd_legacy import tail
    from powerfit import measure
    from rd_voice2 import desired,warp_time
    tr=z.track;t0=state.z.track
    st,db,timing,_=drive
    native=state.guide
    hz=t0.s.f0 if not np.any(st)else desired(t0,st)
    q=replace(t0,s=Stream(hz,native['db']+db[:,None],native['air']),level=native['level']+db)
    if not np.all(timing==1.):q=warp_time(q,timing)
    assert np.array_equal(tr.spans,q.spans)and np.array_equal(tr.s.f0,q.s.f0)
    data=State(dict(hz=voice.a.hz,seed=seed),pack(z,fine))
    n=len(tr.s);m=len(data.target);ticks=np.arange(m)*2
    x=dict(data.x);target=data.target.copy();used=np.zeros(n,bool);notes=[]
    for idx in ids:
        i,k,v=map(int,tr.spans[idx])
        label=state.p.words[idx]['hanzi']
        if idx>0:i=max(i,int(tr.spans[idx-1][2]))
        if idx+1<len(tr.spans):v=min(v,int(tr.spans[idx+1][0]))
        j=k+min(5,int((v-k)*.22))
        if not state.p.words[idx]['onset'] or k<=i:
            raise ValueError(f'“{label}”没有独立的声母，请选择带声母的字。')
        if j<=k or v-j<2 or not np.any((ticks>=i)&(ticks<k)):
            raise ValueError(f'“{label}”的声母或韵头过短，无法单独替换。')
        w=weight(n,i,j,1);g=weight(m,i,j,2)
        if np.any(used&(w>0)):raise ValueError('所选字头重叠，请分开处理。')
        used|=w>0
        dl=offset(tr.level[j:v],q.level[j:v])
        qdb=q.s.db+dl;qlevel=q.level+dl
        donor=replace(tr,s=Stream(tr.s.f0,qdb,q.s.noise),level=qlevel)
        shape=measure(radiate.voice(donor,seed,**data.params),NARROW)
        body=(ticks>=j)&(ticks<v)
        dg=offset(data.target[body],shape[body])
        for key,y in (('db',qdb),('level',qlevel),('air',q.s.noise)):
            x[key]=overlay(x[key],y,w)
        target=overlay(target,shape+dg,g)
        notes.append(dict(index=idx,char=label,start_frame=i,nucleus_frame=k,end_frame=j,
            level_offset=dl,target_offset=dg))
    out=State(data.e,x)
    out.target=target;out.target.flags.writeable=False
    assert np.isfinite(target).all() and np.array_equal(out.tr.s.f0,tr.s.f0)
    assert all(np.array_equal(x[k][~used],data.x[k][~used])for k in ('db','level','air'))
    checksum=sha256()
    for arr in (out.tr.s.f0,out.tr.level,out.tr.s.db,out.tr.s.noise,out.target,out.tr.spans):
        checksum.update(np.ascontiguousarray(arr).tobytes())
    return tail(process(out,operator(out),'follow')),replace(z,track=out.tr),dict(edits=notes,render_sha256=checksum.hexdigest())

class LocalSound(Sound):
    def compile(self,key,spec):
        if not isinstance(spec,dict):raise ValueError('表演谱需要 JSON 对象。')
        core=dict(spec);onsets=core.pop('onsets',[])
        tasks=super().compile(key,core)
        for i,indices in enumerate(locations(onsets,tasks)):
            tasks[i]['guided']=indices
            for idx in indices:
                w=self.plan.parts[i].reading.words[idx]
                if not w['onset']:raise ValueError(f'“{w["hanzi"]}”没有独立的声母。')
        return tasks
    def emit(self,j,input_a=None):
        job=self.tasks[j];key=route(job);marks=job['guided']
        if not marks:
            pair=super().emit(j,input_a)
            if pair is None:return None
            pcm,note=pair
        else:
            start=perf_counter()
            cached=key in self.cache and hasattr(self.cache[key],'guide')
            if not cached:
                if input_a is None:return None
                # A word cue may be re-applied more than once. Cache only the unedited state.
                if key not in self.cache:self.cache[key]=self.prep(job,*input_a)
                self.cache[key].guide=input_a[1]['guide']
                if len(self.cache)>6:self.cache.popitem(last=False)
            self.cache.move_to_end(key)
            state=self.cache[key]
            z,fine,owner,drives,sat=self.directions.apply(self.plan,self.plan.parts[j],self,state)
            mark=perf_counter()
            y,modified,edit=guide_phrase(state,self.s,z,fine,job['seed'],marks,drives)
            pcm=self.mod.reader.pcm(y)
            note=self.describe(state,modified,fine,owner,drives)
            note.update(cached=cached,clip_frames=list(sat),prepare_ms=round((mark-start)*1000,3),
                        emit_ms=round(1000*(perf_counter()-mark),3),onsets=edit)
            note['command']=edit['render_sha256']
            self.mod.reader.check()
        for i,(event,w)in enumerate(zip(note['events'],self.cache[key].p.words,strict=True)):
            event['pinyin']=w['pinyin']
            event['initial']=w['onset']
            event['guided']=i in marks
        return pcm,note
