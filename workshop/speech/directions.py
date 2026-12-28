"""Word-level actions layered on the repository's Performance score."""
from dataclasses import replace
import numpy as np
import cue_math as P
import rd_voice2 as v2
FIELDS=('word','occurrence','pitch','gain_db','rate','stress','link','pause_ms','duration_ms')
def compile(data):
    P.check_fields(data,('text','seed','pitch','rate','gain_db','cues'))
    if not isinstance(data.get('text'),str)or any(ord(c)<32 and c not in '\t\n\r'for c in data['text']):
        raise ValueError('请使用普通话文字，移除无法朗读的控制字符。')
    if not isinstance(data.get('cues',[]),list):raise ValueError('cues 应为数组。')
    global_gain=P.number(data.get('gain_db',0),'gain_db',-6,6)
    data2={k:v for k,v in data.items()if k not in ('cues','gain_db')}
    data2['cues']=[]
    extras={}
    for j,spec in enumerate(data.get('cues',[]),1):
        P.check_fields(spec,FIELDS)
        if not set(spec).difference(('word','occurrence')):raise ValueError('动作中没有指令。')
        cue={k:v for k,v in spec.items()if k in FIELDS[:5]}
        cue.setdefault('gain_db',global_gain)
        data2['cues'].append(cue)
        s=spec.get('stress',0.)
        strength=P.number(float(s) if type(s)is bool else s,'stress',0.,1.)
        if type(spec.get('link',False))is not bool:raise ValueError('link 请用 true 或 false。')
        pause=spec.get('pause_ms')
        if 'pause_ms'in spec:
            pause=P.number(pause,'pause_ms',0,1500)
            if 0<pause<35:raise ValueError('停顿请给 0 或 35 到 1500 毫秒。')
        fixed=spec.get('duration_ms')
        if 'duration_ms'in spec:
            if 'rate'in spec:raise ValueError('同一处请选择时长或语速中的一项。')
            fixed=P.number(fixed,'duration_ms',35,30000)
        extras[j]=dict(stress=strength,link=spec.get('link',False),pause=pause,duration=fixed)
    plan=P.compile_score(data2)
    plan.gain=global_gain;plan.extras=extras
    if not plan.parts:raise ValueError('请先写一段可朗读的文字。')
    req=[];offset=0
    for j,part in enumerate(plan.parts):
        n=len(part.reading.words)
        changes={}
        for w in part.cues:
            a=extras[w.order]
            if a['link']:
                if w.stop-w.start<2:raise ValueError('连读需要至少两个相邻的字。')
                for k in range(w.start,w.stop-1):changes[k]=0.
            if a['pause']is not None:changes[w.stop-1]=a['pause']
        pad=changes.pop(n-1,None)
        part.pauses=tuple(sorted(changes.items()))
        part.pad=pad
        part.offset=offset;offset+=n
        req.append(dict(text=part.text,seed=(plan.seed+104729*j)%2**31,pauses=part.pauses,
             spoken=''.join(w['hanzi']for w in part.reading.words),pad=pad,
             pre_gap=0 if not j else round(.165*24000/plan.rate)))
    return plan,req

def bounds(spans):
    lo,hi=spans[:,0].copy(),spans[:,2].copy()
    for i in range(len(lo)-1):
        if hi[i]>lo[i+1]:
            hi[i]=lo[i+1]=(lo[i+1]+hi[i]+1)//2
    return lo,hi

def shape(plan,part,t):
    """Use the same smoothing, ownership and non-overlap rules as Performance."""
    st,db,time,owner,mask=P.drives(plan,part,t)
    lo,hi=bounds(np.asarray(t.spans))
    if plan.gain:
        # A cue's gain is absolute relative to the unmodified performance, just like pitch.
        weights=replace(part,cues=[replace(c,db=(1.,1.,1.)) for c in part.cues])
        cross=P.drives(plan,weights,t)[1]
        db+=(1.-cross)*plan.gain
    strength=np.zeros(len(t.spans))
    for cue in part.cues:
        strength[cue.start:cue.stop]=plan.extras[cue.order]['stress']
    sat=(0,0)
    if np.any(strength):
        x=v2.accent(t,strength)
        # Suppress the native accent spill into adjacent unmarked syllables.
        ok=np.zeros(len(st),bool)
        for j in np.flatnonzero(strength):
            a,b=lo[j],hi[j]
            ok[a:b]=True
        x[~ok]=0.
        st+=1.75*x;db+=2.9*x;time*=1.+.16*x
        sat=int((np.abs(st)>5.+1.e-9).sum()),int((np.abs(db)>6.+1.e-9).sum())
        st=np.clip(st,-5.,5.);db=np.clip(db,-6.,6.)
    for cue in part.cues:
        ms=plan.extras[cue.order]['duration']
        if ms is None:continue
        selected=(mask==cue.order)
        count=int(selected.sum())
        target=round(ms/5.)
        if not .5*count<=target<=2.*count:
            raise ValueError(f'“{cue.word}”原有发音约 {count*5} 毫秒，指定时长请在一半到两倍之间。')
        # Keep relative syllable timing and any intended emphasis. Gaps have no owner.
        time[selected]*=target/time[selected].sum()
    for j,ms in part.pauses:
        a,b=hi[j],lo[j+1]
        frames=round(ms/5.)
        if b>a:
            time[a:b]=frames/(b-a) if frames else 1.e-8
        elif frames:raise ValueError('此处没能建立停顿，请检查字序。')
    assert np.all(np.isfinite(time))and (time>0).all()
    return st,db,time,owner,mask,sat

def apply(plan,part,stage,state):
    """Return the same vlx control if idle. A new pitch re-evaluates pressure on the cached route."""
    v=stage.v
    t=state.z.track
    st,db,duration,owner,mask,sat=shape(plan,part,t)
    z,fine=state.z,state.fine
    if np.any(st):
        freq=v2.desired(t,st)
        delta=v2.retarget(state.source,state.b,state.adj,state.body,state.tuned,freq)
        z=v2.change(v2.preserve(state.boundary,delta),freq)
        _,fine,_=v.selected_contrasts(stage.s.a,state.b,state.sel,stage.s.midpoints,stage.s.curvature,z)
    z,fine=P.timed(z,fine,db,duration)
    v.check_control(z)
    if not np.all(np.isfinite(fine)):raise ValueError('细节控制含无效数值。')
    lo,hi=bounds(z.track.spans)
    for j,ms in part.pauses:
        assert abs(int(lo[j+1]-hi[j])-round(ms/5.))<=1
    return z,fine,owner,(st,db,duration,mask),sat
