from exp6_hom import *
from exp5 import _DEFAULT
from tools.naturalness.zh_p9_trajectory import _syllable,_fade,_blend,_silence
from tools.naturalness.zh_p9_trajectory_cadence import close_voicing

@dataclass(frozen=True)
class Speak:
    register:float=1.
    pitch:float=1.
    anchor:float=.93
    air:float=.0
    dynamics:float=.0
    crisp:float=.12
    taper:float=.85
    span:float=.52
    pitchmotion:float=.0
    brightness:float=.0
    release:float=.0
    relax:float=1.
    full:float=1.

def expressive(u,m,opt=Speak()):
    c=u.control.copy()
    f=c.f0_hz;v=c.voiced
    db=rms_db(c.log_env)
    hz=m.voiced.hz
    ratio=m.voiced.pitch_scale*m.excursion
    # Extent follows the reference. Do not move a lexical contour independently
    # just to align nearest peaks.
    f[v]=np.clip(hz*opt.register*(f[v]/238.)**(ratio*opt.pitch),60.,455.)
    X=c.log_env[v]
    Y=axis(FREQ,hz,hz,1.,f[v],opt.anchor,inv=True)
    Y=sample_freq(X,Y*(1024./24000))
    Y+=opt.crisp*(Y-gf(Y,4.,axis=1))
    if opt.brightness:
        Y+=DB*opt.brightness*np.log2(np.clip(FREQ,175,7200)/990)
    c.log_env[v]=Y+DB*(db[v]-rms_db(Y))[:,None]
    c.bap[v]=np.clip(c.bap[v]+opt.air,.004,.99)
    if opt.taper:close_voicing(c,db,opt.taper)
    return c

def onetake(v,units,model):
    cfg=replace(_DEFAULT,rate=model.cadence.rate(1.),duration_mix=.69,pitch_mix=.62,pronunciation_weight=1.)
    path=select(v,units,cfg)
    parts=[_silence(8)];spans=[];pos=8
    for i,(w,ix) in enumerate(zip(units,path)):
        x,k=_syllable(v,ix,w,cfg)
        if not i or units[i-1]['pause_after_ms']>=35:_fade(x,True)
        elif ix!=path[i-1]+1:_blend(parts[-1],x)
        end=i==len(units)-1 or w['pause_after_ms']>=35
        if end:_fade(x,False)
        spans.append((pos,pos+k,pos+len(x)))
        parts.append(x);pos+=len(x)
        if end:
            ns=8 if i==len(units)-1 else round(w['pause_after_ms']/5./cfg.rate)
            parts.append(_silence(ns));pos+=ns
    c=decode(np.concatenate(parts))
    bridge_vowels(c,spans)
    return Utterance(units,path,spans,c)
def mono(b,g,h,m,y,txt):
    c=suite()['long']
    w=repair(plan(txt));m.plan(w,c)
    a=onetake(b,w,y)
    o=m.paint(a,c)
    return dict(adapt=expressive(o,y),native=expressive(o,y,Speak(anchor=0.,crisp=0.,taper=.0,pitch=1.15)))
def trial(speakers,ids,fn=mono,graph=Graph):
    v=Voice()
    h=Phrase(v);m=Motion(v,h)
    for sp in speakers:
        e,y=voice(v,sp);adjust(y)
        b=atlas(sp)
        g=graph(b)
        print('ready',sp,y.voiced.hz,flush=True)
        for i in ids:
            txt=textset()[i]
            arms=fn(b,g,h,m,y,txt)
            for tag,c in arms.items():render(sp+'_'+tag+'_'+str(i),c,y,seed=STUDIO_SEED+i)
            print('done',sp,i,flush=True)
if __name__=='__main__':trial(SPEAKERS[:2],[0,4,7,13,8,26,30])
