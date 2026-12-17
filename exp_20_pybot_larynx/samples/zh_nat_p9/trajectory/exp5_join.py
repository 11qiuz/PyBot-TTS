from exp5_graph import *
from exp5 import _DEFAULT,_stretch,_blend,_fade,_silence
from tools.naturalness.zh_p9_trajectory import _syllable
from tools.naturalness.zh_p9_trajectory_rhythm import Rhythm
from tools.naturalness.zh_p9_trajectory_cadence import close_voicing

def stretch(x,at):
    loc=at.clip(0,len(x)-1)
    j=loc.astype(int)
    d=loc-j
    z=x[j]+(x[(j+1).clip(max=len(x)-1)]-x[j])*d[:,None]
    z[:,0]=x[loc.round().astype(int),0]
    return z

def changes(a,b,loc,n):
    w=np.clip((loc+n)/(2.*n),0.,1.)
    return .5-.5*np.cos(w*np.pi)

def prepare(v,ix,u,p):
    token=v.tokens[ix]
    x=v.read(ix).astype(float)
    f=x[:,0]
    voiced=f>60
    f[voiced]=238.*np.exp2(np.clip(np.log2(f[voiced]/token['register']),-.96,.97))
    gain=p.level*np.clip(u['gain_db']-token['db']-21.5,-7.,7.)
    x[:,1]+=gain
    x[:,8]+=gain*DB*16.
    return x

def rime(v,w,s,p,rate):
    # Incoming and outgoing paths share the rime (or its coda). Preserve the
    # entire onset from the incoming transition, including the release.
    ta,tb=v.tokens[s.head],v.tokens[s.tail]
    a=prepare(v,s.head,w,p)
    split=int(ta['split'])
    left=a[split:]
    pre=a[:split]
    if s.head==s.tail:
        right=left
        ac=bc=(len(left)-1)*.5
    else:
        right=prepare(v,s.tail,w,p)[int(tb['split']):]
        ac=s.incoming*(len(left)-1)
        bc=s.outgoing*(len(right)-1)
    native=ac+len(right)-bc
    expected=w['duration_ms']/5.
    on=w['onset_ms']/5 if w['onset'] else 0.
    n=max(7,round(((1.-p.duration)*native+p.duration*max(7.,expected-on))/rate))
    k=max(1,round(((1.-.48*p.duration)*split+.48*p.duration*on)/rate)) if split else 0
    if s.head==s.tail:
        post=_stretch(left,n)
        alpha=np.linspace(0.,1.,n)
        cut=None
    else:
        user=np.linspace(0.,native-1,n)
        rel=user-ac
        head=stretch(left,user)
        tail=stretch(right,rel+bc)
        overlap=np.maximum(.51,np.minimum.reduce([ac,bc,len(left)-ac,len(right)-bc,6.*p.blend]))
        alpha=changes(head,tail,rel,overlap)
        post=head+alpha[:,None]*(tail-head)
        both=(head[:,0]>60)&(tail[:,0]>60)
        post[~both,0]=np.where(alpha<.5,head[:,0],tail[:,0])[~both]
        cut=int(abs(rel).argmin())
    alpha=np.r_[np.zeros(k),alpha]
    x=np.concatenate((_stretch(pre,k),post))
    pos=(np.arange(len(x))-k+.5)/n
    target=np.interp(pos,[.2,.5,.8],w['f0_3pt_st'])
    f=x[:,0]
    v=f>60
    st=12*np.log2(np.maximum(f,60.)/238.)
    miss=(1.-alpha)*float(ta['tone']!=w['tone'])+alpha*float(tb['tone']!=w['tone'])
    mix=p.pitch+(.94-p.pitch)*miss
    st=(1.-mix)*st+mix*target
    f[v]=238.*np.exp2(np.clip(st[v],-12.,11.)/12.)
    return x,k,None if cut is None else cut+k

def ramp(raw,spans,p):
    v=raw[:,0]>60
    k=np.flatnonzero(v)
    if len(k)<3:return
    st=np.interp(np.arange(len(raw)),k,12*np.log2(raw[k,0]/238.))
    macro=gf(st,4.6)
    jump=gf(st,1.1)-macro
    dest=macro+jump*.55+p.shift*(st-gf(st,1.08))*.47
    raw[k,0]=238.*np.exp2(np.clip(dest[k],-12.,11.)/12.)

def build(g,txt,p=Policy(),cadence=None,cfg=None,planned=None):
    if not cfg:cfg=_DEFAULT
    units=plan(txt) if planned is None else planned
    v=g.v
    if cfg.rhythm and planned is None:
        if not hasattr(v,'rhythm'):v.rhythm=Rhythm(v)
        v.rhythm.apply(units,cfg.rhythm)
    scale=cfg.rate
    if cadence:
        cadence.plan(units)
        scale=cadence.rate(cfg.rate)
    parts=[_silence(8)]
    spans,idx,matches,marks=[],[],[],[]
    begin=0
    pos=8
    for i,t in enumerate(units):
        final=i+1==len(units)
        if not final and t['pause_after_ms']<35:continue
        seg=units[begin:i+1]
        try:
            path=g.route(seg,p)
        except KeyError as err:
            print('fallback',txt,err,flush=True)
            orig=select(v,seg,cfg)
            path=[Match(int(id),int(id),.5,.5,0.,'fallback') for id in orig]
        for j,(w,s) in enumerate(zip(seg,path)):
            if s.kind=='fallback':
                x,k=_syllable(v,s.head,w,replace(cfg,rate=scale))
                mark=None
            else:x,k,mark=rime(v,w,s,p,scale)
            end=j+1==len(path)
            if cadence:
                n=cadence.nucleus_length(len(x)-k,w,end)
                if mark is not None:mark=round(k+(mark-k)*n/(len(x)-k))
                x=np.concatenate((x[:k],_stretch(x[k:],n)))
                cadence.contour(x,k,w,end)
            if not j:_fade(x,True)
            elif s.kind=='fallback':_blend(parts[-1],x)
            if end:_fade(x,False)
            parts.append(x)
            idx.append(s.head)
            matches.append(s)
            spans.append((pos,pos+k,pos+len(x)))
            marks.append(None if mark is None else pos+mark)
            pos+=len(x)
        k=8 if final else round(t['pause_after_ms']/5./cfg.rate)
        if cadence:k=cadence.pause_length(t,final,cfg.rate)
        parts.append(_silence(k))
        pos+=k
        begin=i+1
    raw=np.concatenate(parts)
    ramp(raw,spans,p)
    control=decode(raw)
    if cfg.bridge:bridge_vowels(control,spans)
    res=Utterance(units,np.array(idx),spans,control)
    res.joins=matches
    res.marks=marks
    return res

def trials():
    return {'first':Policy(guard=1.),'dp':Policy(guard=1.1,source=.8,pitch=.64,duration=.74,coupler=1.7,level=.58,contiguous=1.6),
            'soft':Policy(guard=.55,source=1.35,pitch=.3,duration=.25,coupler=.65,level=.19,contiguous=.68)}
def generate(d):
    v=Voice();g=Graph(v)
    for k in [0,4,7,8,13,26,29,31]:
        t=textset()[k]
        print(k,t)
        q=controls(v,t,_DEFAULT,cadence=Cadence(1.,1.))
        emit(f'bz_base_{k}',q,v)
        basic=controls(v,t,_DEFAULT)
        emit(f'bz_less_{k}',basic,v)
        for nm,p in d.items():
            u=build(g,t,p)
            out=list(zip(u.units,u.joins))
            print(nm,''.join(w['hanzi']+('|' if s.head!=s.tail else '') for w,s in out),
                  'ok',np.mean([s.head==s.tail for w,s in out]).round(2),
                  'tones',np.mean([v.tokens[s.head]['tone']==w['tone'] for w,s in out]).round(2),flush=True)
            emit(f'bz_{nm}_{k}',u,v)
if __name__=='__main__':generate(trials())
