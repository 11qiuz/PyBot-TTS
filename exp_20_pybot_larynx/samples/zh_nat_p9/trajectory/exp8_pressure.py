"""Speaker-independent effort and articulation trial (only train controls)."""
from exp8_breath import *
from exp8_cond import present

@dataclass(frozen=True)
class Transient:
    level:float=.86
    curve:float=.8
    give:float=.77
    decay:float=1.
    color:float=.34
    tilt:float=.19
    floor:float=-10.
    duration:float=.92
    duration_on:float=.86
    inherit:float=0.
    focus:float=1.
    precut:float=0.
    post:float=.0
    fast:float=0.

def loadp(v):
    h=Phrase(v)
    return Scan(v,limit=0),MixGraph(v),Arcs(v,h,JointModel(v,h))
def styles():
    a=replace(variations()['read'],tilt=0.,vol=0.,local=0.,color=0.)
    t=Transient()
    return dict(reg=(a,replace(t,level=.82,give=.0,tilt=.0,color=.0,curve=.0,duration=.72,duration_on=.55)),
          pool=(a,t),plan=(replace(a,contour=.49,dynamic=.46,length=.44,emphasis=.52),replace(t,give=.17,color=.50)),
          wave=(replace(a,contour=1.,dynamic=1.2,length=1.,emphasis=.81,anchor=.65),replace(t,give=1.,curve=.91,color=.51,decay=1.4,tilt=.30,post=.49)))

def get_time(w,l,s,r):
    i=np.arange(l,r)
    a=(i-s+.5)/(r-s)
    z=np.where(i<s,N_ON*(i-l+.5)/max(1,s-l),N_ON+a*N_VO)-.5
    return i<s,np.clip(z,0.,N-1),.5-.5*np.cos(np.pi*np.clip((a-.23)/.54,.0,1.))
def effort(u,A,t):
    c=u.control
    db=rms_db(c.log_env)
    lev=np.zeros_like(db)
    noise=lev.copy()
    shape=lev.copy()
    for w,(l,s,r) in zip(u.units,u.spans):
        a,b,L,R=w['pair']
        y=w['expect']
        on,z,right=get_time(w,l,s,r)
        tmp=np.arange(N)
        similar=A.features.consonant[a]==(1 if w['onset'] in ('b','d','g') else 2 if w['onset'] in ('p','t','k') else
          3 if w['onset'] in ('zh','j','z') else 4 if w['onset'] in ('ch','q','c') else
          5 if w['onset'] in ('f','s','x','h','sh') else 6 if w['onset'] in ('l','m','n','r') else 7)
        weight=t.give*np.where(on,.73 if similar else .0,1.)
        weight*=np.where(w['tone']==5,1.,np.where(z>=.83*N, .84,1.))
        def use(key):
            x1=np.interp(z,tmp,y[key])
            x2=np.interp(z,tmp,A.r[a,key])*(1.-right)+np.interp(z,tmp,A.r[b,key])*right
            return x1+weight*x2
        target=use(EFFORT).clip(-29.,8.)
        voice=use(VOICING).clip(.0,1.)
        air=use(PERIOD).clip(.0,1.)
        slope=use(BRIGHT)
        x=db[l:r]
        cent=np.percentile(x,75.)
        diff=target-(x-cent)
        g=(w['target_db']-cent)*t.level
        mask=np.where(on,.59 if similar else .36,1.)*np.clip((x+51.)/17.,.0,1.)
        # Keep fricatives intelligible and preserve sub-10 ms variations.
        d=gf(diff,1.25)
        d=np.where(d<0.,d*t.decay,d)
        lev[l:r]=np.clip(g,-8.,8.)*np.where(on,.81,1.)+t.curve*d.clip(t.floor,6.)*mask
        noise[l:r]=np.maximum(air-.12,.94-voice)*np.where(on,.32,1.)
        shape[l:r]=slope
    gain=gf(lev,1.36)*np.clip((db+57.)/16.,.0,1.)
    c.log_env[:]+=DB*gain[:,None]
    if t.tilt:
        y=c.log_env
        offset=t.tilt*gf(gain,1.86).clip(-6.,4.)
        tilt=np.log2(FREQ.clip(115.,7600.)/800.)
        y+=DB*offset[:,None]*tilt[None,:]
        y+=DB*(db+gain-rms_db(y))[:,None]
    if t.color:
        v=c.voiced
        n=gf(noise,1.25).clip(.0,1.)
        c.bap[v,:4]=np.clip(c.bap[v,:4]+t.color*n[v,None]*[.85,.78,.57,.31],.004,.79)
    return u
def buildp(P,G,A,txt,a,t,rate=1.,show=False):
    words=P.plan(plan(txt))
    A.plan(words,a,show)
    track=Track(lanczos=.93,native=.65,texture=.29,duration=t.duration,onset_scale=t.duration_on)
    u=mixed(G,words,rate,track,bridge=a.revoice,render_fn=rime8)
    A.paint(u,a)
    return effort(u,A,t)
def outp(m,u,t):
    b=m.convert(u)
    if t.post:
        x=rms_db(u.control.log_env)
        y=rms_db(b.log_env)
        z=x-y
        v=b.voiced
        b.log_env[:]+=DB*t.post*(gf(z-np.median(z[v]),1.21)*np.clip((x+47.)/16.,0.,1.)).clip(-5.,4.)[:,None]
    return b
def one(sp,ids=None):
    v=Voice();P,G,A=loadp(v)
    if sp!='bz':
        e,m=voice(v,sp);adjust(m,1.29);speed=m.cadence.rate(1.)
    else:m=v;speed=1.
    for i in (ids if ids is not None else ([50,22,46,1,40,7,104,126,129] if sp=='bz' else [4,7,0,8,13,26,29,33])):
        txt=text8(i) if sp=='bz' else textset()[i]
        for k,(a,t) in styles().items():
            u=buildp(P,G,A,txt,a,t,speed)
            b=u.control if sp=='bz' else outp(m,u,t)
            save8(f'{sp}_{k}_{i}',b,m,seed=(2026 if sp=='bz' else STUDIO_SEED+i))
            if sp=='bz' and i==50 and k=='pool':
                for x,y in zip(present(real(names()[i][0])),present(u)):print(x,'   ',y)
        print(sp,i,txt,flush=True)
def runone(i,v,g,h):
    if not hasattr(g,'m'):g.m=loadp(v)
    return {k:buildp(*g.m,text8(i),a,t) for k,(a,t) in styles().items()}
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(one,['bz','welt','ssb0005','ssb0073','sparkle']))
