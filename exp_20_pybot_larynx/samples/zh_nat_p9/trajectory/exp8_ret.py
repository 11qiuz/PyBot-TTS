"""Retain articulation across consonant releases and across vowel joins."""
from exp8_syntax import *
from exp5 import _stretch,_silence,_fade
from exp5_join import prepare
from scipy.ndimage import median_filter

@dataclass(frozen=True)
class Track(Mix):
    seam:float=2.42
    neighbor:float=3.12
    source:float=1.
    coupler:float=1.14
    blend:float=.65
    guard:float=.85
    duration:float=.72
    level:float=.39
    native:float=.0
    lanczos:float=.90
    texture:float=.0
    edge_slope:float=.50
    pace:float=1.
    short:float=0.
    natural:float=.0
    onset_scale:float=.55
    keep_vuv:float=.0

def point(x,j,weight=1.):
    """Keep the release and voicing decision at the nearest valid frame.
    Interpolate smoother control components using a finite-window sinc.
    """
    if not len(j):return np.zeros((0,x.shape[1]))
    if not len(x):raise ValueError('missing source')
    if len(j)==len(x) and np.max(abs(j-np.arange(len(x))))<.0001:return x.copy()
    pos=j.clip(0.,len(x)-1)
    n=pos.round().astype(int)
    z=stretch(x,pos)
    if weight<=0. or len(x)<5:return z
    center=pos.astype(int)
    indices=center[:,None]+np.arange(-4,6)[None,:]
    distance=indices-pos[:,None]
    loc=indices.clip(0,len(x)-1)
    kernel=np.sinc(distance)*np.sinc(distance/5.)
    # Keep shape detail away from the edges of a release. Do not create
    # extra spectral peaks between a closure and a bright plosive.
    kernel/=kernel.sum(1,keepdims=True)
    sinc=np.einsum('ik,ikj->ij',kernel,x[loc])
    q=gf(x[:,1],.73)
    activity=np.exp(-.007*(q[np.minimum(n+1,len(x)-1)]-q[np.maximum(n-1,0)])**2)
    same=(x[n,0]>60)==(x[center,0]>60)
    k=weight*activity*np.where(same,1.,.3)
    z[:,1:]+=k[:,None]*(sinc[:,1:]-z[:,1:])
    z[:,2:8]=z[:,2:8].clip(.004,1.)
    return z
def stretch8(x,n,p):
    if n==len(x):return x.copy()
    return point(x,np.linspace(0.,len(x)-1,n),p.lanczos)
def rime8(v,w,s,p,rate):
    A,B=v.tokens[s.head],v.tokens[s.tail]
    x=prepare(v,s.head,w,p)
    l=int(A['split'])
    left=x[l:]
    split=x[:l]
    same=s.head==s.tail
    right=left if same else prepare(v,s.tail,w,p)[int(B['split']):]
    i=j=(len(left)-1)*.5
    if not same:
        i=s.incoming*(len(left)-1)
        j=s.outgoing*(len(right)-1)
    native=i+len(right)-j
    stim=max(7.,(w['duration_ms']-w['onset_ms'])/5.)
    desired_onset=w['onset_ms']/5. if w['onset'] else 0.
    duration=p.duration
    fac=p.pace/rate
    final=max(7,int(round(native*(stim/max(1.,native))**duration*fac)))
    onset=max(1,int(round((l+p.onset_scale*duration*(desired_onset-l))*fac))) if l else 0
    if same:
        y=stretch8(left,final,p)
        cut=None
    else:
        # Preserve both articulatory endpoints. In the center, only fade
        # on the selected common rime, never across the following release.
        loc=np.linspace(0,native-1,final)
        if p.native>0.:
            free=max(0.,native-6.)
            past=i/max(1.,native-1)*(final-1)
            lag=np.arange(final)-past
            drift=p.native*np.exp(-.5*(lag/4.)**2)
            loc+=drift*(lag+i-loc)
            loc=np.maximum.accumulate(loc)
        rel=loc-i
        prev=point(left,loc,p.lanczos)
        nxt=point(right,rel+j,p.lanczos)
        span=max(.66,min(i,j,len(left)-i,len(right)-j,6.*p.blend))
        wgt=np.clip(.5+rel/(2.*span),0.,1.)
        mix=.5-.5*np.cos(wgt*np.pi)
        y=prev+mix[:,None]*(nxt-prev)
        both=(prev[:,0]>60)&(nxt[:,0]>60)
        y[~both,0]=np.where(mix<.5,prev[:,0],nxt[:,0])[~both]
        if p.texture:
            weight=4.*mix*(1.-mix)
            da=prev[:,8:]-gf(prev[:,8:],1.5,axis=0)
            db=nxt[:,8:]-gf(nxt[:,8:],1.5,axis=0)
            y[:,8:]+=p.texture*weight[:,None]*((1-mix)[:,None]*da+mix[:,None]*db)
        cut=int(abs(rel).argmin())
    z=np.vstack([stretch8(split,onset,p),y])
    k=z[:,0]>60.
    # The independent phrase pass will overwrite the broad pitch contour.
    # Retain local curvature while constructing a safe lexical fallback.
    frac=(np.arange(len(z))-onset+.5)/final
    pitch=np.interp(frac,[.2,.5,.8],w['f0_3pt_st'])
    z[k,0]=238.*np.exp2((p.pitch*pitch[k]+(1.-p.pitch)*12.*np.log2(z[k,0]/238.))/12.)
    return z,onset,(None if cut is None else cut+onset)

def layouts():
    return dict(chip=Track(lanczos=0.),sinc=Track(lanczos=1.,native=.7,texture=.56,duration=.72),
                free=Track(lanczos=.93,native=.90,texture=.44,duration=.14,blend=.46),
                same=Track(lanczos=1.,duration=.0,blend=.54))
def say(g,M,P,txt,track,style=suite()['long'],rate=1.,pc=ParseCfg()):
    w=P.plan(plan(txt),pc)
    M.plan(w,style)
    u=mixed(g,w,rate,track,bridge=style.bridge,render_fn=rime8)
    return M.paint(u,style)
def runone(i,v,g,h):
    if not hasattr(g,'M'):
        g.P=Scan(v,limit=0)
        g.G=MixGraph(v)
        g.M=Motion(v,h)
    return {key:say(g.G,g.M,g.P,text8(i),p) for key,p in layouts().items()}
def build8(v):
    h=Phrase(v)
    P=Scan(v,limit=0)
    G=MixGraph(v)
    M=Motion(v,h)
    return h,P,G,M
def demo():
    v=Voice();h,P,G,M=build8(v)
    for i in [50,22,46,15,104,107,126,129,134,133]:
        txt=text8(i)
        print(i,txt,flush=True)
        for key,p in layouts().items():
            u=say(G,M,P,txt,p)
            save8(f'bz_{key}_{i}',u.control,v)
if __name__=='__main__':demo()
