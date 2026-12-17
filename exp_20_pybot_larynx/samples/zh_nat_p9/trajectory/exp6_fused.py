"""Pair a consonant-rich Mandarin path with a register-matched rime atlas."""
from exp6_mixed import *
from exp4_duet import align
from exp6 import _masks
from scipy.ndimage import gaussian_filter,maximum_filter1d
from scipy.linalg import solve_banded
@dataclass(frozen=True)
class Merge:
    strength:float=.87
    core:float=.74
    sync:float=.77
    carry:float=.26
    ap:float=.68
    detail:float=.36
    guard:float=.0
    effort:float=.17
    edge:float=.0
    xy:float=.0
    shift:float=.0

def warp(aa,bb,sigma=2.7):
    """An approximate one-dimensional registration of the two vowel shapes.
    Align ridges on a log-frequency grid, allowing up to four small Mel bins
    local displacement; retain H1 and the highest band at their own positions.
    """
    X=shape(interp(aa,FREQ,BAND))
    Y=shape(interp(bb,FREQ,BAND))
    a=gf(X,2.2,axis=1);b=gf(Y,2.2,axis=1)
    A=gf(a,3.,axis=1)-a
    B=gf(b,3.,axis=1)-b
    cost=[]
    for k in range(-5,6):
        moved=np.roll(b,k,axis=1)
        closer=np.roll(B,k,axis=1)
        q=(a-moved)**2+2.8*(A-closer)**2
        q=gaussian_filter(q,(2.7,2.15))
        cost.append(q+.010*k**2)
    C=np.array(cost)
    C-=np.min(C,axis=0)[None,:]
    w=np.exp(-C/.041)
    d=np.einsum('ktf,k->tf',w,np.arange(-5,6))/w.sum(0)
    r=np.interp(BAND,[0,200,590,1450,2400,4600,7200,12000],[0,.0,.85,1.,1.,1.,.38,0])
    d=gf(d*r,sigma,axis=1)
    return interp(d,BAND,FREQ)
def deform(x,d):
    bins=95*np.log1p(FREQ/600.)/np.log(21.)
    at=600.*np.expm1((bins[None,:]+d).clip(0,95)*np.log(21.)/95)
    return sample_freq(x,at/(24000./1024))
def fuse(u,c,b,m,opts):
    x,q,reliable,phase=align(u,c,b,m)
    alpha=np.zeros(len(c.voiced));lead=np.zeros_like(alpha)
    for (l,s,r),w in zip(u.spans,u.units):
        pre=w['onset']
        pos=np.arange(r-s)
        up=np.clip(pos/max(3,min(9,(r-s)//3)),0.,1.)
        tail=np.clip((r-s-1-pos)/max(3,min(7,(r-s)//4)),0.,1.)
        strength=np.maximum(.28,np.minimum(up,tail))**.65
        if pre in ('','m','l','r','n'):
            strength=np.maximum(.78,strength)
            alpha[l:s]=.62
        else:
            lead[l:min(r,s+4)]=1.
            if pre in ('zh','sh','ch','z','s','c','r','j','q','x'):
                strength*=np.clip(pos/9.,.0,1.)
        alpha[s:r]=strength
    active=(q[:,0]>60.)&c.voiced
    level=gf(reliable*.36+alpha*.64,1.15)*active
    a=x[:,8:];f=q[:,8:]
    shift=warp(a,f)
    bar=gf(a,3.,axis=1)
    smooth=gf(f,3.,axis=1)
    H=[]
    for option in opts:
        goal=c.copy()
        support=np.interp(FREQ,[0,175,460,1800,2600,3700,6700,9400,12000],
                    [1.,1.,option.core,option.core,option.core,.96,.98,.74,.29])
        weight=np.clip(level[:,None]*option.strength*support[None,:],0.,1.)
        a1=deform(a,option.sync*shift*weight)
        b1=deform(f,-option.sync*shift*(1.-weight))
        texture=a1+weight*(b1-a1)
        texture+=4.*option.detail*weight*(1.-weight)*(texture-gf(texture,4.1,axis=1))
        if option.guard:
            w=np.interp(FREQ,[0,175,500,2800,4300,12000],[0.,.0,1.,1.,.0,.0])
            texture-=option.guard*w*gf(texture-a,2.3,axis=1)
        # Preserve the original consonant and level trajectory.
        db=x[:,1]+option.effort*level*(q[:,1]-x[:,1]).clip(-7.,7.)
        goal.log_env[active]=texture[active]+DB*(db[active]-rms_db(texture[active]))[:,None]
        delta=q[:,2:8]-c.bap
        goal.bap[active]=np.clip(c.bap+option.ap*level[:,None]*delta,.004,1.)[active]
        H.append(goal)
    return H

def testset():
    return dict(syn=Merge(),more=Merge(1.5,.85,.85,detail=.28),body=Merge(1.23,.45,.93,detail=.42),plain=Merge(.93,.85,0.,detail=.37))

def inputs(m,g,b,y,txt,c=None,p=None):
    c=c or suite()['long']
    words=repair(plan(txt));m.plan(words,c)
    # Always build a second path from the *same* text and timing, with
    # independent candidate controls. Never refer to the target utterance.
    units=[w.copy() for w in words]
    u=mixed(g,words,y.cadence.rate(1.),p or replace(methods()['flow'],seam=2.65,neighbor=3.3))
    m.paint(u,c)
    a=mixed(b,units,y.cadence.rate(1.),Mix())
    m.paint(a,c)
    return u,a

def trial6(speakers,ids):
    v=Voice()
    h=Phrase(v);m=Motion(v,h);g=MixGraph(v)
    base=fragments(v)
    options=testset()
    for sp in speakers:
        e,y=voice(v,sp);adjust(y)
        b=MixGraph(atlas(sp))
        color=Color(base,e.frames,replace(STANDARD,bite=.25,ap=.88))
        for i in ids:
            txt=textset()[i]
            u,a=inputs(m,g,b,y,txt)
            mat=expressive(a,y)
            x=y.convert(u)
            orig=color.apply(u,x,y)
            runs=dict(fbase=orig,falt=x,mm=mat)
            for start,c in (('',orig),('h',x)):
                R=fuse(u,c,a,mat,list(options.values()))
                for name,r in zip(options,R):runs[start+name]=r
            for tag,r in runs.items():render(sp+'_'+tag+'_'+str(i),r,y,seed=STUDIO_SEED+i)
            print(sp,i,flush=True)
if __name__=='__main__':trial6(SPEAKERS[:2],[4,0,7,8,13,26,30])
