from exp4 import *
from exp4_native import setup
from exp4_malesrc import init as src_init
from tools.naturalness.zh_p9_trajectory import _stretch
from scipy.ndimage import gaussian_filter1d as gf
from exp4 import _masks
from exp4_prior import Middle
from scipy.spatial.distance import cdist

def frames(c):
    return np.column_stack([c.f0_hz, rms_db(c.log_env), c.bap, shape(c.log_env)])
def batch(n,cm,ch,u):
    c=n.convert(u)
    who=ch[u.path]
    loc=np.zeros(len(c.voiced))
    for k,(l,s,r) in zip(who,u.spans):
        loc[l:r]=k
    for k in np.unique(who):
        chosen=loc==k
        q=cm[k].convert(u)
        c.log_env[chosen]=q.log_env[chosen]
        c.bap[chosen]=q.bap[chosen]
    return c

def soft_align(x,y,sigma=.14):
    # Softening the monotonic phase constraint allows for a transition in
    # the vowel that was timed differently by the two speakers.
    if len(x)<=3 or len(y)<=3:return _stretch(y,len(x))
    pos=np.linspace(0.,1.,len(x))
    fy=np.linspace(0.,1.,len(y))
    mask=(BAND>190)&(BAND<3700.)
    def q(a):
        z=shape(interp(a[:,8:],FREQ,BAND)[:,mask])
        return np.column_stack((z/np.sqrt(z.shape[1]),(a[:,0]>50)*1.3,a[:,1]/12.))
    cost=cdist(q(x),q(y),'sqeuclidean')
    cost+=((pos[:,None]-fy[None,:])/sigma)**2
    cost=np.maximum(cost-cost.min(1,keepdims=True),0.)
    mass=np.exp(-cost/.74)
    phase=(mass@fy)/mass.sum(1)
    phase=(.12*pos+.88*gf(phase,.91))
    phase=np.maximum.accumulate(phase)
    idx=np.floor(phase*(len(y)-1)).astype(int)
    w=phase*(len(y)-1)-idx
    z=(1.-w[:,None])*y[idx]+w[:,None]*y[(idx+1).clip(max=len(y)-1)]
    z[:,0]=y[np.rint(phase*(len(y)-1)).astype(int),0]
    return z
def align(u,c,a,h):
    x=frames(c)
    y=frames(h)
    q=x.copy()
    w=np.zeros(len(x))
    tide=np.zeros(len(x))
    for (l,s,r),(L,S,R),z in zip(u.spans,a.spans,u.units):
        hold=z['onset'] in ('l','r','m','n','')
        if s>l and S>L:
            q[l:s]=soft_align(x[l:s],y[L:S])
            w[l:s]=.75 if hold else .18
        q[s:r]=soft_align(x[s:r],y[S:R])
        w[s:r]=np.interp(np.linspace(0.,1.,r-s),[0.,.24,.8,1.],[.65 if hold else .32,1.,1.,.69])
        tide[s:r]=np.linspace(0.,1.,r-s)
    ok=c.voiced & (q[:,0]>60.)
    w*=np.clip((x[:,1]+40.)/13.,.2,1.)
    w*=np.clip((q[:,1]+40.)/13.,.2,1.)
    w=gf(w,1.4)
    w[~ok]=0.
    return x,q,w,tide

def blend(o,x,y,w,tide,power=.75,mix=.36,level=.0,normalize=True):
    c=o.copy()
    v=c.voiced
    f=np.interp(FREQ,[0.,175.,400.,1400.,2200.,3200.,6200.,12000.],[.98,1.,mix,mix,mix*1.1,.96,1.,1.])
    keep=power*w
    bias=(y[:,8:]-x[:,8:])
    # Normalize per band. Avoid washing out resonances if the two trajectories
    # have slightly shifted formant frequencies.
    if normalize:
        z=gf(bias,3.,axis=1)
        bias=.5*z+.5*bias
    d=bias*keep[:,None]*f
    inv=x[:,8:]+gf(d,.85,axis=0)
    if normalize:
        q=gf(inv,8.,axis=1)
        high=inv-q
        inv+=.47*keep[:,None]*f*(1.-keep[:,None]*f)*high
    db=x[:,1]+level*w*(y[:,1]-x[:,1]).clip(-4.,4.)
    c.log_env[v]=inv[v]+DB*(db[v]-rms_db(inv[v]))[:,None]
    c.bap[v]=np.clip(x[v,2:8]+.82*keep[v,None]*(y[v,2:8]-x[v,2:8]),.004,1.)
    return c

arms=['du_partial','du_high','du_mixed','du_full']
options=dict(mode=sys.argv[2] if len(sys.argv)>2 else 'both',keys=['welt','ssb0073'],workers=2)
def init(v,e,m):
    n,cm,ch,strong,fl=src_init(v,e,m)
    return n,cm,ch
def resolve(arm,m,u,params,pre,txt):
    n,cm,ch=params
    if 'vals' not in pre:
        a=controls(n.voice,txt,n.settings,cadence=n.cadence)
        q=batch(n,cm,ch,a)
        c=m.convert(u)
        pre['vals']=c,align(u,c,a,q)
    c,vals=pre['vals']
    args={'du_partial':(.68,.54,.35,True),'du_high':(1.,.23,.5,True),
          'du_mixed':(.89,.73,.62,False),'du_full':(1.05,.91,.48,False)}[arm]
    return blend(c,*vals,*args),dict(coh_mix=n.art.phase)
