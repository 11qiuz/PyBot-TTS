from exp4 import *
from exp4_notes import landmarks,frame
from dataclasses import dataclass
from scipy.ndimage import gaussian_filter1d as gf,uniform_filter1d
from scipy.signal import find_peaks

@dataclass(frozen=True)
class Tempo(Cadence):
    mix:float=1.
    rescue:float=.25
    def rate(self,requested):
        t=self.interval_ratio
        return requested/(1.+1.15*(t-1.)*(1.-self.rescue*(t<1.)))
    def nucleus_length(self,n,u,last):
        prior=super().nucleus_length(n,u,last)
        _,stress,phase=u['accent']
        # Match rhythmic ratios, prevent double application of punctuation lengthening.
        breath=u['punct_after'] in ('。','？','！','.','?','!')
        if last:
            fac=.938+.028*stress+.034*breath+.013*(u['tone']==3)
            if u['tone']==5:fac-=.024
        else:
            fac=1.050+.128*stress+.046*phase**2
        return max(6,round((1-self.mix)*prior+self.mix*n*fac))
    def pause_length(self,u,final,requested):
        n=super().pause_length(u,final,requested)
        if final:return n
        if u['punct_after'] in ('。','！','？','.','!','?'):
            target=max(n,round(68/requested))
        elif u['punct_after'] in ('，',',','、',';','；'):
            target=round(.87*n)
        else:target=n
        return round(n+self.mix*(target-n))

def analyze(x):
    f=x[:,0]
    level=x[:,1]
    keep=(f>60.)&(level>np.percentile(level,95)-23.)
    sounding=np.flatnonzero(keep)
    hz=np.median(f[keep])
    st=12.*np.log2(f[keep]/hz)
    delta=abs(np.diff(st,n=1))
    spread=np.percentile(st,84)-np.percentile(st,16)
    step=np.abs(st[4:]-st[:-4])[sounding[4:]-sounding[:-4]==4]
    vel=np.percentile(step,65) if len(step)>=20 else .55
    tail=np.percentile(st,[5,95])
    return hz,np.std(st.clip(-8.,8.)),spread,vel,np.std(level[keep]),tail

def vitality(c,ref,u,amount=1.,air=.0,shapechange=.0):
    c=c.copy()
    hz,sd,spread,vel,depth,tail=ref
    v=c.voiced
    k=np.flatnonzero(v)
    time=np.arange(len(v))
    if not len(k):return c
    st=np.interp(time,k,12.*np.log2(c.f0_hz[v]/hz))
    width=np.clip((sd+.08)/max(1.,np.std(st[v])),.9,1.38)
    rate=np.abs(st[4:]-st[:-4])[(v[4:]&v[:-4])]
    rel_vel=np.clip(vel/max(.1,np.percentile(rate,65)),.8,1.83) if len(rate)>30 else 1.
    # Avoid monotonous high-energy portions. Broad contour, accents and local
    # pitch perturbations are controlled separately. No extrema past the speaker range.
    high=st-gf(st,2.55)
    mid=st-high-gf(st,8.5)
    low=st-high-mid
    yy=low*width+mid*(.43*rel_vel+.57*width)+high*rel_vel
    nasal=np.zeros_like(st)
    for w,(a,s,b) in zip(u.units,u.spans):
        nasal[a:s]=1. if w['onset'] in ('n','m','l','r') else 0.
    curve=yy-st
    yy=st+amount*np.clip(curve,-2.25,2.25)
    c.f0_hz[v]=np.clip(hz*np.exp2(yy[v]/12.),60.,465.)
    db=rms_db(c.log_env)
    base=gf(np.maximum(db,-43.),4.8)
    strength=np.clip((depth-4.)/4.,.06,.28)
    change=amount*np.clip(strength*(base+22.)+.23*(db-base)+.38*nasal,-2.7,2.25)
    env=shape(c.log_env)
    if shapechange:
        delta=shapechange*gf(env-gf(env,1.23,axis=0),1.6,axis=1)
        env[v]+=delta[v].clip(-.42,.42)
    level=db+change
    c.log_env[:]=env+DB*(level-rms_db(env))[:,None]
    if air:
        body=np.clip((base+36.)/14.,0.,1.)
        keep=np.clip(-yy/4.,0.,1.)
        pow=1.-air*body[v,None]*(1.-keep[v,None]*.60)
        c.bap[v,:3]=np.clip(c.bap[v,:3]*pow,.005,.83)
        c.shimmer_frac[:]*=1.+.5*air
        c.jitter_frac[:]*=1.+.35*air
    return c

arms=['tm_meter','tm_half','tm_voice','tm_vital']
options=dict(mode=sys.argv[2] if len(sys.argv)>2 else 'both',workers=3)
if len(sys.argv)>3:options['names']=sys.argv[3].split(',')
def init(v,e,m):
    q=analyze(e.frames)
    print(m.voiced.hz,q,flush=True)
    return q
def resolve(arm,m,u,params,pre,txt):
    t={'tm_meter':1.,'tm_half':.54,'tm_voice':.89,'tm_vital':.0}[arm]
    if t not in pre:
        meter=Tempo(m.cadence.interval_ratio,m.cadence.prominence,t,.25*t)
        a=controls(m.voice,txt,m.settings,cadence=meter) if t else u
        pre[t]=a,m.convert(a)
    a,c=pre[t]
    if arm in ('tm_voice','tm_vital'):c=vitality(c,params,a,.78,.38,.38)
    return c,dict(coh_mix=m.art.phase)
