from exp4 import *
from exp4_notes import landmarks,frame,ts
from scipy.ndimage import gaussian_filter1d as gf
from dataclasses import dataclass
@dataclass(frozen=True)
class P:
    pace:float=1.
    pitch:float=.7
    stress:float=.36
    gap:float=.65
    extra:float=.25
    dynamics:float=.58
    level:float=.0
    voice:float=.2
    vitality:float=.26
    body:float=.0
    regular:float=.22

@dataclass(frozen=True)
class Pace(Cadence):
    gap:float=1.
    def pause_length(self,u,final,requested):
        k=super().pause_length(u,final,requested)
        if final:return k
        if u['punct_after'] in ('。','！','？','.','!','?'):
            k=max(k,int((.26+.15*self.gap)*200/requested))
        elif u['punct_after'] in ('，',',','、',';','；'):
            k=round(k*(1.-.19*self.gap))
        return k

def timing(m,txt,p):
    q=m.cadence
    # Trust articulation rate more for the slow reader. Brief isolated
    # replies often have tightly packed peaks followed by a breath.
    ratio=q.interval_ratio
    if ratio<1.:ratio=1.+(ratio-1.)*(1.-p.regular)
    meter=Pace(ratio,q.prominence,p.gap)
    return controls(m.voice,txt,replace(m.settings,rate=p.pace),cadence=meter)

class Gestures:
    def __init__(self,ref):
        rows=landmarks(ref)
        self.enabled=len(rows)>=12
        if not self.enabled:return
        self.ix=np.array([r['i'] for r in rows])
        self.f=np.array([r['f'] for r in rows])
        self.vox=np.array([r['bap'][:6] for r in rows])
        self.levels=np.array([r['env'] for r in rows])
        self.peak=self.levels.max(1)
        self.peak-=np.median(self.peak)
        self.attack=np.array([r['attack'] for r in rows])
        self.dur=np.array([r['voiced'] for r in rows])
        self.online=np.array([r['before']>79 for r in rows])
        self.offline=np.array([r['after']>79 for r in rows])
        self.same=np.r_[False,(np.diff(self.ix)==1)&~self.online[1:]]
        self.pitch_center=self.f.mean(1)
        self.spread=max(1.5,np.percentile(self.f,84)-np.median(self.f))
        self.pc=self.f-self.pitch_center[:,None]
        self.asp=np.clip(1.4*np.median(np.std(self.pc,1)),.83,1.66)

    def predict(self,m,u,c,p):
        if not self.enabled:return None
        hz=m.voiced.hz
        v=c.voiced
        if not v.any():return None
        ii=np.flatnonzero(v)
        st=np.interp(np.arange(len(v)),ii,12*np.log2(c.f0_hz[ii]/hz))
        db=rms_db(c.log_env)
        lpf=gf(np.maximum(db,np.percentile(db,92)-34.),3.4)
        pieces=[]
        for i,(l,s,r) in enumerate(u.spans):
            iv=np.flatnonzero(v[s:r]&(db[s:r]>-37.))+s
            if len(iv)<4:iv=np.arange(s,r)
            js=np.linspace(iv[0],iv[-1],12)
            contour=np.interp(js,np.arange(len(st)),st)
            force=np.interp(js,np.arange(len(st)),lpf)
            peak=np.argmax(lpf[s:r])+s
            pieces.append((js,contour,force,(peak-l)/(r-l),len(iv)))
        q=np.array([z[1] for z in pieces])
        mu=q.mean(1)
        peak=np.array([z[2].max() for z in pieces])
        peak-=np.median(peak)
        backs=[]
        prev=None
        for i,(js,qst,ql,att,k) in enumerate(pieces):
            left=i==0 or u.units[i-1]['pause_after_ms']>=35
            right=i+1==len(u.units) or u.units[i]['pause_after_ms']>=35
            # Match contour, local prominence, voicing duration, phrase
            # boundary and joint energy/pitch motion. No transcript alignment.
            goal=qst-qst.mean()
            distance=np.mean(np.abs(self.pc-goal*1.28),axis=1)*1.2
            distance+=.54*np.abs(self.pitch_center-mu[i])/self.spread
            distance+=.134*np.abs(self.peak-peak[i])
            distance+=.057*np.mean(abs((self.levels-self.levels.mean(1)[:,None])-(ql-ql.mean())),1)
            distance+=.54*np.abs(np.log(self.dur/k))
            distance+=.53*np.abs(self.attack-att)
            distance+=.47*(left!=self.online)+.51*(right!=self.offline)
            if prev is not None:
                cost=prev[:,None]+.12*np.abs((self.pitch_center[None,:]-self.pitch_center[:,None])-(mu[i]-mu[i-1]))
                if not left:
                    cost-=.56*(self.ix[:,None]+1==self.ix[None,:])*self.same[None,:]
                else:cost=prev[:,None]+np.zeros_like(cost)
                idx=cost.argmin(0)
                backs.append(idx)
                distance+=cost[idx,np.arange(len(idx))]
            prev=distance
        route=[prev.argmin()]
        for b in backs[::-1]:route.append(b[route[-1]])
        route=route[::-1]
        df=np.zeros(len(v));dl=df.copy();air=df.copy()
        for i,(js,qst,ql,att,k) in enumerate(pieces):
            unit=u.units[i]
            l,s,r=u.spans[i]
            nearest=route[i]
            delta=self.pc[nearest]-(qst-mu[i])
            f=p.stress*np.clip(self.pitch_center[nearest]-mu[i],-3.5,3.5)
            f=f+p.pitch*np.clip(delta,-3.,3.)+p.extra*(qst-mu[i])
            h=self.levels[nearest]
            vol=p.dynamics*np.clip((h-h.mean())-(ql-ql.mean()),-5.,5.)
            vol+=p.vitality*np.clip(self.peak[nearest]-peak[i],-5.,5.)+p.level*peak[i]
            pos=np.arange(l,r)
            via=np.interp(pos,[l-1,s,r],[.25,1.,1.])
            df[l:r]=np.interp(pos,js,f)*via
            dl[l:r]=np.interp(pos,js,vol)*via
            air[l:r]=p.voice*(self.vox[nearest,0]-np.median(self.vox[:,0]))
        return df,dl,air
    def apply(self,m,u,c,p):
        ret=self.predict(m,u,c,p)
        if ret is None:return c
        df,dl,air=ret
        c=c.copy()
        v=c.voiced
        f=c.f0_hz
        marker=gf(df,1.9)
        for i,unit in enumerate(u.units):
            if unit['pause_after_ms'] < 35 and i+1<len(u.units):continue
            l,s,r=u.spans[i];pos=np.linspace(0.,1.,r-s)
            if unit['punct_after'] in ('?','？'):
                marker[s:r]+=p.body*(1.8*pos + .9*pos**2)
            elif unit['punct_after'] in ('！','!'):
                marker[s:r]+=p.body*2.*(.8-pos)
            else:
                marker[s:r]-=p.body*(1.35*pos**1.25)
        f[v]=np.clip(f[v]*np.exp2(marker[v]/12.),60.,490.)
        c.log_env[:]+=DB*gf(dl,1.6)[:,None]
        a=gf(air,1.7)
        c.bap[v,:3]=np.clip(c.bap[v,:3]+a[v,None]*[1.,.8,.3],.005,.7)
        return c

variants={
 'gg_natural':P(),
 'gg_dynamic':P(pitch=.87,extra=.38,dynamics=.65,stress=.27,body=.63,voice=.38,vitality=.55,regular=.47),
 'gg_relaxed':P(pace=.94,extra=.17,dynamics=.4,stress=.26,body=.49,regular=.4),
 'gg_calm':P(pitch=.42,extra=.18,dynamics=.23,stress=.12,body=.3,level=.04),
 'gg_shape2':P(pitch=0.,extra=.53,dynamics=.0,stress=.0,body=.49,level=.18,voice=.0,vitality=.0,regular=.32)}
arms=['flow_a','gg_dynamic','gg_relaxed','gg_shape2']
def init(v,e,m):return Gestures(e.frames)
def resolve(arm,m,u,params,pre,txt):
    if arm=='flow_a':return m.convert(u),dict(coh_mix=m.art.phase)
    p=variants[arm];k=(p.pace,p.gap,p.regular)
    if k not in pre:
        a=timing(m,txt,p)
        pre[k]=a,m.convert(a)
    a,c=pre[k]
    return params.apply(m,a,c,p),dict(coh_mix=m.art.phase)

def demo():
 from exp4 import _write_pcm24
 v=Voice()
 for sp in ('welt','ssb0073','ssb0005','sparkle'):
    e=Enrollment.read(next(PROFILES.glob(sp+'*.npz')))
    m=MandarinVoice(v,e)
    g=init(v,e,m)
    for i,t in enumerate(ts):
        u=controls(v,t,m.settings,cadence=m.cadence)
        pre={}
        for arm in ['flow_a']+arms:
            if arm=='flow_a':c,opts=m.convert(u),dict(coh_mix=m.art.phase)
            else:c,opts=resolve(arm,m,u,g,pre,t)
            y=synthesize_larynx_v2(c,seed=2026,coherent_phasor=m.phasor,uv_level_boost_db=.35,**opts)
            _write_pcm24(ROOT/'debate'/sp/arm/f'{i}.wav',y)
    print(sp,flush=True)
if __name__=='__main__':demo()
