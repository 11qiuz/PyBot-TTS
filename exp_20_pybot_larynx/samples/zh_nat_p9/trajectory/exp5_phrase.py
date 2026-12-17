from exp5_join import *
from exp5 import _DEFAULT,_neighbors,_F_END
from tools.naturalness.zh_p9_trajectory import _ON_GROUP
from scipy.linalg import solve_banded

@dataclass(frozen=True)
class Say:
    chain:float=1.45
    joint:float=.8
    anchor:float=.55
    inflect:float=1.
    follow:float=.80
    spread:float=1.
    phrasing:float=.62
    stress:float=.62
    lift:float=.8
    local:float=.18
    step:float=.95
    tone_bias:float=.0
    ease:float=.0
    lang:float=.0

def voiced_curve(frames,ids,n=16):
    # Returns a trajectory and endpoints sampled near the rime's active voice.
    start=ids['start']+ids['split']
    end=ids['end']
    elapsed=np.linspace(.0,1.,32)[None,:]
    pos=start[:,None]+np.round((end-start-1)[:,None]*elapsed).astype(int)
    v=frames[pos.ravel()].reshape(pos.shape)
    db=v['level'].astype(float)
    f=v['pitch'].astype(float)
    voiced=(f>60)&(db>-42.)
    count=voiced.sum(1)
    first=np.argmax(voiced,axis=1)
    last=31-np.argmax(voiced[:,::-1],axis=1)
    width=last-first
    rows=np.arange(len(ids))[:,None]
    jt=np.arange(32)[None,:]
    older=np.maximum.accumulate(np.where(voiced,jt,-128),axis=1)
    newer=np.minimum.accumulate(np.where(voiced,jt,256)[:,::-1],axis=1)[:,::-1]
    nearest=np.where(jt-older<newer-jt,older,newer).clip(0,31)
    hz=f[rows,nearest]
    # Reference only to original speaking register, not the next sentence.
    note=12.*np.log2(np.maximum(hz,65.)/ids['register'][:,None])
    s=gf(note.clip(-12.,10.),1.2,axis=1)
    segment=first[:,None]+np.rint(np.linspace(.02,.98,n)*width[:,None]).astype(int)
    contour=s[rows,segment]
    smooth=gf(db.clip(-45.,-9.),1.66,axis=1)
    effort=smooth[rows,segment]
    noise=v['bap'][rows,nearest][:,:,0].astype(float)/255.
    ap=gf(noise,1.8,axis=1)[rows,segment]
    return np.column_stack([contour,effort,ap,count,width])

def target_chars(units):
    return ''.join(w['hanzi'] for w in units)

def kind(o):
    return 1 if o in ('','l','m','n','r') else 2 if o in ('b','d','g','p','t','k') else 3

def cv(tone):
    out=(tone==5).astype(float)
    return out

class Phrase:
    def __init__(self,v):
        self.v=v
        self.t=t=v.tokens
        path=AREA/'features.npz'
        if path.exists():
            d=np.load(path)
            cues=d['cues']
        else:
            cues=np.vstack([voiced_curve(v.frames,t[k:k+4096]) for k in range(0,len(t),4096)])
            np.savez(path,cues=cues)
        self.pitch=cues[:,:16]
        self.effort=cues[:,16:32]
        self.air=cues[:,32:48]
        self.max=self.effort.max(1)
        self.amp=self.effort.mean(1)
        self.energy=t['db']*.52+.48*self.max
        self.mean=self.pitch.mean(1)
        self.depth=np.ptp(self.pitch,1)
        reliable=.62*self.depth+np.abs(np.diff(self.pitch,axis=1)).max(1)
        self.bad=np.maximum(0.,14.-cues[:,-2])*.13+np.maximum(0.,reliable-8.)*.2
        self.bad+=np.maximum(0.,-25.-self.max)*.23
        self.bad+=t['penalty']+np.maximum(0.,.54-t['voiced'])*.68
        self.start=np.r_[True,~_neighbors(t[:-1],t[1:])]|(t['prev_pause']>=35.)
        self.end=np.r_[~_neighbors(t[:-1],t[1:]),True]|(t['pause']>=35.)
        self.tone=t['tone'].astype(int)
        self.left=np.where(self.start,0,np.roll(self.tone,1))
        self.right=np.where(self.end,0,np.roll(self.tone,-1))
        self.ll=np.where(self.start,0,np.roll(self.left,1))
        self.rr=np.where(self.end,0,np.roll(self.right,-1))
        self.breaks=t['break'].astype(int)
        self.prior=np.where(self.start,3,np.roll(self.breaks,1))
        k=np.arange(len(t))
        self.pos=k-np.maximum.accumulate(np.where(self.start,k,0))
        self.tail=np.minimum.accumulate(np.where(self.end,k,len(t))[::-1])[::-1]-k
        self.tot=self.pos+self.tail+1
        self.phase=self.pos/np.maximum(1,self.tot-1)
        self.onset=np.array([kind(o) for o in t['onset']])
        self.follow=np.where(self.end,0,np.roll(self.onset,-1))
        self.measures=t['end']-t['start']-t['split']
        def by(name,values):
            _,i=np.unique(t[name],return_inverse=True)
            return (np.bincount(i,weights=values)/np.bincount(i))[i]
        self.expected=by('final',self.measures)
        self.dur=self.measures/self.expected.clip(min=7.)
        self.normal=self.energy-by('final',self.energy)
        self.level=by('final',self.energy)
        self.talk=np.zeros(len(t))
        self.code=self.left*100+self.tone*10+self.right
        self.grams={int(z):np.flatnonzero(self.code==z) for z in np.unique(self.code)}
        self.unigram={int(z):np.flatnonzero(self.tone==z) for z in np.unique(self.tone)}
        self.q75=np.quantile(self.pitch,[.15,.5,.85])
    def candidates(self,T,i):
        l,ct,r=T[i+1:i+4]
        tri=self.grams.get(100*l+10*ct+r)
        if tri is not None and len(tri)>=40:return tri
        maybe=self.unigram[ct]
        ok=(self.left[maybe]==l)|(self.right[maybe]==r)
        if i==0:ok&=self.start[maybe]
        if r==0:ok&=self.end[maybe]
        if np.count_nonzero(ok)<12:return maybe
        return maybe[ok]

    def choose(self,units,c):
        T=[0,0]+[w['tone'] for w in units]+[0,0]
        B=[3]+[min(w['prosodic_break'],3) for w in units]
        U=len(units)
        cols=[]
        for i,w in enumerate(units):
            a,b,t,d,e=T[i:i+5]
            ix=self.candidates(T,i)
            target=np.array(w['f0_3pt_st'])
            same=self.t['hanzi'][ix]==w['hanzi']
            next_kind=kind(units[i+1]['onset']) if i<U-1 else 0
            cost=.73*(self.left[ix]!=b)+.73*(self.right[ix]!=d)
            cost+=.56*(self.ll[ix]!=a)+.61*(self.rr[ix]!=e)
            cost+=.69*np.abs(np.minimum(3,self.breaks[ix])-B[i+1])+.39*np.abs(np.minimum(3,self.prior[ix])-B[i])
            cost+=1.1*(self.start[ix]!=(i==0))+1.29*(self.end[ix]!=(i==U-1))
            cost+=.52*np.abs(self.phase[ix]-i/max(1,U-1))
            cost+=.25*np.abs(np.log(self.tot[ix]/U))
            cost+=.35*(self.onset[ix]!=kind(w['onset']))+.32*(self.follow[ix]!=next_kind)
            cost+=.37*(self.t['final'][ix]!=w['final'])+.24*(self.t['onset'][ix]!=w['onset'])
            cost-=.67*same
            if w['punct_after']:cost+=.45*(self.t['punct'][ix]!=w['punct_after'])
            cost+=self.bad[ix]
            expected=max(10.,(w['duration_ms']-w['onset_ms'])/5.)
            cost+=c.anchor*(.70*np.abs(np.log(self.measures[ix]/expected))
                +.38*np.abs(np.log(self.dur[ix].clip(.38,2.))-.2*(i==U-1))
                +.2*np.abs(self.normal[ix]-w['gain_db']*.64)
                +.28*np.mean(np.abs(self.pitch[ix][:,[3,8,13]]-target),1))
            cols.append((ix,cost))
        # Reward an unbroken path when several tones in a row fit. Keep the
        # candidate on both sides of a natural arc, not only local singletons.
        pool=[]
        for i,(ix,cost) in enumerate(cols):
            pref=cost.copy()
            if i:pref-=.55*c.chain*np.isin(ix-1,cols[i-1][0])
            if i+1<U:pref-=.55*c.chain*np.isin(ix+1,cols[i+1][0])
            order=np.argsort(pref,kind='stable')[:86]
            pool.append((ix[order],cost[order]))
        trace=[]
        prev=None
        for i,(ix,cost) in enumerate(pool):
            if prev is None:
                best=cost.copy()
            else:
                # Use the REAL adjacent pitch and energy relationship from
                # both donor contexts to decide if another speaker movement fits.
                left=np.maximum(ix-1,0)
                right=np.minimum(prev+1,len(self.t)-1)
                a=self.pitch[prev,-3:].mean(1)
                b=self.pitch[ix,:3].mean(1)
                diff=b[None,:]-a[:,None]
                prior=self.pitch[left,-3:].mean(1)
                follow=self.pitch[right,:3].mean(1)
                refa=np.where(self.start[ix],b,prior)
                refb=np.where(self.end[prev],a,follow)
                pitch_cost=np.abs(a[:,None]-refa[None,:])+np.abs(b[None,:]-refb[:,None])
                jumps=np.maximum(0.,np.abs(diff)-(2.35 if kind(units[i]['onset'])==1 else 6.2))
                level=np.maximum(0.,np.abs(self.normal[prev,None]-self.normal[ix][None,:])-3.)
                cost2=c.joint*(.14*pitch_cost+.34*jumps+.11*level)
                same=(prev[:,None]+1==ix[None,:])&(~self.start[ix])[None,:]
                joint=best[:,None]+np.where(same,-c.chain,cost2)
                idx=joint.argmin(0)
                best=cost+joint[idx,np.arange(len(ix))]
                trace.append(idx)
            prev=ix
        order=[best.argmin()]
        for k in trace[::-1]:order.append(k[order[-1]])
        return np.array([f[0][h] for f,h in zip(pool,order[::-1])])
    def plan(self,units,c,show=False):
        a=0
        for i,w in enumerate(units):
            if w['pause_after_ms']<35 and i+1<len(units):continue
            group=units[a:i+1]
            ids=self.choose(group,c)
            if show:
                print(target_chars(group),' '.join(('|' if j and ix!=ids[j-1]+1 else '')+self.t['hanzi'][ix]+str(self.tone[ix]) for j,ix in enumerate(ids)))
            for j,(u,ix) in enumerate(zip(group,ids)):
                u['at']=ix
                u['begin']=j==0
                u['finish']=j+1==len(group)
                u['importance']=float(self.normal[ix])
                u['stage']=list(u['f0_3pt_st'])
                u['f0_3pt_st']=(np.array(u['f0_3pt_st'])*(1.-c.follow)+self.pitch[ix,[3,8,13]]*c.follow).tolist()
                expected=max(8.,(u['duration_ms']-u['onset_ms'])/5.)
                mu=self.expected[ix]
                take=self.dur[ix]
                length=take*(mu*.48+expected*.52/(1.47 if u['finish'] else .61 if u['tone']==5 else 1.))
                scale=(np.clip(length/expected,.65,1.52))**c.phrasing
                u['duration_ms']=u['onset_ms']+(u['duration_ms']-u['onset_ms'])*scale
                u['gain_db']=(1-c.stress)*u['gain_db']+c.stress*float(self.normal[ix])
            a=i+1
    def apply(self,u,c):
        x=u.control
        v=x.voiced
        f=x.f0_hz
        db=rms_db(x.log_env)
        st_base=12*np.log2(np.maximum(f,60.)/238.)
        A=[];P=[];G=[];amp=[];offset=[]
        for i,(w,(l,s,r)) in enumerate(zip(u.units,u.spans)):
            ix=w['at']
            ids=np.flatnonzero(v[s:r]&(db[s:r]>-39.))+s
            if len(ids)<3:ids=np.arange(s,r)
            frac=np.linspace(0.,1.,16)
            js=ids[0]+(ids[-1]-ids[0])*frac
            A.extend(js);P.extend(self.pitch[ix])
            lev=self.effort[ix]-self.effort[ix].mean()
            mx=np.interp(js,np.arange(len(db)),db)
            diff=lev-(mx-mx.mean())
            G.extend(diff.clip(-5.,5.))
            hi=np.percentile(db[l:r],75)
            gain=float(self.t['db'][ix])-hi
            amp.extend(np.full(len(js),gain))
            offset.extend(np.interp(frac,[.2,.5,.8],np.array(w['stage'])-self.pitch[ix,[3,8,13]]))
        loc=np.arange(len(db))
        dst=np.interp(loc,A,P)
        anchor=np.interp(loc,A,offset)
        body=np.interp(loc,np.flatnonzero(v),st_base[v])
        count=np.interp(loc,A,amp)
        gesture=np.interp(loc,A,G)
        # Reconnect contiguous gestures, leaving within-syllable curvature intact.
        expr=gf(dst,1.95)*c.spread
        expr+=gf(anchor,3.1)*(.1*c.anchor)
        final=c.inflect*expr+(1.-c.inflect)*body
        f[v]=np.clip(238.*np.exp2(final[v]/12.),70.,459.)
        add=c.lift*gf(count,5.)+c.local*gf(gesture,1.6)
        by=np.clip((db+58.)/19.,.0,1.)
        x.log_env[:]+=DB*by[:,None]*add.clip(-5.,5.)[:,None]
        return u
