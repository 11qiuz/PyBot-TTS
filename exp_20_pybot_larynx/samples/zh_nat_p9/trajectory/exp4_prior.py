from exp4 import *
from exp4_custom import CustomVoiced,CustomUV
from exp4_native import setup
from tools.naturalness.zh_p9_trajectory_match import _matrix_power,_indices,_covariance_map
from tools.naturalness.zh_p9_trajectory_cadence import pitch_factor
from scipy.ndimage import gaussian_filter1d as gf
import copy

def matmap(xs,xt,floor):
    xx=xs+np.eye(len(xs))*floor
    yy=xt+np.eye(len(xt))*floor
    root=_matrix_power(xx,.5)
    inv=_matrix_power(xx,-.5)
    return inv@_matrix_power(root@yy@root,.5)@inv

class Middle:
    def __init__(self,bz,male):
        x=base_sample(bz,19000)
        y=base_sample(male,19000)
        s=CustomVoiced(x,y)
        self.axis=axis=s.axis
        self.global_shape=s.dist
        self.bias=s.bap_bias
        self.a=a=np.load(ROOT/'bz_phone_stats.npz')
        self.b=b=np.load(ROOT/'male_phone_stats.npz')
        eye=mel_dct_to_log_env(np.eye(64)[1:])
        rot=shape(interp(eye,FREQ,np.interp(BAND,FREQ,axis))).astype(float)
        raw=shape(interp(eye,FREQ,BAND)).astype(float)
        def build(w,r):
            mu=w['mu']@r
            xx=r.T@w['total']@r
            within=xx-r.T@w['between']@r
            nt=w['n'].reshape((-1,8))
            dev=(w['mean']@r-mu).reshape((-1,8,len(BAND)))
            labels=[tuple(row) for row in w['labels']]
            condition={}
            finals=np.array([k[1] for k in labels])
            for f in set(finals):
                ok=finals==f
                weight=nt[ok]+0.
                condition[('*',f)]=(weight.sum(0),np.sum(dev[ok]*weight[:,:,None],0)/np.maximum(weight.sum(0),1.)[:,None])
            for i,k in enumerate(labels):
                condition[k]=nt[i],dev[i]
            return mu,xx,within,condition
        self.ms,ss,sw,self.s=build(a,rot)
        self.mt,tt,tw,self.t=build(b,raw)
        self.restore=matmap(sw,tw,.13)
        self.mapping=matmap(ss,tt,.10)
        self.phases=a['phases']
        self.keys=self.table()
    def table(self):
        pool={}
        zero=np.zeros((8,len(BAND)))
        zero_n=np.zeros(8)
        for pair in self.s.keys():
            if pair[0]=='*':continue
            f=('*',pair[1])
            src_count,s=self.s[pair]
            n,t=self.t.get(pair,(zero_n,zero))
            nf,y=self.t.get(f,(zero_n,zero))
            x=self.s[f][1]
            g=np.minimum(nf/16.,1.)[:,None]
            # Confidence rises in well represented onset/rime pairs.
            w=n/(n+10.)*np.minimum(1.,src_count/24.)
            a=w[:,None]*(t-s@self.restore)+(1.-w[:,None])*g*(y-x@self.restore)
            pool[pair]=a
        return pool
    def prior(self,u):
        c=u.control
        v=c.voiced
        warp=interp(c.log_env[v],FREQ,self.axis)
        z=shape(interp(warp,FREQ,BAND))
        center=z-self.ms
        global_=self.global_shape.baseline(z)
        mix=center@self.restore+self.mt
        cond=np.zeros((len(v),len(BAND)))
        support=np.zeros(len(v))
        for w,(l,s,r) in zip(u.units,u.spans):
            key=w['onset'],w['final']
            if key not in self.keys:continue
            d=self.keys[key]
            start=l if w['onset'] in ('m','n','r','l') else max(l,s-3)
            interp_pos=np.interp((np.arange(start,r)+.5-s)/(r-s),self.phases,np.arange(8))
            k=interp_pos.astype(int)
            f=interp_pos-k
            cond[start:r]=d[k]*(1.-f[:,None])+d[(k+1).clip(max=7)]*f[:,None]
            support[start:r]=np.interp(np.arange(start,r),[l-1,s,r-2,r+2],[.0,.93,1.,0.])
        cond=gf(cond,1.2,axis=0)
        support=gf(support,1.,axis=0)
        tone=mix+cond[v]
        gain=(.4+.6*support[v,None])
        return warp,z,global_,gain,tone
    def pre(self,u,vals,weight=1.,fine=.38,air=.0,smooth=.62):
        c=u.control.copy()
        v=c.voiced
        warp,z,global_,gain,tone=vals
        goal=global_+weight*gain*(tone-global_)
        delta=gf(goal-z,smooth,axis=0)
        restore=warp-interp(z,BAND,FREQ)
        env=warp+interp(delta.clip(-4.,4.),BAND,FREQ)
        if fine:
            env-=fine*shape(restore)
        c.log_env[v]=env+DB*(rms_db(c.log_env[v])-rms_db(env))[:,None]
        c.bap[v]=np.clip(c.bap[v]+air*self.bias,.005,.98)
        return replace(u,control=c)

arms=['mp_base','mp_partial','mp_whole','mp_voice']
options=dict(keys=['welt','ssb0073'],mode=sys.argv[2] if len(sys.argv)>2 else 'both',workers=2)
def init(v,e,m):
    b=Voice(ROOT/'male')
    n=copy.copy(m)
    n.voiced=CustomVoiced(base_sample(b,19000),e.frames)
    n.excursion=pitch_factor(e.frames,n.voiced.pitch_scale)
    return n,Middle(v,b)
def resolve(arm,m,u,params,pre,txt):
    n,mid=params
    if 'vals' not in pre:
        pre['vals']=mid.prior(u)
    vals=pre['vals']
    wt={'mp_base':0.,'mp_partial':.55,'mp_whole':1.,'mp_voice':.82}[arm]
    a=mid.pre(u,vals,wt,air=.84 if arm=='mp_voice' else .0)
    c=n.convert(a)
    if arm=='mp_voice':
        o=m.convert(u)
        shape_mix=.225*np.interp(FREQ,[0.,230.,900.,2100.,3700.,12000.],[0.,.4,1.,1.,.24,.0])
        level=rms_db(c.log_env)
        c.log_env[:]+=shape_mix*shape(o.log_env-c.log_env)
        c.log_env[:]+=DB*(level-rms_db(c.log_env))[:,None]
    return c,dict(coh_mix=n.art.phase)
