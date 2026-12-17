from exp4 import *
from exp4_native import setup
from exp4_custom import CustomVoiced
from tools.naturalness.zh_p9_trajectory import decode
from scipy.ndimage import gaussian_filter1d as gf
from exp4 import _masks
from exp4_air import shift
from types import SimpleNamespace

class Center:
    def __init__(self,name):
        d=np.load(ROOT/(name+'_phone_stats.npz'),allow_pickle=False)
        self.mean=d['mu']
        self.phases=d['phases']
        self.shapes={}
        lab=d['labels']
        dev=d['mean'].reshape(len(lab),8,63)
        n=d['n'].reshape(len(lab),8)
        for f in np.unique(lab[:,1]):
            ids=lab[:,1]==f
            count=n[ids].sum(0)
            avg=(dev[ids]*n[ids,:,None]).sum(0)/np.maximum(count,1.)[:,None]
            avg[count==0]=self.mean
            self.shapes[('*',f)]=avg
        for i,k in enumerate(lab):
            x=dev[i]
            avg=self.shapes[('*',k[1])]
            c=n[i,:,None]/(n[i,:,None]+6.)
            self.shapes[tuple(k)]=x*c+avg*(1.-c)
        self.base=next(iter(self.shapes.values()))
    def data(self,u):
        aux=[]
        idx=[]
        samples=[]
        mass=[]
        frame=np.zeros(len(u.control.voiced))
        for i,(w,(l,s,r)) in enumerate(zip(u.units,u.spans)):
            pair=w['onset'],w['final']
            mean=self.shapes.get(pair,self.shapes.get(('*',w['final'])))
            if mean is None:continue
            aux.extend(mean)
            pos=np.arange(s,r)
            look=(pos-s+.5)/(r-s)
            phase=np.interp(look,self.phases,np.arange(8))
            samples.extend(np.arange(s,r)[np.minimum(((r-s)*self.phases).astype(int),r-s-1)])
            idx.extend(phase+8*(len(aux)//8-1))
            mass.extend(pos)
            ratio=.94 if w['onset'] in ('l','m','n','r','') else .66
            frame[pos]=np.interp(look,[0.,.24,.7,1.],[ratio,1.,.98,.52])
        if not aux:return None
        x=np.ones((len(aux),72))
        acts=u.control
        hz=acts.f0_hz[samples]
        x[:,0]=np.where(hz>60.,hz,238.)
        x[:,1]=np.clip(rms_db(acts.log_env[samples]),-29.,-17.)
        x[:,2:8]=np.minimum(acts.bap[samples],[.16,.26,.37,.46,.47,.48])
        x[:,8]=-72.
        x[:,9:]=aux
        return decode(x),np.asarray(idx),np.asarray(mass),frame
    def predict(self,u,g):
        info=self.data(u)
        if info is None:return np.zeros_like(u.control.log_env),np.zeros(len(u.control.voiced))
        c,idx,mass,frame=info
        out=c.copy()
        g.apply(c,out,np.zeros(len(c.voiced)))
        value=shape(out.log_env)
        hi=value-gf(value,5.,axis=1)
        value+=.86*hi
        base=idx.astype(int)
        w=(idx-base)[:,None]
        env=np.zeros_like(u.control.log_env)
        env[mass]=value[base]*(1.-w)+value[(base+1).clip(max=len(value)-1)]*w
        return env,frame
def blend(c,aux,power=.48,mid=.85,sharpen=.23,retain=.38,rise=.0):
    c=c.copy()
    y,w=aux
    v=c.voiced
    w=w*v
    curve=np.interp(FREQ,[0.,140.,300.,840.,2200.,3400.,5100.,12000.],[.44,.52,mid,mid,mid,1.,1.,.79])
    env=shape(c.log_env)
    delta=y-env
    trend=gf(delta,1.1,axis=1)
    prior=(1.-retain)*delta+retain*trend
    strength=w[:,None]*power*curve
    d=gf(strength*prior,.8,axis=0)
    if rise:
        d=gf(d,rise,axis=0)
    updated=env+d
    if sharpen:
        updated+=sharpen*(updated-gf(updated,8.,axis=1))*strength
    lvl=rms_db(c.log_env)
    c.log_env[v]=updated[v]+DB*(lvl[v]-rms_db(updated[v]))[:,None]
    return c
arms=['vc_native','vc_identity','vc_limited','vc_press','vc_voices']
options=dict(mode=sys.argv[2] if len(sys.argv)>2 else 'both',keys=['welt','ssb0073'],workers=2)
def init(v,e,m):
    b=Voice(ROOT/'male')
    return (Center('bz'),m.voiced),(Center('male'),CustomVoiced(base_sample(b,19000),e.frames))
def resolve(arm,m,u,params,pre,txt):
    p=int(arm not in ['vc_native'])
    if 'output' not in pre:pre['output']=m.convert(u)
    if p not in pre:
        ct,g=params[p]
        pre[p]=ct.predict(u,g)
    args={'vc_native':(.62,.86,.36,.25,.95),'vc_identity':(.66,.86,.34,.25,.95),
          'vc_limited':(.63,.48,.29,.1,.0),'vc_press':(.88,1.,.47,.37,.0),
          'vc_voices':(.5,.74,.2,.23,1.8)}[arm]
    return blend(pre['output'],pre[p],*args),dict(coh_mix=m.art.phase)
