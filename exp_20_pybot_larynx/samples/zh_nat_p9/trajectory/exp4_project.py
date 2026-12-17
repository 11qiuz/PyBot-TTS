from exp4_choose import *
from exp4 import _indices
from tools.naturalness.zh_p9_trajectory_match import _matrix_power,_covariance_map,_Motion,BASE_HZ
from scipy.ndimage import gaussian_filter1d as gf

def spectra(c,g=None):
    axis=BAND if g is None else np.interp(BAND,FREQ,g.axis)
    return shape(interp(mel_dct_to_log_env(c),FREQ,axis))

class Articulators:
    def __init__(self,v,e,m):
        g=m.voiced
        self.g=g
        s=base_sample(v,19000)
        s=s[_indices(s,True,np.percentile(s[:,1],95)-24.,3500)]
        ref=e.frames
        ti=_indices(ref,True,np.percentile(ref[:,1],95)-24.,6000,contiguous=True)
        t=ref[ti]
        self.source=s
        self.reference=t
        self.ti=ti
        self.x=spectra(s[:,8:],g)
        self.y=spectra(t[:,8:])
        self.sigma_s=np.cov(self.x.T)
        self.sigma_t=np.cov(self.y.T)
        self.mus=self.x.mean(0)
        self.mut=self.y.mean(0)
        self.rot=spectra(np.eye(64)[1:],g)
        self.raw=spectra(np.eye(64)[1:])
        self.bz=np.load(ROOT/'bz_phone_stats.npz',allow_pickle=False)
        self.male=np.load(ROOT/'male_phone_stats.npz',allow_pickle=False)
        self.prepare()
    def prepare(self):
        s,t=self.bz,self.male
        src=self.rot
        cov=src.T@s['total']@src
        between=src.T@s['between']@src
        self.lda=self.axes(cov,cov,between,ridge=.10)
        l1,l2=s['labels'],t['labels']
        lt={tuple(c):i for i,c in enumerate(l2)}
        pairs=[(i,lt[tuple(c)]) for i,c in enumerate(l1) if tuple(c) in lt]
        js,jt=[(j[:,None]*8+np.arange(8)).ravel() for j in np.array(pairs).T]
        w=np.minimum(s['n'][js],8*t['n'][jt])
        w=w/(w.sum()+1.e-7)
        x=(s['mean'][js]-s['mu'])@self.rot
        y=(t['mean'][jt]-t['mu'])@self.raw
        cross=x.T@(y*w[:,None])
        cov_t=self.raw.T@t['total']@self.raw
        male=np.clip((225.-self.g.hz)/89.,0.,1.)
        self.cca=self.axes(cov,(1.-male)*cov+male*cov_t,(1.-male)*between+male*cross,ridge=.115)
        self.male_lda=self.axes(cov,cov_t,cross,ridge=.115)
        print('LDA, CCA',round(self.g.hz),self.lda[0][:14].round(2),self.cca[0][:14].round(2),flush=True)
    def axes(self,xx,yy,xy,ridge):
        z=ridge*np.eye(len(xx))
        a=_matrix_power(xx+z,-.5)
        b=_matrix_power(yy+z,-.5)
        u,d,vt=np.linalg.svd(a@xy@b)
        return d,a@u,b@vt.T
    def project(self,u,c,n,amp,kind='lda',beta=.25,full=.0,tau=.78):
        by=getattr(self,kind)
        corr,A,B=by[0][:n],by[1][:,:n],by[2][:,:n]
        x=self.sigma_s
        y=self.sigma_t
        ridge=.085*np.eye(n)
        sa=A.T@x@A+ridge
        sb=B.T@y@B+ridge
        calibrate=_matrix_power(sa,-.5)@_matrix_power(sb,.5)
        diag=np.diag(np.sqrt(np.diag(sb)/np.diag(sa)))
        A=A@(full*calibrate+(1.-full)*diag)
        V=np.linalg.solve(sb,B.T@y)
        v=u.control.voiced
        q=shape(interp(interp(u.control.log_env[v],FREQ,self.g.axis),FREQ,BAND))
        out=c.copy()
        desired=rms_db(c.log_env[v])
        target=shape(interp(c.log_env[v],FREQ,BAND))
        d=(q-self.mus)@A-(target-self.mut)@B
        change=(d*(corr/corr[0])**beta)@V
        if tau:change=gf(change,tau,axis=0)
        env=c.log_env[v]+amp*interp(change.clip(-2.7,2.7),BAND,FREQ)
        out.log_env[v]=env+DB*(desired-rms_db(env))[:,None]
        return out

arms=['ld4','ld8','ld12','lc5','lc9','lc14','lc_full']
options={'names':['dev10']}
def init(v,e,m):
 return register(v,e,m),np.load(ROOT/'gaps.npy'),Articulators(v,e,m)

def resolve(arm,m,u,params,pre,txt):
 param,loss,proj=params
 m.art=BASE
 if 'prepared' not in pre:
    m.voice.clarity=loss@np.array([.36,.43],dtype='f')
    a=repair(controls(m.voice,txt,m.settings,cadence=m.cadence))
    m.voice.clarity=None
    c=m.convert(a)
    tune(c,m,a,param,pitch=1.,level=.0,body=.0)
    pre['prepared']=a,c
 a,c=pre['prepared']
 opts={'ld4':(4,.85),'ld8':(8,.83),'ld12':(12,.8),
       'lc5':(5,.88,'cca'),'lc9':(9,.77,'cca'),'lc14':(14,.72,'cca'),
       'lc_full':(12,.76,'cca',.8,.85,.46)}
 return proj.project(a,c,*opts[arm]),dict(coh_mix=BASE.phase)
