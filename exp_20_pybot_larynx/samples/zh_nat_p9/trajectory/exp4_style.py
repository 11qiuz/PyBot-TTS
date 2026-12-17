from exp4 import *
from exp4 import _indices

arms=['tone_native','tone_full','tone_light','tone_band','tone_clear']
BASE=Articulation(contrast=.86,phase=.73,protect=.58,release=2.5,sibilant=-1.2,sonorants=0.,formants=0.,breath=.025,calibrate=0.,closure=0.)
def init(v,e,m):
    z=e.frames
    voiced=z[_indices(z,True,np.percentile(z[:,1],95)-23.,5500)]
    f=voiced[:,0]
    hz=np.median(f)
    pp=12.*np.log2(f/hz)
    spread=(np.quantile(pp,.85)-np.quantile(pp,.15))*.5
    level=(np.quantile(voiced[:,1],.85)-np.quantile(voiced[:,1],.15))*.5
    print('profile',hz,spread,level,'pitch_scale',m.voiced.pitch_scale,flush=True)
    return hz,spread,level

def tune(c,m,u,params,*,pitch=.8,level=.85,body=.8,cues=0.,weak=0.):
    hz,spread,dev=params
    f=c.f0_hz;v=c.voiced
    fac=np.clip((spread+.26)/(5.45*m.voiced.pitch_scale),.43,1.08)
    pp=12.*np.log2(f[v]/hz)
    pp *= 1.+pitch*(fac-1.)
    f[v]=np.clip(hz*np.exp2(pp/12.),60.,490.)
    db=rms_db(c.log_env)
    newlvl=db+level*np.clip((db+22.)*((np.clip(dev,3.6,5.8)-3.65)/6.5),-3.,2.)
    # Prior from analysis-resynthesis of TRAIN references.
    male=np.clip((213.-hz)/76.,0.,1.)
    delta=np.interp(FREQ,[0,170,305,440,650,1350,2050,3200,5300,9500,12000],
                     [-2.*male,-1.75*male,-.7*male,.3,.98,1.52,1.5,.88,-.65,-.6,.0])
    c.log_env[v]+=DB*body*delta
    c.bap[v,0]=np.clip(c.bap[v,0]-body*.04*(1.-male),.006,.88)
    c.bap[v,2:]=np.clip(c.bap[v,2:]*(1.+.078*body),.004,1.)
    if cues:
        mod=np.zeros_like(db)
        beta=mod.copy()
        diff=np.zeros_like(c.log_env,dtype='f')
        for w,(s,b,r) in zip(u.units,u.spans):
            o=w['onset']
            p=np.arange(r-s)-(b-s)
            if o in ('p','t','k','b','d','g','f','h'):
                burst=np.interp(p,[-22,-11,-4,0,4,7],[.1,.55,1.,.83,.24,0.])
                mod[s:r]=burst*np.interp(db[s:r],[-68.,-45.,-28.,-21.],[0.,4.,3.,0.])
                bands=[0.,300.,700.,1240.,2100.,3500.,5400.,8500.,12000.]
                if o in ('d','t'):curve=[0.,-.3,.4,.6,1.7,4.1,5.3,4.8,1.]
                elif o in ('g','k'):curve=[0.,-.4,.2,2.8,3.,1.2,-.2,-.8,-1.]
                elif o in ('p','b'):curve=[0.,.7,2.5,1.7,.3,-1.2,-.6,-.3,0.]
                elif o=='h':curve=[0.,1.2,1.8,1.5,.5,-1.2,-1.6,-1.6,-2.]
                else:curve=[0.,-.3,-.6,-.7,.3,1.,1.3,1.,.5]
                diff[s:r]=burst[:,None]*np.interp(FREQ,bands,curve)
            if w['final'] in ('u','ua','uo','uai','uei','uan','uen','uang','ueng','ong','ou','iou'):
                rise=np.interp(p,[-9,0,7,14,24],[.03,.55,1.,.48,0.])
                diff[s:r]+=rise[:,None]*np.interp(FREQ,[0.,350.,700.,1100.,1600.,2400.,3500.,12000.],[-.5,.8,1.4,2.,-1.3,-1.8,-.6,0.])
        c.log_env+=DB*cues*diff
        newlvl+=cues*mod
    c.log_env+=DB*(newlvl-rms_db(c.log_env))[:,None]
    return c

def resolve(arm,m,u,params,pre,txt):
    a=BASE
    if arm=='tone_clear':a=replace(BASE,formants=.22,sonorants=.6,transition=.73,contrast=.65)
    if a not in pre:
        m.art=a
        pre[a]=m.convert(u)
    c=duplicate(pre[a])
    if arm=='tone_native':tune(c,m,u,params,pitch=1.,level=0.,body=0.)
    if arm=='tone_full':tune(c,m,u,params,pitch=.95,level=1.,body=1.)
    if arm=='tone_light':tune(c,m,u,params,pitch=.66,level=.74,body=.65)
    if arm=='tone_band':tune(c,m,u,params,pitch=.86,level=.82,body=.85,cues=1.)
    if arm=='tone_clear':tune(c,m,u,params,pitch=.68,level=.93,body=.97,cues=1.22)
    return c,dict(coh_mix=a.phase)
