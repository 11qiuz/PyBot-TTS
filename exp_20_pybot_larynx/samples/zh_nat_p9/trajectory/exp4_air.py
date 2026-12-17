from exp4 import *
from scipy.ndimage import gaussian_filter1d as gf
from scipy.signal import butter,sosfiltfilt

def sharpen(c,detail=0.,motion=0.):
    if not (motion or detail):return
    v=c.voiced;e=shape(c.log_env)
    y=interp(e,FREQ,BAND)
    z=y-gf(y,1.4,axis=1)
    body=gf(y,.65,axis=0)-gf(y,2.3,axis=0)
    wt=gf(v.astype(float),1.15)
    active=wt[:,None]*np.interp(BAND,[0.,160.,300.,700.,3000.,6700.,10300.,12000.],[.0,.0,.41,.96,1.,.72,.32,.0])
    scale=active*(detail*z+motion*body)
    db=rms_db(c.log_env)
    env=e[v]+interp(scale[v].clip(-.9,.9),BAND,FREQ)
    c.log_env[v]=env+DB*(db[v]-rms_db(env))[:,None]

def shift(c,hz,amount,jitter=0.,ramp=0.,shade=.0):
    use=c.voiced
    f=c.f0_hz[use]
    ap=c.bap[use]
    rel=np.clip((f-hz)/hz,-.4,.5)
    bright=np.clip((hz-150.)/120.,.0,1.)
    strength=amount*(1.-.18*rel[:,None])
    factor=np.array([.0,.27,.64,.83,.86,.82])
    factor+=bright*np.array([-.05,-.048,-.09,.08,.08,.08])
    a=ap*(1.+factor*strength)
    c.bap[use]=np.clip(a,.004,.977)
    if jitter:
        c.jitter_frac[use]=np.clip(c.jitter_frac[use]+jitter*(.0067+.0042*bright),.002,.034)
        c.shimmer_frac[use]+=jitter*.023
    if ramp:
        c.rd[use]=np.clip(c.rd[use]+ramp*np.clip((.92+ap[:,1]-.82),.0,.45),.62,1.87)
    if shade:
        w=np.interp(FREQ,[0.,600.,1100.,1800.,3000.,5200.,9400.,12000.],[0.,.1,.4,-.5,-.92,-.35,.1,.0])
        c.log_env[use]+=DB*shade*w

arms=['ap_restore','ap_adjust','ap_motion','ap_scatter']
options=dict(mode=sys.argv[2] if len(sys.argv)>2 else 'both',workers=3)
if len(sys.argv)>3:options['names']=sys.argv[3].split(',')
def init(v,e,m):pass
def resolve(arm,m,u,params,pre,txt):
    if 'ctrl' not in pre:pre['ctrl']=m.convert(u)
    c=pre['ctrl'].copy()
    hz=m.voiced.hz
    kw={'coh_mix':m.art.phase}
    if arm=='ap_restore':shift(c,hz,1.)
    if arm=='ap_adjust':
        shift(c,hz,.8,jitter=.5,ramp=.48,shade=.57)
        sharpen(c,.17,.22)
        kw.update(ap_glottal_mod=.27,coh_mix=.79)
    if arm=='ap_motion':
        shift(c,hz,.97,jitter=.12,ramp=.13)
        sharpen(c,.24,.58)
        kw.update(ap_glottal_mod=.40,coh_mix=.72)
    if arm=='ap_scatter':
        shift(c,hz,.32,jitter=1.46,ramp=.73,shade=.74)
        sharpen(c,.12,.12)
        kw.update(ap_glottal_mod=.14,coh_mix=.82,disp_strength=3.5)
    return c,kw
