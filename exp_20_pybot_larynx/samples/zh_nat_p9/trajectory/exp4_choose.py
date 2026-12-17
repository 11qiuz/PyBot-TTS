from exp4_style import *
from tools.naturalness.zh_p9_trajectory import Utterance
from scipy.ndimage import binary_closing
from exp4_style import init as register

arms=['g_ref','g_bridge','g_energy','g_choose','g_moderate','g_repair']
def init(v,e,m):
    return register(v,e,m),np.load(ROOT/'gaps.npy')
def repair(u,gamma=.88):
    # Bridge false unvoiced runs *inside a vowel* when there is low-band
    # energy and a plausible pitch on at least one side. Leave obstruent
    # releases, voiced run endings, and all silence positions alone.
    c=u.control.copy()
    z=rms_db(c.log_env)
    lo=rms_db(c.log_env[:,:93])
    hi=rms_db(c.log_env[:,148:327])
    eligible=(z>-35.)&(lo>hi+6.)
    for i,(l,s,r) in enumerate(u.spans):
        f=c.f0_hz[s:r]
        v=c.voiced[s:r]
        ii=np.flatnonzero(v)
        if not len(ii):continue
        j=np.arange(len(v));npv=v.copy()
        k=np.searchsorted(ii,j)
        left=ii[np.maximum(0,k-1)]
        right=ii[np.minimum(len(ii)-1,k)]
        mask=eligible[s:r]&(~v)&(j<ii[-1])&(np.minimum(abs(left-j),abs(right-j))<13)
        if not mask.any():continue
        b=np.interp(j,ii,f[ii])
        b[mask]=np.clip(b[mask],117.,403.)
        v[mask]=True
        f[mask]=b[mask]
        c.bap[s:r][mask]=np.array([.23,.28,.40,.61,.75,.84])
        # Remove fine harmonic comb left by an unvoiced STFT window.
        env=c.log_env[s:r][mask]
        env+=gamma*(gaussian_filter1d(env,2.,axis=1)-env)
        c.log_env[s:r][mask]=env+DB*(z[s:r][mask]-rms_db(env))[:,None]
    return replace(u,control=c)

def resolve(arm,m,u,params,pre,txt):
    param,loss=params
    m.art=BASE
    a=m.art
    cfg={'g_energy':(0.,.75),'g_choose':(1.25,.85),'g_moderate':(.44,.36),'g_repair':(.52,.45)}
    if arm in cfg:
        m.voice.clarity=loss@np.array(cfg[arm],dtype='f')
        u=controls(m.voice,txt,m.settings,cadence=m.cadence)
        m.voice.clarity=None
    if arm in ['g_bridge','g_repair']:u=repair(u)
    c=m.convert(u)
    tune(c,m,u,param,pitch=.94,level=0.,body=0.)
    return c,dict(coh_mix=a.phase)
