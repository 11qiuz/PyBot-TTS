from exp11 import *
from exp4_survey import real
from exp6 import clip
from tools.naturalness.zh_p9_trajectory import _silence
from exp10_tract import measure
@dataclass(frozen=True)
class Mode:
    color:str='sync'
    contrast:float=.30
    shift:float=.0
    vowel:float=1.
    uv:float=.92
    level:float=.0
    finish:float=.0
    register:float=1.
    pitch:float=.0
    breath:float=.12
    details:float=.0
    tremor:float=.0
    ap:float=.41
    filter:float=.0
    blank:float=.0
def fits11():
    return dict(base=Tone(),sync=Tone(low=1.,body=1.,high=1.,detail=1.,air=.0), 
                pulse=Tone(low=.8,body=.73,high=.32,detail=.55,air=.0))
def swap(src,target,alpha):
    return src+alpha*(target-src)
def pure(u,hz,old,m,r,config,states=None,planner=None):
    x=u.control;out=x.copy()
    s,t=r.s,r.hz
    v=out.voiced
    pos=np.arange(len(v))
    level0=rms_db(x.log_env)
    f=out.f0_hz
    c=config
    base=np.median(f[v]) if planner is None else 238.
    old0=np.interp(pos,pos[old.voiced],old.f0_hz[old.voiced])
    factor=m.voiced.pitch_scale*m.excursion
    target=t*np.exp2((np.log2(f[v]/base)*factor*c.register+c.shift/12.)).clip(.48,1.94)
    f[v]=swap(target,old0[v],c.pitch).clip(60,470)
    cl=old.copy();cl.f0_hz[:]=f;cl.voiced[:]=v
    if c.color in ('sync','pulse'):
        cc=r.paint(x,cl,hz,fits11()[c.color])
        env=cc.log_env[v]
    elif c.color=='warp':
        env=interp(x.log_env[v],FREQ,m.voiced.axis)
    elif c.color=='base':env=old.log_env[v]
    else:env=x.log_env[v]
    if c.vowel<1.:
        env=level(env)*c.vowel+level(old.log_env[v])*(1.-c.vowel)
    if c.contrast:
        env+=c.contrast*(env-gf(env,4.,axis=1))
    if c.details:
        env+=c.details*(env-gf(env,1.,axis=0))
    lev=swap(level0,rms_db(old.log_env),c.level)
    out.log_env[v]=level(env)+DB*lev[v,None]
    u0=~v
    uv=swap(level(x.log_env[u0]),level(old.log_env[u0]),c.uv)
    out.log_env[u0]=level(uv)+DB*(lev[u0,None]+c.blank)
    var=(r.apy.mean(0)/np.maximum(.003,r.apx.mean(0))).clip(.25,3.5)
    modal=(x.bap[v]*var).clip(.005,.92)
    out.bap[v]=swap(x.bap[v],modal,c.ap)
    out.bap[v]=swap(out.bap[v],old.bap[v],c.breath)
    if c.tremor:
        out.jitter_frac[:]=swap(out.jitter_frac,old.jitter_frac,c.tremor)
        out.shimmer_frac[:]=swap(out.shimmer_frac,old.shimmer_frac,c.tremor)
    if c.finish and planner:relieve(out,u,planner.arcs)
    return out
def choices():
    return dict(plain=Mode(contrast=.0),raw=Mode(color='base',contrast=.0,uv=1.),color=Mode(color="pulse",breath=.68,ap=.86),
         tight=Mode(contrast=.46,level=.33,uv=.36,ap=.82,details=.13),stay=Mode(color='warp',uv=.0,contrast=.0,ap=.0,breath=.0))
def demo(sp,ids=None):
    if ids is None:ids=[-50,4,7,-22,26,0]
    p=Planner.load();e,cl=bind(p,sp);m=cl.speaker
    r=Color(part(p.voice),e.frames)
    for i in ids:
        if i>=0:
            u,old,hz=units(p,cl,testset()[i])
        else:
            u=real(dev_texts()[-i][0])
            old=m.convert(u)
            hz=u.control.f0_hz
        for label,cfg in choices().items():
            b=pure(u,hz,old,m,r,cfg,planner=p if i>=0 else None)
            emit(f'{sp}_{label}_{i}',b if i>=0 else clip(b,u),m,abs(i))
        if i<0:emit(f'{sp}_old_{i}',clip(old,u),m,abs(i))
        print(sp,i,flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(demo,['welt','ssb0005','ssb0073','sparkle']))
