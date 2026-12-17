from exp11 import *
from exp10_self import translate,restore
from exp10_ee import part
from exp10_tract import level
def move_to(x,y,u,dest,bend=.91,ratio=None):
    r=Color(x,y,bend,ratio)
    h=np.maximum(62.,u.f0_hz)
    b=dest.copy()
    use=Tone(low=1.,body=1.,high=1.,detail=1.,air=.0)
    return r.paint(u,b,h,use)
def diagnose(sp):
    p=Planner.load();e,cl=bind(p,sp)
    clips=take_profile(e)
    n=1
    while n+1<len(clips) and sum(map(len,clips[:n]))<650:n+=1
    src=np.vstack(clips[n:])
    test=np.vstack(clips[:n])
    z=decode(test)
    bz=part(p.voice)
    to=translate(src,z,bz)
    ctrl=translate(bz,to,src)
    from0=restore(ctrl,z,'fad')
    def close(bend,scale):
        b=move_to(src,bz,z,to,bend,scale)
        out=move_to(bz,src,b,ctrl,bend,1./scale if scale else None)
        return restore(out,z,'fad')
    for name,f in [('direct',z),('cascade',from0),('roundtrip',close(.91,None)),('flat',close(.0,None)),('unit',close(.91,1.))]:
        emit(sp+'_check_'+name,f,e,0)
        q=z.voiced & (rms_db(z.log_env)>np.percentile(rms_db(z.log_env),92)-18)
        score=level(f.log_env[q])-level(z.log_env[q])
        err=[round(np.sqrt(np.mean((score[:,(FREQ<a)&(FREQ>=b)]/DB)**2)),2) for b,a in [(70.,400.),(400.,2300.),(2300.,4400.),(4400.,8000.)]]
        print(sp,name,err,flush=True)
if __name__=='__main__':
    for sp in ['welt','ssb0005']:diagnose(sp)
