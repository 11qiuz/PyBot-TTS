"""Change exactly one parameter family on the same development reference clock.
Reference material is used only here. No target text, raw residual, or direct
recorded phase is passed to the synthesis engine.
"""
from exp10_tract import *
from tools.naturalness.zh_p9_trajectory_match import Voiced,Unvoiced
from tools.naturalness.zh_p9_trajectory import decode,Utterance,_silence
from tools.naturalness.zh_p9_trajectory_index import unpack
from tools.naturalness.zh_p9_trajectory_cadence import phonation,close_voicing

def take_profile(e):
    f=e.frames
    ids=np.flatnonzero((f[:,1]==-102.)&np.all(f[:,2:8]==1.,axis=1)&np.all(f[:,9:]==0.,axis=1))
    edges=np.r_[0,ids+1,len(f)+1]
    return [f[a:b-1] for a,b in zip(edges,edges[1:]) if b-a>=80]
def part(v):
    start=np.flatnonzero(v.tokens["initial"])
    out=[]
    for k in start[::50]:
        a=v.tokens["start"][k]
        i=k
        while 1+i<len(v.tokens) and v.tokens['uid'][i+1]==v.tokens['uid'][k]:i+=1
        b=v.tokens["end"][i]
        out.append(unpack(v.frames[a:b]).astype(float))
        out.append(_silence(2))
        if sum(map(len,out))>6200:break
    return np.concatenate(out)
def translate(X,x,T):
    a=Voiced(X,T)
    b=Unvoiced(X,T)
    c=x.copy()
    m=c.voiced
    c.f0_hz[m]*=238./a.source_hz
    y=c.copy()
    a.apply(c,y,np.zeros(len(m)))
    b.apply(c,y)
    return y
def restore(c,ref,which):
    z=c.copy()
    if 'f' in which:z.f0_hz[:]=ref.f0_hz;z.voiced[:]=ref.voiced
    if 'a' in which:z.bap[:]=ref.bap
    if 'e' in which:z.log_env[:]=ref.log_env
    if 'd' in which:
        z.log_env[:]+=DB*(rms_db(ref.log_env)-rms_db(z.log_env))[:,None]
    return z
def diagnose(voice,sp):
    e=Enrollment.read(next(PROFILES.glob(sp+'*.npz')))
    sets=take_profile(e)
    print(sp,[len(q) for q in sets],flush=True)
    if len(sets)<2:return
    num=0
    while num+2<len(sets) and sum(map(len,sets[:num+1]))<650:num+=1
    target=np.vstack(sets[num+1:]);ref=np.vstack(sets[:num+1])
    source=part(voice)
    native=decode(ref)
    cloned=translate(target,native,target)
    bz=translate(target,native,source)
    back=translate(source,bz,target)
    altered=native.copy()
    pos=np.arange(len(ref));v=native.voiced;f=native.f0_hz
    st=np.interp(pos,pos[v],np.log(f[v]))
    altered.f0_hz[v]=np.exp(gf(st,3.)[v])
    varied=native.copy()
    diff=gf(st,2.)-gf(st,21.)
    varied.f0_hz[v]=f[v]*np.exp((-.71*diff)[v])
    dynamic=native.copy()
    dynamic.log_env[v]=gf(native.log_env,.9,axis=0)[v]
    z=restore(back,native,'fad')
    cuts=np.r_[False,np.diff(v)!=0]
    m=gf(maximum_filter1d(cuts.astype(float),5),.82)
    contour=level(z.log_env)
    real=level(native.log_env)
    delta=contour-real
    high=native.copy()
    high.log_env[v]+=np.interp(FREQ,[0.,2200.,3200.],[0.,0.,1.])*delta[v]
    low=native.copy();low.log_env[v]+=np.interp(FREQ,[0.,420.,950.],[1.,1.,0.])*delta[v]
    middle=native.copy();middle.log_env[v]+=np.interp(FREQ,[0.,500.,950.,2300.,3200.],[.0,.0,1.,1.,.0])*delta[v]
    smooth=rest=restore(cloned,native,'fad')
    for k,c in dict(native=native,same=cloned,sc=smooth,bz=bz,back=back,bf=restore(native,back,'f'),be=z,bt=restore(back,native,'e'),ba=restore(native,back,'a'),
        gl=altered,dim=varied,flow=dynamic,up=restore(high,native,'d'),lo=restore(low,native,'d'),mid=restore(middle,native,'d')).items():
        save(f'{sp}_ee2_{k}',c,e,0)
if __name__=='__main__':
    v=Voice()
    for sp in ['welt','ssb0073','sparkle','ssb0005']:diagnose(v,sp)
