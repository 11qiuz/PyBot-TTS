from exp8_arc import *
from exp5_clone import adjust,voice
from exp6 import SPEAKERS
from tools.naturalness.zh_p9_trajectory_cadence import close_voicing

def closed(u,m):
    x=m.convert(u)
    return x
def ways(m,txt,P,G,A):
    cases={}
    for key in ['read','flow','arc']:
        u=deliver(P,G,A,txt,variations()[key],rate=m.cadence.rate(1.))
        cases[key]=closed(u,m)
    return cases
def demo(sp,ids=None,test=ways):
    if ids is None:ids=[4,0,7,8,13,26,30,29,33]
    v=Voice();h,P,G,A=build_arcs(v)
    e,m=voice(v,sp);adjust(m,1.29)
    for i in ids:
        txt=textset()[i]
        for k,b in test(m,txt,P,G,A).items():
            save8(f'{sp}_{k}_{i}',b,m,seed=STUDIO_SEED+i)
        print(sp,i,flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(demo,SPEAKERS))
