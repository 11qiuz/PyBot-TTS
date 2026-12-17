"""DEV-only comparisons of alternative articulation paths under identical clocks."""
from tools.naturalness.zh_p9_clone.voice import *
from tools.naturalness.zh_p9_clone.articulation import Selection,RimePath,articulate
from tools.naturalness.zh_p9_clone.audit import transitions
from tools.naturalness.zh_p9_clone.features import kind
from tools.naturalness.zh_p9_clone.motion import pitch,effort,relieve,restore_level
from tools.naturalness.zh_p9_trajectory_eval import PROFILES,STUDIO_SEED,_write_pcm24,corpus
from tools.naturalness.zh_p9_trajectory_voice import Enrollment
from tools.naturalness.zh_p9_trajectory_match import DB,FREQ,BAND,rms_db,shape,interp
from tools.naturalness.zh_p9_trajectory_index import ROOT
from tools.naturalness.zh_p9_trajectory_audit import dev_texts
from concurrent.futures import ProcessPoolExecutor
from scipy.ndimage import gaussian_filter1d as gf, minimum_filter1d,maximum_filter1d
from scipy.spatial.distance import cdist
from dataclasses import dataclass,replace
from collections import defaultdict,Counter
from pathlib import Path
import json,copy,sys

AREA=ROOT/'explore10'
AREA.mkdir(exist_ok=True)
def save(n,ctrl,m,i):
    y=synthesize_larynx_v2(ctrl,seed=STUDIO_SEED+i,coherent_phasor=m.phasor,coh_mix=.73,uv_level_boost_db=.35)
    _write_pcm24(AREA/(n+'.wav'),y)
def testset():
    return [s for _,s in corpus("conversation")+corpus("dev10")]+[
        '我今天早上醒得特别早，推开窗户一看，外面居然下雪了。',
        '你先别着急，我刚刚在楼下的便利店里，看到了 一把一模一样的伞。',
        '他把纸条翻过来，背面只写了三个字，别回头。',
        '你不是说，这次肯定来得及吗？',
        '先别急。你把刚才那句话，再慢慢地说一遍。',
        '我本来以为，到了这里，就能看见海了。',
        '小林只是笑了笑，什么也没有说。',
        '就这么定了，明天见！',
        '那辆车后来怎么样了？你倒是说呀！']
def bind(p,sp):
    e=Enrollment.read(next(PROFILES.glob(sp+'*.npz')))
    return e,Clone(p,e)
def raw_source(p,txt,rate):
    return p.prepare(txt,rate=rate)
def give(cl,u):
    out=cl.speaker.convert(u)
    restore_level(u.control,out)
    return relieve(out,u,cl.planner.arcs)
def voices(sp,ids=None):
    p=Planner.load()
    mode=(sp=='bz')
    if not mode:
        e,cl=bind(p,sp)
        speed=1.+.70*(cl.speaker.cadence.rate(1.)-1.)
    else:speed=1.
    g=Variable(p.voice)
    if ids is None:ids=[4,7,8,13,10,0,26,29] if not mode else [50,22,46,7,40,1]
    for i in ids:
        txt=testset()[i] if not mode else dev_texts()[i][1]
        words=p.phrasing.plan(txt)
        p.arcs.plan(words,p.contour)
        for label,opt in options().items():
            u=make(g,p,words,opt,speed)
            if mode:c=relieve(u.control,u,p.arcs)
            else:c=give(cl,u)
            save(f'{sp}_{label}_{i}',c,p.voice if mode else cl.speaker,i)
        print('done',sp,i,flush=True)

@dataclass(frozen=True)
class Cut(Selection):
    penalty:float=0.
    gate:float=0.
    motion:float=0.
    aperture:float=1.
    remove:bool=False

class Variable(RimePath):
    def middle(self,head,tail,w,p):
        a=head.ids;b=tail.ids
        if p.remove:
            cost=np.where(a[:,None]==b[None,:],-p.contiguous,np.inf)
            return cost,np.zeros_like(cost),np.zeros_like(cost)
        cost,x,y=super().middle(head,tail,w,p)
        same=a[:,None]==b[None,:]
        duration=(w['duration_ms']-w['onset_ms'])/5
        risk=(.76 if duration<18 else .0)+(.63 if w['tone']==3 else .0)
        risk+=.63*((self.t['voiced'][a,None]<.78)|(self.t['voiced'][b][None,:]<.78))
        cost+=~same*(p.penalty+risk*p.gate+.23*p.gate*np.maximum(.0,cost-4.4))
        return cost,x,y
    def edge(self,a,b,first,nxt,p):
        score=super().edge(a,b,first,nxt,p)
        if kind(nxt['onset'])>1:
            score=np.where(score>0.,p.aperture*score,score)
        return score
def options():
    return dict(full=Cut(),center=Cut(seam=1.43,neighbor=2.3,penalty=.94,gate=1.33,aperture=.52),
                safe=Cut(seam=.96,neighbor=1.51,penalty=1.35,gate=1.57,aperture=.45),
                same=Cut(remove=True,seam=1.10,neighbor=1.74,aperture=.44))
def make(g,p,words,opt,speed):
    w=[x.copy() for x in words]
    u=articulate(g,w,speed,p=opt)
    pitch(p.arcs,u,p.contour);effort(u,p.arcs)
    return u
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(voices,['bz','welt','ssb0005','sparkle','ssb0073']))
