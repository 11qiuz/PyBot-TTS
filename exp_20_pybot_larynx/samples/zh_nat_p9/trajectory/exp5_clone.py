from exp5_motion import *
from exp5 import _DEFAULT
from tools.naturalness.zh_p9_trajectory_voice import _masks,_accent
from tools.naturalness.zh_p9_trajectory_cadence import Cadence

def voice(v,sp):
    e=Enrollment.read(next(PROFILES.glob(sp+'*.npz')))
    return e,MandarinVoice(v,e)
def clone(m,model,g,txt,c,p=None):
    u=repair(plan(txt))
    m.plan(u,c)
    cfg=replace(model.settings,rate=model.cadence.rate(1.),bridge=c.bridge)
    p=p or replace(trials()['dp'],duration=.83,level=.42)
    u=build(g,txt,p,cfg=cfg,planned=u)
    return m.paint(u,c)
def adjust(model,ratio=1.37):
    model.art=replace(model.art,tone=.61)
    model.excursion*=ratio
def suite():
    return dict(long=Move(natural=.66,contour=.40,length=.66,range=1.16,db=.71,bridge=True),
        motion=Move(),plain=tests()['plain'])
def demo(speakers,ids,settings=suite,generator=clone):
    v=Voice();h=Phrase(v);m=Motion(v,h);g=Graph(v)
    for sp in speakers:
        e,model=voice(v,sp)
        ratio=1.38
        adjust(model,ratio)
        print(sp,'pitch',round(model.pitch_hz),model.cadence,'stretch',round(model.excursion,2),flush=True)
        for i in ids:
            txt=textset()[i]
            for arm,c in settings().items():
                u=generator(m,model,g,txt,c)
                ctrl=model.convert(u)
                y=synthesize_larynx_v2(ctrl,seed=STUDIO_SEED+i,coherent_phasor=model.phasor,coh_mix=model.art.phase,uv_level_boost_db=.35)
                wav(f'{sp}_{arm}_{i}',y)
            print(i,txt,flush=True)
if __name__=='__main__':demo(['welt','ssb0005','ssb0073','sparkle'],[0,4,7,8,13,26,30])
