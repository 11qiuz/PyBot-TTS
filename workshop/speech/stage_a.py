"""S1 path/physical/say, in the S1 interpreter. No lab modules, script lists, files of previous utterances or E1 correction."""
import sys
from shared import L,profile,setup
KIT=setup('a')
import numpy as np
import runtime,engine,analogy,actor,tiles,surface,profiles,frontdata
from compact import Graph
from lookup import Windows
from powerfit import measure,M
from weave import Track
from cells import Stream
def forbidden(*args,**kw):raise RuntimeError('本入口仅运行原五段 A。')
engine.Personal.delta=forbidden

# Exact numeric sections from ../stride_audio.py.
def physical(d,p,v,c):
    tr=actor.commands(d)
    x=actor.wave(tr,d.seed,breath=1.)
    guide=measure(x,M)
    readout=tiles.readout(guide,tr.s)
    target=analogy.T.predict(tr,p,v.group,hz=v.profile.hz,pulse=.47)
    signal=(d,tr,x,guide,readout,target)
    goal=engine.project_voice(analogy.change(signal,c,wide=.8,bevel=.5,steady=.5))
    return dict(wide=goal.astype('f2'),f0=tr.s.f0.astype('f4'),level=tr.level.astype('f4'),db=tr.s.db.astype('f2'),
                noise=tr.s.noise.astype('f2'),guide=guide.astype('f2'),spans=np.int32(tr.spans))
def say(z,seed,profile):
    tr=Track(Stream(z['f0'].astype(float),z['db'].astype(float),z['noise'].astype(float)),z['level'].astype(float),z['spans'],[],[],[],{})
    w=engine.voiceout(tr,z['wide'].astype(float),z['guide'].astype(float),seed,profile)
    return runtime.pcm(w),len(w)

class Stage:
    def __init__(self):
        runtime.check()
        directory=L/'library'
        self.g=Graph(directory,Windows(directory))
        self.key=self.data=self.pack=None
        self.shared=frontdata.unpack('personal'),np.zeros((72,1))

    def load(self,k,personal):
        if k!=self.key:
            data,_=profiles.restore(profile(k,'a'),self.shared)
            self.key=k
            self.data=data
            self.pack=None
        return self.data

    def render(self,key,text,seed,arms,early):
        v,score,c=self.load(key,'personal'in arms)
        self.g.fallbacks.clear()
        p=surface.pronounce(text)
        notes=dict(mode='original',moved=(),deleted=(),nominal_ms=())
        d=engine.path(self.g,p,v,score,seed)
        d,_=analogy.choose(d,v,p,c,hint=6.)
        z=physical(d,p,v,c)
        phone=np.asarray([[w['onset'],w['final'],str(w['tone'])]for w in p.words])
        ref={k:z[k]for k in ('wide','noise','f0','level','spans')}
        ref.update(phone=phone,path=d.path.astype('i4'),count=len(v.states.network.db.ids))
        n=(len(ref['f0'])+13)*120
        audio={}
        if 'base'in arms:
            audio['base'],count=say(z,seed,v.profile)
            assert count==n
        notes.update(samples=n,spoken=''.join(w['hanzi']for w in p.words),
            syllables=[''.join(t)for t in phone.tolist()],seed=seed,span=z['spans'].tolist())
        runtime.check()
        return ref,notes,audio

    def close(self):
        self.g.close()
