"""Mandarin DSP. Only compact public controls, speaker tables and text enter the engine."""
import numpy as np
from scipy.special import logsumexp
import acting, actor, analogy, available, radiate, guardphone, tiles, flowpath
from cells import LN, HOP
from powerfit import measure, realize, M
from decoder import trace_path
import e1_lib

def level(x):
    return logsumexp(LN*x,axis=1)/LN

def norm(x):
    return x-level(x)[:,None]

def project_voice(goal):
    z=norm(goal)
    mu=z.mean(1,keepdims=True)
    return norm(mu+1.1*(z-mu))+level(goal)[:,None]

def words_of(plan):
    return [dict(on=w['onset'],fin=w['final'],tone=int(w['tone'])) for w in plan.words]

class Personal:
    def __init__(self,meta,V,bias,factors):
        self.pm=e1_lib.PersonalMaker(meta['vocab'],extra=meta['p_extra'],dct_k=meta['p_dct'])
        self.V=V.astype(np.float64).T
        self.C=factors.astype(np.float64)
        self.mean=meta['alpha_mean']*bias.astype(np.float64)[None,:]
    def delta(self,p,tr,goal):
        h=len(goal)
        n=len(tr.s.f0)
        phi=self.pm.build(words_of(p),tr.spans.astype(np.int32),n,
            tr.s.f0.astype(np.float32).astype(float),tr.level.astype(np.float32).astype(float),
            goal.astype(np.float32).astype(float),np.minimum(2*np.arange(h),n-1))
        y=self.mean+1.5*((phi.astype(np.float64)@self.C)@self.V)
        return y.astype(np.float32).astype(float)

def path(g,p,voice,score,seed,rate=1.,pitch=0.):
    plan,b=acting.place(p,score)
    native=trace_path(g,plan,g.select(plan))
    query,_=acting.staged(native,voice,p,score,seed,b,pitch=0.,energy=0.,mood=0.,tempo=rate,offset=pitch)
    raw=actor.wave(query,seed,breath=1.)
    # At hint=6 the linguistic matcher replaces the initial unconstrained path in full.
    data=tiles.readout(measure(raw,M),query.s)
    return actor.Draw(voice.states,query,raw,data,None,None,None,seed)

def guarded(signal,ctr,voice,p):
    d,tr,raw,guide,_,_=signal
    text=guardphone.Text(voice.group,tr.spans,p.words)
    goal=analogy.change(signal,ctr)
    # E1 consumes the refined 72-band targets. The third raw resynthesis and
    # the entire first dispersed waveform have no consumer.
    for _ in range(2):
        actual=measure(realize(raw,{M:goal},passes=3),M)
        adj,_=guardphone.edit(text,guide,actual,reg=.08,slack=.4,retain=.94,minimum=.99,clarity=1.5)
        goal=goal+adj-actual
    return goal

def targets(signal,ctr,voice,p,personal):
    low=guarded(signal,ctr,voice,p)
    goal=analogy.change(signal,ctr,wide=.8,bevel=.5,steady=.5)
    return project_voice(goal)+.25*personal.delta(p,signal[1],low)

def voiceout(tr,goal,guide,seed,profile):
    task=radiate.Task(tr,int(seed),None,goal,guide,None,None)
    wave=available.realize_voice(task,profile,mode='disperse',lock=.89,passes=3)
    return np.r_[wave,np.zeros(13*HOP)]

class Speaker:
    strategy=staticmethod(targets)
    def __init__(self,graph,body,personal,read_text):
        self.graph=graph
        self.voice,self.score,self.counter=body
        self.personal=personal
        self.read_text=read_text
    def controls(self,text,seed,rate=1.,pitch=0.):
        p=self.read_text(text)
        d=path(self.graph,p,self.voice,self.score,seed,rate,pitch)
        signal=analogy.acquire(d,self.voice,p,self.counter,hint=6.)
        goal=self.strategy(signal,self.counter,self.voice,p,self.personal)
        return signal[1],goal,signal[3]
    def say(self,text,seed=3025,rate=1.,pitch=0.):
        return voiceout(*self.controls(text,seed,rate,pitch),seed,self.voice.profile)
