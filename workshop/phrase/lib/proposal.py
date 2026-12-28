"""One phonetic solve at the final colored target. No ASR or file selection at runtime."""
import engine,analogy,guardphone
import numpy as np
from scipy.special import expit

def direct(signal,ctr,voice,p,personal):
    low=analogy.change(signal,ctr)
    wide=analogy.change(signal,ctr,wide=.8,bevel=.5,steady=.5)
    return engine.project_voice(wide)+.25*personal.delta(p,signal[1],low)

def edit(query,guide,goal,keep):
    if keep:
        power=engine.level(guide)
        w=expit((power-np.percentile(power,90)+26.)/2.5)
        w=w/w.sum()
        bias=w@(engine.norm(goal)-engine.norm(guide))
        compare=goal-bias[None,:]
    else:compare=goal
    dx,_=guardphone.correction(query,guide,compare,reg=.08,slack=.4,retain=.94,minimum=.99,clarity=1.5)
    dx=dx.clip(-12.,12.)
    if keep:
        dx=dx-(w@dx)[None,:]
    return engine.norm(goal+dx)+engine.level(goal)[:,None]

def protected(signal,ctr,voice,p,personal,keep):
    goal=direct(signal,ctr,voice,p,personal)
    query=guardphone.Text(voice.group,signal[1].spans,p.words)
    return edit(query,signal[3],goal,keep)

def adapt(arm,who,home,sp):
    if arm=='direct':who.strategy=direct
    elif arm in ('color','last'):
        who.strategy=lambda *args:protected(*args,keep=arm=='color')
    else:raise ValueError(arm)
    return who
