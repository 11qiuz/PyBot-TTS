from exp4 import *
from exp4_native import setup
from exp4_gesture import timing,P
arms=['ss_slow','ss_pause']
options = dict(mode=sys.argv[2] if len(sys.argv)>2 else 'both', workers=2)
def init(v,e,m):return None
def resolve(arm,m,u,params,pre,txt):
    u=controls(m.voice,txt,replace(m.settings,rate=.94),cadence=m.cadence) if arm=='ss_slow' else timing(m,txt,P(pace=.94,regular=.4))
    return m.convert(u),dict(coh_mix=m.art.phase)
