from exp4_survey import *
from tools.naturalness.zh_p9_trajectory import decode
def report(maps):
    fmt=("stdev","levdev","voiced","active","voiced_length","uv_length","peakgap","prominence","Δst4","Δdb4","Δsp1","Δsp4","Δsp20","ap1","ap3","join_dump","join_change","join_vel","dur_plain","dur_final")
    print(' '.join(fmt))
    for k,t in maps.items():
        print(k,' '.join('%.2f'%np.mean(t[q]) if q in t else '-' for q in fmt))
if __name__=='__main__':
 v=Voice()
 for sp in ['welt','ssb0073','ssb0005','sparkle']:
    e=Enrollment.read(next(PROFILES.glob(sp+'*.npz')))
    m=MandarinVoice(v,e)
    d=defaultdict(lambda: defaultdict(list))
    print(sp,m.cadence)
    measure(decode(e.frames),[],[],d[sp])
    for txt in CONVERSATION:
        u=controls(v,txt,m.settings,cadence=m.cadence)
        measure(u.control,u.spans,u.units,d['input'])
        measure(m.convert(u),u.spans,u.units,d['output'])
    report(d)
