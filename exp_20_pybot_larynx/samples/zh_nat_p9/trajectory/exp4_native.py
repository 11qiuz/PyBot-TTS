from exp4 import *
from exp4 import _write_pcm24
from exp4_custom import CustomVoiced,CustomUV
from tools.naturalness.zh_p9_trajectory import Utterance,decode
from tools.naturalness.zh_p9_trajectory_index import unpack
from tools.naturalness.zh_p9_trajectory_cadence import pitch_factor
import soundfile as sf
def setup(m,v,e):
    m.voiced=CustomVoiced(base_sample(v,19000),e.frames)
    m.unvoiced=CustomUV(base_sample(v,24000),e.frames)
    m.excursion=pitch_factor(e.frames,m.voiced.pitch_scale)
def raw(v,i):
    t=v.tokens
    u=t[t['uid']==t[i]['uid']]
    a,b=int(u['start'][0]),int(u['end'][-1])
    lo,hi=max(0,a-6),min(len(v.frames),b+12)
    x=unpack(v.frames[lo:hi]).astype(float)
    rows=[];spans=[]
    for row in u:
        rows.append({'hanzi':str(row['hanzi']),'onset':str(row['onset']),'final':str(row['final']),
                     'tone':int(row['tone']),'pause_after_ms':float(row['pause'])})
        spans.append((int(row['start'])-lo,int(row['start']+row['split'])-lo,int(row['end'])-lo))
    c=decode(x)
    return Utterance(rows,None,spans,c),float(np.median(c.f0_hz[c.voiced]))
def emit(c,phasor,name):
    y=synthesize_larynx_v2(c,seed=2026,coherent_phasor=phasor,uv_level_boost_db=.35,coh_mix=.73)
    _write_pcm24(ROOT/'convert'/(name+'.wav'),y)
if __name__=='__main__':
 for bank in ['male','bz']:
    v=Voice(ROOT/bank)
    t=v.tokens
    print(bank,'onsets',sorted(set(t['onset'])),'finals',sorted(set(t['final'])),flush=True)
    spks=['ssb0073','welt']
    pairs=[raw(v,i) for i in [0,120,800]]
    for i,(u,hz) in enumerate(pairs):
        print(bank,i,round(hz),''.join(z['hanzi'] for z in u.units),flush=True)
        emit(u.control,v.phasor,bank+f'_real_{i}')
    for sp in spks:
        e=Enrollment.read(next(PROFILES.glob(sp+'*.npz')))
        m=MandarinVoice(v,e)
        setup(m,v,e)
        print(sp,m.voiced.hz,m.voiced.source_hz,flush=True)
        for i,(u,hz) in enumerate(pairs):
            c=u.control.copy()
            c.f0_hz*=238./hz
            p=m.convert(replace(u,control=c))
            emit(p,e.phasor,bank+f'_{sp}_{i}')
        for i in [1,2,4,5,7,9,12,14]:
            try:u=controls(v,CONVERSATION[i-1],m.settings,cadence=m.cadence)
            except Exception as err:print('skip',i,err);continue
            p=m.convert(u)
            emit(p,e.phasor,bank+f'_{sp}_talk_{i}')
            if sp=='ssb0073':
                c=u.control.copy();c.f0_hz*=m.voiced.source_hz/238.
                emit(c,v.phasor,bank+f'_base_talk_{i}')
