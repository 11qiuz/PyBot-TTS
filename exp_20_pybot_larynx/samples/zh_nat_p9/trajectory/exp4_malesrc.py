from exp4 import *
from exp4_native import setup
from exp4_custom import CustomVoiced,CustomUV
from tools.naturalness.zh_p9_trajectory_index import unpack
from tools.naturalness.zh_p9_trajectory import Utterance
from types import SimpleNamespace
import copy
arms=['ms_orig','ms_norm','ms_unified','ms_primary']
options=dict(mode=sys.argv[2] if len(sys.argv)>2 else 'both',keys=['welt','ssb0073'],workers=2)
def init(v,e,m):
    b=Voice(ROOT/'male')
    n=MandarinVoice(b,e)
    setup(n,b,e)
    ch=b.tokens['uid']//10000
    index=np.unique(ch)
    cm={}
    print('male source',n.voiced.hz,flush=True)
    def sample(k,count):
        i=np.flatnonzero(ch==k)
        return unpack(b.frames[np.linspace(b.tokens[i[0]]['start'],b.tokens[i[-1]]['end']-1,count).astype(int)])
    dists=[]
    for k in index:
        h=copy.copy(n)
        h.voiced=CustomVoiced(sample(k,19000),e.frames)
        h.unvoiced=CustomUV(sample(k,24000),e.frames)
        cm[k]=h
        d=h.voiced.dist
        dists.append((np.mean(abs(d.target_mu-d.mu))+np.mean(abs(d.target_sd-d.sd)),k))
    k=min(dists)[1]
    strong=b.penalties+3.*(ch!=k)
    print(n.voiced.hz,'primary',sorted(dists),flush=True)
    return n,cm,ch,strong,b.penalties
def resolve(arm,m,u,params,pre,txt):
    n,cm,ch,strong,fl=params
    v=n.voice
    if 'male' not in pre:
        a=controls(v,txt,n.settings,cadence=n.cadence)
        pre['male']=a
    a=pre['male']
    if arm=='ms_primary':
        v._penalties=strong
        a=controls(v,txt,n.settings,cadence=n.cadence)
        v._penalties=fl
    c=n.convert(a)
    if arm!='ms_orig':
        who=ch[a.path]
        loc=np.zeros(len(c.voiced))
        for k,(l,s,r) in zip(who,a.spans):
            loc[l:r]=k
        out=c.copy()
        for k in np.unique(who):
            chosen=loc==k
            if arm=='ms_unified':
                # Map low-order spectral statistics of each source to the broadcast mixture.
                f=a.control.voiced & chosen
                d=cm[k].voiced.dist;g=n.voiced.dist
                sh=shape(interp(interp(a.control.log_env[f],FREQ,cm[k].voiced.axis),FREQ,BAND))
                q=(sh-d.mu)@(d.map@np.linalg.inv(g.map))+g.mu
                y=interp(q,BAND,np.interp(FREQ,n.voiced.axis,FREQ))
                out.log_env[f]=y+DB*(rms_db(a.control.log_env[f])-rms_db(y))[:,None]
            else:
                q=cm[k].convert(a)
                out.log_env[chosen]=q.log_env[chosen]
                out.bap[chosen]=q.bap[chosen]
        if arm=='ms_unified':
            raw=a.control.copy()
            raw.log_env[a.control.voiced]=out.log_env[a.control.voiced]
            out=n.convert(replace(a,control=raw))
        c=out
    return c,dict(coh_mix=n.art.phase)
