from exp4 import *
from scipy.ndimage import uniform_filter1d
def obstruction(voice):
    t=voice.tokens
    result=[]
    for start in range(0,len(t),4096):
        u=t[start:start+4096]
        begin,end=u['start'],u['end']
        split=begin+u['split']
        length=end-split
        # Sample in phase coordinates. Avoid counting a quiet final release.
        j=split[:,None]+(np.linspace(.0,.83,22)*length[:,None]).astype(np.int32)
        x=voice.frames[j]
        v=x['pitch']>60
        lvl=x['level'].astype('f')
        intensity=np.clip((lvl+40)/16.,0.,1.)
        bad=intensity*(~v)
        first=((~v).cumprod(1).sum(1)*length*.83/22.)
        last=(~v[:,::-1]).cumprod(1).sum(1)*length*.83/22.
        on=np.maximum(begin[:,None],split[:,None]+np.arange(-11,3))
        cand=voice.frames[on]
        cl=cand['level'].astype('f')
        # Estimate release prominence above noise floor in the final 55 ms.
        fv=(cand['pitch']>60)
        r=np.where(fv,-80.,cl).max(1)
        span=cl.min(1)
        peak=lvl.max(1)
        centre=bad[:,4:17].mean(1)
        coverage=v.mean(1)
        p=np.column_stack([bad.mean(1),first,last,r,span,peak,centre,coverage]).astype('f')
        result.append(p)
    return np.concatenate(result)

def cost(t,stats):
    active,early,late,release,minimum,loudest,center,coverage=stats.T
    stops=np.isin(t['onset'],['b','d','g'])
    asp=np.isin(t['onset'],['p','t','k','q','c','ch'])
    sib=np.isin(t['onset'],['s','sh','x','f','h','zh','z','j'])
    weak=(t['tone']==5)
    onset=stops*np.clip((-34.-release)/13.,0.,1.4)*.7
    onset+=asp*np.clip((-27.-release)/10.,0.,1.4)*.64
    onset+=sib*np.clip((-26.-release)/10.,0.,1.4)*.44
    onset+=stops*np.clip((minimum+32.)/10.,0.,1.1)*.4
    onset+=np.minimum(np.maximum((early-3.)/7.,0.),1.2)*(1.+.25*stops)
    voice=(1.+weak*-.5)*(.75*active+1.34*center+.93*np.clip((.86-coverage)*1.95,0.,1.)+
                         .73*np.clip((-23.-loudest)/5.,0.,1.3))
    return np.column_stack([onset,voice]).astype('f')

if __name__=='__main__':
 v=Voice()
 info=obstruction(v);loss=cost(v.tokens,info)
 np.save(ROOT/'gaps.npy',loss)
 print('cost',np.percentile(loss,[10,50,75,90,99],axis=0))
 for a in ['d','b','g','p','t','k','h','j','s','sh','']:
  print(a,np.median(info[v.tokens['onset']==a],axis=0).round(1))
 for text in CONVERSATION[:10]:
  u=controls(v,text,MandarinVoice.__init__.__kwdefaults__['settings'])
  print(' '.join(w['hanzi']+str(round(float(f.sum()),1)) for w,f in zip(u.units,loss[u.path]) if f.sum()>.4))
