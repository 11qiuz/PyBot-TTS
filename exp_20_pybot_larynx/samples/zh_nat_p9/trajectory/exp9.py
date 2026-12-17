"""Test phrase focus over whole stress groups. No reference line."""
from exp8_sigh import *
from exp8 import _write_pcm24
import re
AREA9=ROOT/'explore9'
AREA9.mkdir(exist_ok=True)
def wav9(label,c,m,seed=2026):
    y=synthesize_larynx_v2(c,seed=seed,coherent_phasor=m.phasor,coh_mix=.73,uv_level_boost_db=.35)
    _write_pcm24(AREA9/(label+'.wav'),y)
@dataclass(frozen=True)
class Focus:
    emphasis:float=1.
    shape:float=1.
    timing:float=1.
    stretch:float=1.
    power:float=1.
    clause:float=1.
    gap:float=1.
    distance:float=1.
    min_pron:float=.0
    tempo:float=1.
    pause:float=1.
    cadence:float=.70
    grammar:float=1.22
    condition:float=.0
    guard:float=1.
    weaken:float=.0
    prompt:float=.0
    vuv:float=1.
    tune:float=1.
CONTENT=re.compile('谁|哪儿|哪[个位家本天款件]|几点|什么|怎么|多久|多[少远高大重]|为什么|真的|其实|简直|根本|明明|难道|终于|已经|到底|反而|原来|竟然|特别|居然|果然|偏偏|从来|根本|最[多少好]|千万|千万别|别|小心|慢点|一定|马上|必须|肯定|不可能|绝对|没[有想]|不是|都没|连|才|一(?=[毛百分钱步句口个把首杯张模眼场次点])|[零二三四五六七八九十几两半](?=[百十个件块月天分秒点字人米岁本杯年月日时])|[红蓝绿白黑黄]色|更(?=[好差高低远大快慢美])|还(?=[有在是会能])')
LIGHT=re.compile('(?:我|你|他|她|它|咱|您)(?:们)?(?:把|就|想|给|也|会|要|说|在|是)?|这个|那个|一些|的话|那么|好像|怎么说|有点|一下|就是|可以|然后|但是|要是|可能|觉得|比如|因为|那个|这里|这儿')
BIND=('以为','好像','曾经','没想到','没想','想到','知道','告诉','怎么','什么','还是','现在','我们','他们','你们','来得及','来不及','不好','已经','可能','这儿','派对','休息','时候','如果','因为','所以','然后','这个','那个','出去','下来','觉得','可以','不可能','只有','还是','今天','明天','昨天','有点','回答','一点','一样','终于','那样','一起','一下','事情','突然','重要','时候','照片','外套','手里','下雨','小心','没事','每天','准备')
def focus_vector(group,p):
    text=target_chars(group)
    n=len(group)
    phase=np.linspace(0.,1.,n)
    idx=np.arange(n)
    X=ProsodyData.phrase(group)
    t=X.tone;cut=X.bg
    chars=X.hanzi
    light=X.weak*.63
    light=np.where(t==5,1.,light)
    for m in LIGHT.finditer(text):
        s=m.start();e=m.end()
        light[s:e]=np.maximum(light[s:e],.80 if s==0 and e<n else .56)
    important=np.zeros(n)
    for m in CONTENT.finditer(text):
        s=m.start();e=m.end()
        important[s:e]=np.maximum(important[s:e],1.)
        if e<n and text[s] in '别才连':important[s+1]=.83
    for i,w in enumerate(group):
        if w['focus'] and t[i]!=5:important[i]=max(important[i],.83)
    if n==1:important[0]=.35
    if text.endswith('就是我') or text.endswith('是你'):important[-1]=1.12
    # At least one focal word in a small phrase, avoid neighboring peaks.
    n_end=np.maximum.accumulate(np.where(cut[::-1]>=1,-idx[::-1],-n))[::-1]
    loc=-n_end
    heads=np.maximum.accumulate(np.where(X.before_brk>=1,idx,0))
    loc=np.minimum(loc,n-1)
    baseline=.14+.55*phase-.82*light
    baseline+=.32*(idx==heads)+.24*(idx==loc)-.48*(t==5)+.11*(t==1)
    score=baseline+2.*important
    accents=np.zeros(n)
    foot=np.zeros(n)
    start=0
    for i in range(n):
        if (cut[i]>=2 and i-start>=2 and n-i>=3) or i+1==n:
            seg=slice(start,i+1)
            a=score[seg]
            chosen=int(a.argmax())+start
            level=np.minimum(1.25,.81+.39*important[chosen])*(.76 if i-start<=1 else 1.)
            if i+1==n and n>3 and t[chosen]!=5 and important[chosen]<.4:level+=.1
            accents[chosen]=level
            for j in range(heads[chosen],loc[chosen]+1):
                if j!=chosen:accents[j]=max(accents[j],.56*level*(1.-.86*light[j]))
            if i-start>=6:
                b=a.copy();b[max(0,heads[chosen]-start-1):loc[chosen]-start+2]=-5.
                pick=int(b.argmax())+start
                if score[pick]>.15 and abs(pick-chosen)>=3:
                    accents[pick]=max(accents[pick],.73+.21*important[pick])
            foot[seg]=np.linspace(1.,-.7,i-start+1)
            start=i+1
    strength=accents+.18*important-.51*light*(accents<.35)
    smooth=gf(strength,.85)
    center=strength.mean()
    accent=(strength-.56*center)*.81+smooth*.31
    accent-=.27
    if n<4:accent*=.72
    if n==1:accent[:]=0.
    move=gf(accents,.85)*1.65
    move-=move.mean()
    # Each accent licenses quicker, less articulated function words before
    # it, as well as a longer and stronger focal syllable.
    lead=(idx<np.argmax(accents))&(idx<=1)&(n>=5)
    stretch=accent*.244-.063*lead+.035*(cut==2)-.012*(n>6)
    stretch+=np.where((t==5)&(idx==n-1),.025,.0)
    strongest=accents.argmax()
    # De-emphasize the trailing material in a question after its focus.
    post=np.maximum(0.,idx-strongest).clip(0.,3.)/3.
    pressure=accent*2.90+.85*move-.55*post+.20*foot
    level=1.14*move+.52*foot-.66*post+.25*np.maximum(strength,0)
    off=level-.35*level.mean()
    return np.column_stack([accent,stretch,pressure,off,post,accents,light])
def cadence9(P,txt,p):
    words=P.plan(plan(txt),ParseCfg(short=p.grammar,long=.58))
    n=len(words)
    a=0
    for i,w in enumerate(words):
        stop=w['punct_after']
        if w['pause_after_ms']<35. and i+1<n:continue
        prev=i+1-a
        after=n-i-1
        count=min(after, max(0, next((j+1 for j,v in enumerate(words[i+1:]) if v['punct_after']),after)))
        if i+1<n:
            if stop in ('，',',','、'):
                ms=54.+np.clip(.52*prev+.48*count,2.,10.)*17.
                if w['tone']==5:ms+=26.
                if stop=='、':ms*=.53
                if w['hanzi'] in '但说是得想看在才':ms*=.71
            elif not stop:
                ms=(46.+3.8*min(8,prev)) if w['pause_after_ms']<100. else 85.+4.*min(8,prev)
            else:
                ms=w['pause_after_ms']+np.clip(prev+count-10.,-4.,4.)*12.
            w['pause_after_ms']=p.pause*ms
        a=i+1
    return words
def pre(group,p):
    q=focus_vector(group,p)
    for i,(w,d) in enumerate(zip(group,q)):
        w['pros']=d
    return q
def revise(group,p):
    dur=0.
    for w in group:
        accent,stretch,pressure,off,post,score,light=w['pros']
        a=w['onset_ms']
        b=w['duration_ms']-a
        w['onset_ms']=a*np.exp(.61*stretch*p.timing)
        w['duration_ms']=w['onset_ms']+b*np.exp(stretch*p.timing)
        shock=p.power*pressure
        w['target_db']=np.clip(w['target_db']+shock,-34.,-10.)
        w['gain_db']=w['target_db']+21.5
        f=np.array(w['f0_3pt_st'])
        f=f*(1.+.20*p.shape*accent)+p.clause*off
        w['f0_3pt_st']=f.clip(-11.,11.).tolist()
def voice9(u,p):
    c=u.control;v=c.voiced
    if not v.any():return
    f=c.f0_hz
    x=np.arange(len(f))
    st=np.interp(x,x[v],12.*np.log2(f[v]/238.))
    off=np.zeros(len(st))
    mask=np.zeros(len(st))
    peak=np.zeros(len(st))
    for j,(w,(l,s,r)) in enumerate(zip(u.units,u.spans)):
        a,d,g,h,post,b,light=w['pros']
        t=w['tone']
        z=np.clip((np.arange(l,r)-s+.5)/(r-s),0.,1.)
        direction=np.where(t==1,1.,np.where(t==2,-.2+1.6*z,np.where(t==3,-1.1,np.where(t==4,1.3-2.2*z,0.))))
        mask[l:r]=h*p.clause
        peak[l:r]=(a*.28-.12*post)*p.shape
        off[l:r]=1.46*p.emphasis*a*direction+np.where(t==3,-.52,np.where(t==2,.74*(z-.25),np.where(t==4,.61*(.4-z),0.)))*p.tune
    z=st+gf(mask,5.)+gf(off,2.4)+st*gf(peak,3.25)
    f[v]=238.*np.exp2(z[v].clip(-11.4,11.4)/12.)
def spoken(P,G,A,txt,p=Focus(),m=None,output=None):
    a,t,b=variants()['air']
    a=replace(a,length=.73,dynamic=.71,contour=.79,spread=1.03,emphasis=.29)
    t=replace(t,level=.93,curve=.68,duration=.91,duration_on=.89,post=.53)
    b=replace(b,noexcite=.46,noise=.66,donor=.50)
    words=cadence9(P,txt,p)
    rate=p.tempo*(1.+p.cadence*(m.cadence.rate(1.)-1.) if m is not None else 1.)
    for g in bound(words):pre(g,p)
    A.plan(words,a)
    for g in bound(words):revise(g,p)
    track=Track(lanczos=.93,native=.65,texture=.29,duration=t.duration,onset_scale=t.duration_on)
    u=mixed(G,words,rate,track,bridge=a.revoice,render_fn=rime8)
    A.paint(u,a);effort(u,A,t);voice9(u,p)
    c=(output or outp)(m,u,t) if m is not None else u.control
    if p.vuv:relieve(c,u,A,b)
    return replace(u,control=c)
def variations9():
    d=Focus()
    return dict(focus=d,soft=replace(d,emphasis=.6,shape=.6,timing=.63,power=.70,clause=.52,grammar=.83,cadence=.85),
          live=replace(d,timing=1.26,power=1.26,shape=1.2,emphasis=1.25,tempo=1.04,grammar=1.26,clause=1.41))
def runone(i,v,g,h):
    if not hasattr(g,'m'):g.m=loadp(v)
    return {k:spoken(*g.m,text8(i),p) for k,p in variations9().items()}
def demo9(sp,ids=None,variants=variations9,gen=spoken):
    v=Voice();P,G,A=loadp(v)
    if sp!='bz':
        e,m=voice(v,sp);adjust(m,1.29)
    else:m=None
    for i in (ids if ids is not None else ([50,22,46,1,40,7,15,104,107,113,126,129,134] if sp=='bz' else [4,7,0,8,13,26,29,33,10,11])):
        txt=text8(i) if sp=='bz' else textset()[i]
        for name,p in variants().items():
            u=gen(P,G,A,txt,p,m)
            wav9(f'{sp}_{name}_{i}',u.control,m or v,seed=(2026 if sp=='bz' else STUDIO_SEED+i))
            if sp=='bz' and name=='focus':
                print(i,notation(u.units),''.join(w['hanzi'] if w['pros'][-2]>.59 else '-' for w in u.units),flush=True)
        if sp!='bz':print(sp,i,flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(demo9,['bz','welt','ssb0005','ssb0073','sparkle']))
