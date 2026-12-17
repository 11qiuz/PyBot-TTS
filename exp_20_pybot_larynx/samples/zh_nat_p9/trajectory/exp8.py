"""Text phrase parsing for the isolated Clone experiments."""
from exp5_motion import *
from exp5 import _neighbors,_F_END,_DEFAULT
from exp6_mixed import MixGraph,mixed,methods,Mix
from exp5_clone import voice,adjust,suite
from tools.naturalness.zh_p9_trajectory_eval import _write_pcm24
from scipy.sparse import csr_matrix
from scipy.special import logsumexp
from scipy.optimize import minimize
from collections import Counter
from pathlib import Path
import hashlib,math
AREA8=ROOT/'explore8'
AREA8.mkdir(exist_ok=True)
def wav8(label,y):_write_pcm24(AREA8/(label+'.wav'),y)
def save8(label,c,m,seed=2026):
    y=synthesize_larynx_v2(c,seed=seed,coherent_phasor=m.phasor,coh_mix=.73,uv_level_boost_db=.35)
    wav8(label,y)
def text8(i):
    return names()[i][1] if i<100 else textset()[i-100]
def train_groups(t):
    """Use complete TRAIN runs only, with a fresh context after punctuation."""
    gap=(np.diff(t['uid'])!=0)|(np.diff(t['syllable'])!=1)
    cut=np.r_[0,np.flatnonzero(gap|(t['punct'][:-1]!=''))+1,len(t)]
    for a,b in zip(cut[:-1],cut[1:]):
        if b-a<2:continue
        if not (t['initial'][a] or (a and t['punct'][a-1])):continue
        if not (t['last'][b-1] or t['punct'][b-1]):continue
        yield t[a:b]
def parse(words):
    a=0
    for j,w in enumerate(words):
        if w['punct_after'] or j+1==len(words):
            yield words[a:j+1]
            a=j+1
def labels(q):
    y=np.minimum(3,q['break'].astype(int))
    return np.where(y==3,4,y+(y==2)*(q['pause']>=35)).tolist()
CLASSES=["的得地","是有在","也就都才很更比最还又再却只却常正已经刚总真先曾要想需应该能会可愿","这那每其什哪怎谁多几某各另",
           "了着过","不没别无未非未","把给被使让将同对向以到按从与于如为在和但而跟或并及且因所以", "啊吧呀呢吗喔哦哇啦嗯嘛耶哈呵哎呗",
           "们他她它我你您咱俺大家自", "千万百亿零一二三四五六七八九十两半几〇", "个件层位家台只名岁号届种秒年天万人次张点日月时元块米匹辆本条分钟", "上下来去里外边后前中旁左右东西南北到出进开内", "第老小大较",
           "说看听见问去要爱让做走叫想该会能告诉笑买"]
CLASS={ch:str(i) for i,c in reversed(list(enumerate(CLASSES))) for ch in c}
def family(ch):return CLASS.get(ch,ch if ch in '^$' else 'N')
def history(w,g,b,prev):
    return (('l',min(w,6),1.3),('g',min(g,14),1.2),('b',min(b,16),1.15),
      ('lw',min(w,5)*20+min(g,10),.65),('lg',min(g,10)*20+min(b,14),.58),('p',prev,.75))
def next_state(state,y):
    w,g,b,_=state
    return (min(7,w+1) if y==0 else 1,min(15,g+1) if y<=1 else 1,min(17,b+1) if y<=2 else 1,y)
START=(1,1,1,4)
def observations(ch,o,tone):
    n=len(ch)
    s='^^^'+ch+'$$$'
    q=['^']*3+list(map(family,ch))+['$']*3
    for k in range(n-1):
        i=k+3
        a,b,c,d,e,f=s[i-2:i+4]
        A,B,C,D,E,F=q[i-2:i+4]
        L=min(k,11);R=min(n-2-k,11)
        group=kind(o[k+1])
        x=[('always','',1.7),('position',min(14,n),.7),('zone',int((k+1.)*7/n),.91),
           ('edge',str(min(L,6))+'-'+str(min(R,6)),1.0),('lpos',L,1.),('rpos',R,1.),
           ('pron',str(tone[k])+str(tone[k+1]),.56),('head',o[k+1],.55),('group',group,.65),
           ('c',c,1.78),('d',d,1.78),('b',b,.57),('e',e,.57),('a',a,.24),('f',f,.24),
           ('cd',c+d,1.5),('bc',b+c,.96),('de',d+e,.96),
           ('cx',c+'_'+D,.73),('xd',C+'_'+d,.73),
           ('ce',c+e,.52),('bd',b+d,.52),
           ('bcd',b+c+d,.83),('cde',c+d+e,.83),('cd2',a+b+c,.67),('de2',d+e+f,.67),
           ('C',C,1.),('D',D,1.),('B',B,.76),('E',E,.76),
           ('CD',C+'-'+D,1.2),('BC',B+'-'+C,.91),('DE',D+'-'+E,.91),
           ('BCD',B+'-'+C+'-'+D,.72),('CDE',C+'-'+D+'-'+E,.72),
           ('same',int(c==d)+2*(b==c)+4*(d==e),1.3),
           ('positionC',C+'-'+str(min(R,4)),.72),('positionD',D+'-'+str(min(L,4)),.77)]
        yield x
def data(q):
    return ''.join(q['hanzi'].tolist()),q['onset'].tolist(),q['tone'].tolist()
def text_data(group):
    return ''.join(w['hanzi'] for w in group),[w['onset'] for w in group],[w['tone'] for w in group]

class Parser:
    def __init__(self,v,limit=620,penalty=3.3):
        x=v.tokens
        ids=np.unique(x['uid'])
        self.hash=v.meta['split_sha256']
        self.p=AREA8/f'grammar_b_{self.hash[:8]}_{limit}.npz'
        if limit:
            train=~np.isin(x['uid'],ids[-limit:])
        else:train=np.ones(len(x),bool)
        self.test=x[~train]
        if not self.p.exists():
            self.train(x[train],penalty)
        with np.load(self.p,allow_pickle=False) as d:
            self.table=dict(zip(d['keys'].tolist(),d['val']))
        self.hist={}
    def train(self,t,penalty):
        # Conditional multinomial log-linear model. Each dimension is a
        # named n-gram, position, or length conditioned on the last break.
        a=[];b=[];R=[];keys={}
        Y=[];ind=[0]
        for group in train_groups(t):
            w=START
            y=labels(group)
            for feats,label in zip(observations(*data(group)),y):
                for field,key,weight in [*feats,*history(*w)]:
                    uid=field+'='+str(key)
                    j=keys.setdefault(uid,len(keys))
                    a.append(j);b.append(weight)
                Y.append(label);ind.append(len(a))
                w=next_state(w,label)
        print('parser',len(keys),len(Y),len(a),flush=True)
        M=csr_matrix((b,a,ind),shape=(len(Y),len(keys)),dtype=float)
        del a,b,ind
        names=np.array(list(keys))
        del keys
        kept=np.bincount(M.indices,minlength=M.shape[1])>=2
        M=M[:,kept]
        names=names[kept]
        penalty0=penalty
        T=np.eye(5)[Y]
        scale=1./np.sqrt(.13*np.asarray(M.multiply(M).sum(0)).ravel()+penalty0)
        reg=penalty0*scale**2
        X=M.multiply(scale).tocsr()
        del M
        # Compare to class zero. Penalized maximum likelihood.
        V=np.zeros((X.shape[1],4))
        def score(z):
            w=z.reshape(-1,4)
            logit=X@w
            prob=np.exp(logit.clip(-300.,300.))
            Z=(prob.sum(1,keepdims=True)+1.)
            val=np.log(Z).sum()-np.sum(logit*T[:,1:])+.5*(reg[:,None]*w**2).sum()
            grad=(X.T@(prob/Z-T[:,1:]))+reg[:,None]*w
            return val,grad.ravel()
        res=minimize(score,V.ravel(),method='L-BFGS-B',jac=True,options=dict(maxiter=100,ftol=1.e-8,maxcor=15))
        print('parser',X.shape,res.message,res.nit,res.fun,flush=True)
        val=scale[:,None]*res.x.reshape(-1,4)
        np.savez(self.p,keys=names,val=val)
    def weigh(self,feats):
        w=np.zeros(4)
        for f,k,weight in feats:
            z=self.table.get(f+'='+str(k))
            if z is not None:w+=weight*z
        return w
    def apply(self,data,offset=(0,0,0,.23,.48),beam=52):
        seq={START:(0.,())}
        for ft in observations(*data):
            new={}
            w=self.weigh(ft)
            keys=list(seq.keys())
            for st in keys:
                if st not in self.hist:self.hist[st]=self.weigh(history(*st))
            q=np.zeros((len(keys),5));q[:,1:]=np.stack([self.hist[st] for st in keys])+w
            post=q+np.asarray(offset)
            post-=np.log(np.exp(post).sum(1))[:,None]
            for j,st in enumerate(keys):
                score,old=seq[st]
                for y,x in enumerate(post[j]):
                    sig=next_state(st,y)
                    if sig not in new or new[sig][0]<score+x:new[sig]=(score+x,old+(y,))
            if len(new)>beam:new=dict(sorted(new.items(),key=lambda kv:-kv[1][0])[:beam])
            seq=new
        return np.array(max(seq.values())[1],int)
    def parse(self,words,offset=(0,0,0,.23,.48),strength=1.):
        for group in parse(words):
            output=self.apply(text_data(group),offset=offset)
            for y,w in zip(output,group):
                w['prosodic_break']=min(2,int(y)) if y<4 else 3
                w['pause_after_ms']=0. if y<3 else strength*(58. if y==3 else 123.)
            last=group[-1]
            if last['punct_after'] in ('、','，',','):
                last['prosodic_break']=2 if last['punct_after']=='、' else 3
                last['pause_after_ms']=(102. if last['punct_after']=='、' else 183.)
            elif last['punct_after'] in ('；',';',':','：'):
                last['prosodic_break']=3
                last['pause_after_ms']=235.
            elif last is not words[-1]:last['pause_after_ms']=292.
            start=0
            for j,w in enumerate(group):
                if w['prosodic_break']==0 and j+1<len(group):continue
                for i,z in enumerate(group[start:j+1]):
                    z['word_len']=j+1-start
                    z['pos_in_word']=i
                    z['is_word_final']=i+start==j
                start=j+1
        return words
def show(u):
    return ''.join(w['hanzi']+('+' if w['pause_after_ms']>=35 and not w['punct_after'] else
              w['punct_after'] or '|/ '[(w['prosodic_break']+1)%3]) for w in u)
def inspect(P):
    pairs=[]
    for g in train_groups(P.test):
        gold=labels(g)[:-1]
        pred=P.apply(data(g))
        pairs.extend(zip(gold,pred))
    if pairs:
        A=np.array(pairs)
        print('truth / guessed');print(np.bincount(A[:,0]*5+A[:,1],minlength=25).reshape(5,5))
        for sig in (1,2,3):
            tp=np.sum(np.all(A>=sig,axis=1));nt=np.sum(A[:,0]>=sig);npred=np.sum(A[:,1]>=sig)
            print(sig,tp,nt,npred,round(tp*2/(nt+npred),4))
    for i in [50,22,46,40,1,15,100,104,107,108,113,126,127,128,129,130,131,132,134]:
        text=text8(i)
        u=repair(plan(text))
        def reprs(a):
            return ''.join(w['hanzi']+('+' if w['pause_after_ms']>=35 and not w['punct_after'] else
              w['punct_after'] or {0:'',1:' ',2:'/',3:'+',4:'.'}[w['prosodic_break']]) for w in a)
        print(i,reprs(u),'=',reprs(P.parse(u)))
if __name__=='__main__':
    P=Parser(Voice(),limit=int(sys.argv[1]) if len(sys.argv)>1 else 620)
    inspect(P)
