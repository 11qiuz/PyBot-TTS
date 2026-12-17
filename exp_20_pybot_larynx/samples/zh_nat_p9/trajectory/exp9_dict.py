"""Phrase lexicon features for the train-only grammar."""
from exp9 import *
from functools import lru_cache
from exp_v10_g2p_and_align import g2p_audit_and_fix as lexsrc

@lru_cache(maxsize=1)
def dictionary():
    path=lexsrc.LEXICON_DIR/'large_pinyin.txt'
    with path.open('r',encoding='utf-8') as f:
        return {w for row in f if not row.startswith('#') and 1<len(w:=row.split(':',1)[0])<7}

def lexical_cues(text):
    store=dictionary()
    n=len(text)
    st=[0]*n;en=[0]*n
    cross=[0]*n;count=[0]*n
    pos=[0]*n
    for i in range(n):
        for j in range(i+2,min(n+1,i+7)):
            if text[i:j] not in store:continue
            length=j-i
            st[i]=max(st[i],length)
            en[j-1]=max(en[j-1],length)
            for k in range(i,j-1):
                count[k]+=1
                if length>cross[k]:
                    cross[k]=length
                    pos[k]=k-i+1
    def cap(x):return min(4,x)
    for i in range(n-1):
        x=cap(cross[i]);u=cap(st[i]);v=cap(en[i+1])
        a=cap(en[i]);b=cap(st[i+1]);r=min(3,count[i])
        prev=cap(cross[i-1]) if i else -1
        nxt=cap(cross[i+1])
        L=family(text[i]);R=family(text[i+1])
        bracket=max(a,b);well=min(a,b)
        yield [('span',x,2.),('begin',u,1.13),('finish',v,1.13),('stop',a,1.6),('next_start',b,1.6),
          ('together',r,1.),('distance',10*x+min(4,pos[i]),1.21),('both',100*a+10*x+b,1.18),
          ('big',10*bracket+x,1.27),('adj',10*well+x,.87),('links',10*prev+x,1.),('back',10*nxt+x,1.),
          ('inside',100*u+10*x+v,.91),('part',100*prev+10*x+nxt,.75),
          ('type_l',str(x)+'_'+L,.84),('type_r',str(x)+'_'+R,.84),
          ('start_l',str(b)+'_'+L,.84),('end_r',str(a)+'_'+R,.84),
          ('inside_l',str(x)+'_'+text[i],.64),('inside_r',str(x)+'_'+text[i+1],.64),
          ('after_l',str(b)+'_'+text[i],.59),('before_r',str(a)+'_'+text[i+1],.59)]
def dictionary_observations(ch,o,tone):
    for a,b in zip(observations(ch,o,tone),lexical_cues(ch)):yield a+b

class Training:
    def teach(self,v,limit=620,penalty=3.3):
        x=v.tokens
        ids=np.unique(x['uid'])
        self.hash=v.meta['split_sha256']
        self.p=AREA9/f'grammar_lx1_{self.hash[:8]}_{limit}.npz'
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
            for feats,label in zip(dictionary_observations(*data(group)),y):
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

class Grammar(Training,Scan):
    def __init__(self,v,limit=0,penalty=3.3):
        self.teach(v,limit,penalty)
        t=v.tokens;ids=np.unique(t['uid'])
        self.hints=corpus_level(t[t['uid']<ids[-limit]] if limit else t)
    def evidence(self,words):
        seq=[self.weigh(ft) for ft in dictionary_observations(*text_data(words))]
        return np.column_stack([np.zeros(len(seq)),seq]) if seq else np.zeros((0,5))
def correct(w):
    if not w['pause_after_ms']>=35:
        return min(w['prosodic_break'],2)
    return 3 if w['prosodic_break']<3 else 4
def score9(p):
    S=[]
    for i,(uid,txt) in enumerate(names()):
        ref=real(uid)
        words=plan(txt)
        if target_chars(ref.units)!=target_chars(words):continue
        truth=[correct(w) for w in ref.units]
        indices=[j for j,w in enumerate(words[:-1]) if not w['punct_after']]
        entries=[truth,[correct(w) for w in words]]
        for cfg in [ParseCfg(short=.47,long=.34),ParseCfg(short=1.,long=.65),ParseCfg(lexical=.33,short=.77,long=.62),ParseCfg(lexical=.0,short=.91,long=.42)]:
            pred=p.plan(plan(txt),cfg)
            entries.append([correct(w) for w in pred])
        S.extend(np.asarray(entries).T[indices])
    a=np.array(S)
    for j in [1,2,3]:
        print(j,'actual',(a[:,0]>=j).sum(),[(int((a[:,i]>=j).sum()),int(((a[:,i]>=j)&(a[:,0]>=j)).sum())) for i in range(1,a.shape[1])])
    for i in [50,22,1,15,46,40,104,107,110,113,123,124,126,129,134]:
        txt=text8(i)
        print(i,notation(p.plan(plan(txt),ParseCfg(lexical=.33,short=.77,long=.62))))
if __name__=='__main__':
    g=Grammar(Voice())
    score9(g)
