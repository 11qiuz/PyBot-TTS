"""Independent TRAIN-only boundary study and speaker-agnostic lexical clauses."""
from exp8 import *
from tools.naturalness.zh_p9_trajectory import _reading
from exp_v5_arch.crossling_frontend import pinyin_to_ipa
from exp_20_pybot_larynx.acoustics.knowledge import normalize_of

def consecutive(t):
    pos=(t['uid'][:-1]==t['uid'][1:]) & ((t['syllable'][:-1]+1)==t['syllable'][1:]) & (t['punct'][:-1]=='')
    return np.flatnonzero(pos)
def logit(y,n):
    p=(y+1.2)/(n+2.4)
    return np.log(p/(1.-p))
def corpus_level(t):
    ix=consecutive(t)
    left=t['hanzi'][ix];r=t['hanzi'][ix+1]
    wl=Counter(left.tolist());wr=Counter(r.tolist())
    pairs=Counter(zip(left.tolist(),r.tolist()))
    joined=Counter((a,b) for a,b,y in zip(left.tolist(),r.tolist(),t['break'][ix]) if y==0)
    out={}
    for (a,b),n in pairs.items():
        yes=joined[(a,b)]
        if n<2:continue
        pmi=n/np.sqrt(wl[a]*wr[b])
        confidence=logit(yes,n)
        out[a+b]=(confidence,pmi,n)
    return out

def lexical(words):
    """Only readings with an explicit local dependency."""
    for group in parse(words):
        sequence=target_chars(group)
        for i,w in enumerate(group):
            a,b=sequence[:i],sequence[i+1:]
            ch=w['hanzi']
            tone=None
            if ch=='得' and a.endswith(tuple('说睡起醒走开跑想干考写画做看打变急累忙冻疼吓长演听感玩过记用跳唱穿学吃忙站笑来冷热走活抱摔病飞开讲洗吵压受躲猜拍放等滚')):
                if b.startswith(('很','太','更','像','这么','那么','不','多','最','清','比','可','好','够','真','特别','快','慢','要','有点','见','着','准','晚','早','住','起','过','下','进','了','开','出','上','懂','到','及','慌','完','顺','远','仔细','漂亮','一','轻','挺')):
                    tone=5
            if ch=='气' and a.endswith(('运','力','脾','客','福','名','义','小','神')):tone=5
            if ch=='拾' and a.endswith('收'):tone=5
            if ch=='诉' and a.endswith('告') and not b.startswith(('讼','求','人','状','权','请求')):tone=5
            if ch=='个' and a.endswith(('那','这','有','一','哪','每','来','半','下','上')) and not b.startswith(('人','性','体','头','别','子')):tone=5
            if ch=='个' and a.endswith(('一','那','这','每','几')) and b.startswith('人') and not b.startswith(('人信息','人隐私','人简历')):tone=5
            if ch=='上' and a.endswith(('晚','早')) and not b.startswith(('班','学','课','车','市','涨','线','午')):tone=5
            if ch=='女' and a.endswith('闺'):tone=5
            if ch=='中' and (a.endswith(('没','猜','射','命','击','认','选','看','押','挑','抽','答')) and b.startswith(('了','的','过','没','吗','啦','啊','呀','招','意','奖','你','他','她','彩'))) :tone=4
            if ch=='中' and (('彩票' in a[-8:] and b.startswith(('过','奖','了'))) or b.startswith(('奖','签','招','选','计','毒','暑','风后'))):tone=4
            if ch=='一' and i>0 and b and a[-1]==b[0] and a[-1] in '看想试说做听聊问等走查算找放尝读瞧笑猜讲转画认跑比扫一扫':tone=5
            if ch=='不' and i>0 and b and a[-1]==b[0] and a[-1] in '是不是要对想会能好行可去看听说吃来忙认买':tone=5
            if ch=='倒' and b.startswith(('是','也','好','不','还','真','想','要','挺')) and not a.endswith(('滑','摔','跌','躺','病')):tone=4
            if ch=='地' and a.endswith(('慢','快','悄','轻','好','紧','猛','真','声','心','然','静','劲','意','清楚','认真','仔细','温柔')) and b and not b.startswith(('方','点','面','球','区','板','图','铁','上','下','址','带','势','震')):tone=5
            if not tone:continue
            syllable=w['pinyin'][:-1]+str(tone)
            if ch in '得地' and tone==5:syllable='de5'
            onset,final,lex,ipa=pinyin_to_ipa(syllable)
            onset,final=normalize_of(onset,final)
            w.update(tone=tone,lexical_tone=tone,pinyin=syllable,onset=onset,final=final,is_func_word=tone==5,ipa_phones=ipa,stress_or_tone='T'+str(tone),ipa=' '.join(ipa)+' T'+str(tone))
        # Fix inherited sandhi only for a consecutive third-tone sequence.
        for j,w in enumerate(group):
            if w['tone']==3 and j+1<len(group) and group[j+1]['tone']==3:
                w.update(tone=2,pinyin=w['pinyin'][:-1]+'2')
    return words

@dataclass(frozen=True)
class ParseCfg:
    word:float=.0
    foot:float=.0
    short:float=.63
    long:float=.14
    lexical:float=1.
    pause:float=1.
    minlen:int=2
    guard:float=.0
    elastic:float=.0

class Scan(Parser):
    def __init__(self,v,limit=620,penalty=3.3):
        super().__init__(v,limit,penalty)
        t=v.tokens;ids=np.unique(t['uid'])
        self.hints=corpus_level(t[t['uid']<ids[-limit]] if limit else t)
        self.cache={}
    def evidence(self,words):
        text=target_chars(words)
        if text in self.cache:return self.cache[text].copy()
        N=len(text)
        scores=np.array([self.weigh(ft) for ft in observations(*text_data(words))])
        out=np.column_stack([np.zeros(len(scores)),scores]) if len(scores) else np.zeros((0,5))
        self.cache[text]=out
        return out.copy()
    def hints_for(self,words):
        s=target_chars(words);H=np.zeros(len(s)-1)
        for j,(a,b) in enumerate(zip(s,s[1:])):
            pair=a+b
            z,pmi,n=self.hints.get(pair,(0.,0.,0))
            if pmi>.055 and z>.96:
                H[j]-=min(2.3,(.54*z+.84)*pmi**.27)
            if pmi>.08 and n>=2:
                H[j]-=.32
            if z<-.95 and n>=5:H[j]+=.45
            if (a in '得的地儿着过吗呢了嘛呀吧' and j and b not in '的地吗了吗呢啊嘛呀'):
                H[j]+=.19
            if (b in '的得着呢吗了呀嘛吧' and a not in '了的地呢吧') or (a==b and a not in '人人年天天每谁家处'):
                H[j]-=.85
            if (b=='地' and words[j+1]['tone']==5):H[j]-=1.65
            if a in '每这那哪一个半' and b in '些个本张辆' and a!=b:H[j]-=.75
            if words[j].get('word_len',1)>1 and not words[j].get('is_word_final'):
                H[j]-=.45
            if a in '慢轻悄' and b=='地':H[j]-=1.5
        return H
    def apply_words(self,words,c,beam=45):
        if len(words)<2:return []
        scores=self.evidence(words)
        H=self.hints_for(words)
        scores[:,1:]+=c.lexical*H[:,None]
        scores[:,1:]+=np.asarray([c.word,c.foot,c.short,c.long])
        n=len(words)
        paths={START:(0.,())}
        for i,w in enumerate(scores):
            states=list(paths)
            for s in states:
                if s not in self.hist:self.hist[s]=self.weigh(history(*s))
            P=np.tile(w,(len(states),1))
            P[:,1:]+=np.array([self.hist[s] for s in states])
            # Preserve lexical clitics and keep 1-syllable commands intact.
            if min(i+1,n-i-1)<c.minlen:P[:,3:]-=3.1
            if words[i+1]['tone']==5:P[:,2:]-=1.55
            if H[i]<-.6:P[:,2:]-=c.guard*abs(H[i])
            if c.elastic:
                for j,s in enumerate(states):
                    P[j,2:]+=c.elastic*np.clip((s[1]-5)*.24,-.44,1.)
            P-=logsumexp(P,axis=1)[:,None]
            result={}
            for k,st in enumerate(states):
                val,head=paths[st]
                for y,z in enumerate(P[k]):
                    a=next_state(st,y)
                    if a not in result or result[a][0]<val+z:result[a]=(val+z,head+(y,))
            paths=dict(sorted(result.items(),key=lambda kv:-kv[1][0])[:beam])
        return max(paths.values())[1]
    def plan(self,words,c=ParseCfg()):
        words=lexical(words)
        for group in parse(words):
            y=self.apply_words(group,c)
            for i,(k,w) in enumerate(zip(y,group)):
                w['prosodic_break']=[0,1,2,2,3][k]
                w['pause_after_ms']=0. if k<=2 else (59. if k==3 else 130.)*c.pause
            w=group[-1]
            p=w['punct_after']
            if p:
                if p in '、':w.update(pause_after_ms=91.,prosodic_break=2)
                elif p in '，,':w.update(pause_after_ms=172.,prosodic_break=3)
                elif p in '；：;:':w.update(pause_after_ms=220.,prosodic_break=3)
                elif w is not words[-1]:w['pause_after_ms']=277.
            a=0
            for i,w in enumerate(group):
                if w['prosodic_break']==0 and i+1<len(group):continue
                for j,z in enumerate(group[a:i+1]):
                    z.update(word_len=i+1-a,pos_in_word=j,is_word_final=a+j==i)
                a=i+1
        return words
def notation(words):
    return ''.join(w['hanzi']+(w['punct_after'] or ('+' if w['pause_after_ms']>=35 else {0:'',1:' ',2:'/',3:'§',4:'.'}[w['prosodic_break']])) for w in words)
def investigate(p):
    for i in [50,22,46,40,1,15,100,104,107,108,113,126,127,128,129,130,131,132,134]:
        print(i,notation(p.plan(plan(text8(i)))))
if __name__=='__main__':
    v=Voice();p=Scan(v,limit=0)
    investigate(p)
