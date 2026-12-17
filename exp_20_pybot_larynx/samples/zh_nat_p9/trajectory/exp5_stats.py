from exp5_style import *
from tools.naturalness.zh_p9_trajectory import _F_END,_ON_GROUP
from scipy.sparse import coo_matrix
from scipy.linalg import solve
from types import SimpleNamespace
from scipy.ndimage import median_filter

class ProsodyData:
    def __init__(self,tone,onset,final,hanzi,brk,start,end,pos,tail,punct):
        self.tone=tone.astype(int)
        self.onset=onset;self.final=final;self.hanzi=hanzi;self.punct=punct
        self.kind=np.array([kind(o) for o in onset])
        self.bg=brk.astype(int).clip(0,4)
        self.start=start;self.end=end
        self.pos=pos;self.tail=tail
        self.num=pos+tail+1
        self.phase=pos/np.maximum(1,pos+tail)
        self.q=(np.isin(punct,['？','?'])).astype(int)
        self.exclamation=np.isin(punct,['！','!']).astype(int)
        self.period=np.isin(punct,['。','.']).astype(int)
        self.strong=(self.bg>=2).astype(int)
        self.next=np.where(end,0,np.roll(self.tone,-1))
        self.prev=np.where(start,0,np.roll(self.tone,1))
        self.after_v=np.where(end,0,np.roll(self.kind,-1))
        self.before_v=np.where(start,0,np.roll(self.kind,1))
        self.x0=np.where(start,0,np.roll(self.prev,1))
        self.x4=np.where(end,0,np.roll(self.next,-1))
        self.before_brk=np.where(start,3,np.roll(np.minimum(3,self.bg),1))
        self.end_group=np.array([_F_END.get(s,s) for s in final])
        self.next_on=np.where(end,'#',np.roll(onset,-1))
        self.before_f=np.where(start,'#',np.roll(self.end_group,1))
        self.o_grp=np.array([_ON_GROUP.get(s,5) for s in onset])
        self.weak=np.isin(hanzi,list('的得地个着是在呢啊吗么了就都可没他她我你们和与而于也再还不让吧'))|(self.tone==5)
        self.rel=np.minimum(pos,4)*5+np.minimum(tail,4)
        last=np.minimum(np.arange(len(tone))+tail,len(tone)-1)
        self.clause=np.where(self.q[last],1,np.where(self.exclamation[last],2,np.where(self.period[last],3,0)))
    @classmethod
    def learned(cls,h):
        a=h.t
        return cls(h.tone,a['onset'],a['final'],a['hanzi'],h.breaks,h.start,h.end,h.pos,h.tail,a['punct'])
    @classmethod
    def phrase(cls,words):
        a=lambda f:np.asarray([w[f] for w in words])
        p=np.arange(len(words))
        q=p[::-1]
        return cls(a('tone'),a('onset'),a('final'),a('hanzi'),a('prosodic_break'),p==0,q==0,p,q,a('punct_after'))
    def terms(self):
        t=self.tone
        # Each row is an explicit category or interaction in a least-squares
        # model. No neural network, recognizer, or synthesis-time fitting.
        yield 'tone',t,5.
        yield 'after',self.next,3.
        yield 'before',self.prev,3.
        yield 'tone pairs left',self.prev*10+t,2.
        yield 'tone pairs right',t*10+self.next,2.
        yield 'three',self.prev*100+t*10+self.next,.91
        yield 'next two',self.next*10+self.x4,.91
        yield 'past two',self.x0*10+self.prev,.91
        yield 'adj close',t*100+self.next*10+self.after_v,1.16
        yield 'adj start',self.prev*100+t*10+self.kind,1.16
        yield 'syllable',self.rel,1.3
        yield 'phrase length',np.minimum(18,self.num),1.
        yield 'mood',self.clause,2.
        yield 'terminal tone',self.clause*100+t*10+np.minimum(self.tail,3),.75
        yield 'position',np.rint(self.phase*6).astype(int),1.
        yield 'position by tone',np.rint(self.phase*6).astype(int)*10+t,1.
        yield 'weak',self.weak.astype(int)*10+t,1.1
        yield 'before',self.before_brk+t*10,1.25
        yield 'after',self.bg+t*10,1.45
        yield 'break',self.bg+self.before_brk*10,1.7
        yield 'tones left break',self.prev*100+t*10+self.before_brk,.94
        yield 'tones right break',self.bg*100+t*10+self.next,.94
        yield 'onset groups',self.o_grp*10+t,1.23
        yield 'next onset groups',self.after_v*10+t,1.07
        yield 'onset',self.onset,2.
        yield 'final',self.final,2.
        yield 'preceding final',self.before_f,1.
        yield 'following onset',self.next_on,1.
        yield 'final group',self.end_group,1.
        yield 'final x height',np.char.add(self.end_group,t.astype('U1')),.75
        yield 'rime x terminal',np.char.add(self.final,self.end.astype(int).astype('U1')),1.07
        yield 'final x kind',np.char.add(self.final,self.kind.astype('U1')),.82
        yield 'onset x boundary',np.char.add(self.onset,self.start.astype(int).astype('U1')),1.1
        yield 'final x onset',np.char.add(self.end_group,np.char.add('-',self.next_on)),.85

class Estimate:
    def __init__(self,V,h):
        index=ProsodyData.learned(h)
        self.train=index
        values,weight=self.targets(h)
        self.keys=[]
        shape0=len(h.t)
        path=AREA/'pitch_model.npz'
        # Fit once on TRAIN. Cache schema is local to this development pilot.
        if path.exists():
            with np.load(path,allow_pickle=False) as info:
                self.weights=info['weights'];self.pred=info['pred']
                for j,_ in enumerate(index.terms()):self.keys.append(info[f'a{j}'].tolist())
        else:
            data=[];indices=[];columns=[];begin=0
            for name,val,w in index.terms():
                ix,key=np.unique(val,return_inverse=True)
                self.keys.append(ix.tolist())
                data.append(np.full(shape0,w))
                indices.append(np.arange(shape0))
                columns.append(key+begin)
                begin+=len(ix)
            mat=coo_matrix((np.concatenate(data),(np.concatenate(indices),np.concatenate(columns))),shape=(shape0,begin)).tocsr()
            del data,indices,columns
            wr=mat.multiply(weight[:,None])
            xx=(mat.T@wr).toarray()
            print('fit',mat.shape,flush=True)
            rhs=wr.T@values
            self.weights=solve(xx+np.eye(begin)*92.,rhs,assume_a='pos')
            self.pred=mat@self.weights
            np.savez(path,weights=self.weights,pred=self.pred,**{f'a{i}':v for i,v in enumerate(self.keys)})
        self.table=[]
        offset=0
        for keys in self.keys:
            self.table.append({k:offset+j for j,k in enumerate(keys)})
            offset+=len(keys)
        self.values=values
        self.resid=values-self.pred
        self.mean=self.pred[:,:16].mean(1)
        self.accent=gf(self.resid[:,:16].mean(1),.58)
    def targets(self,h):
        # Joint trajectory of pitch, relative volume, aperiodicity & tempo.
        f=h.pitch
        effort=h.effort-np.mean(h.effort,axis=1,keepdims=True)
        v=np.column_stack([f,effort.clip(-15.,8.),h.air,h.t['db'],np.log(h.measures),np.log(1.+h.t['split'])])
        weight=np.exp(-np.minimum(h.bad*.75,4.5))
        return v,weight
    def apply(self,x):
        out=np.zeros((len(x.tone),self.weights.shape[1]))
        for (name,val,w),lookup in zip(x.terms(),self.table):
            for j,k in enumerate(val):
                ix=lookup.get(k)
                if ix is not None:out[j]+=w*self.weights[ix]
        return out
def summary():
    v=Voice();h=Phrase(v);d=Estimate(v,h)
    for ix in [22,50,46,40]:
        txt=names()[ix][1];a=plan(txt)
        X=ProsodyData.phrase(a)
        y=d.apply(X)
        print(txt,np.round(y[:,[3,8,13,48]],1),np.round(np.exp(y[:,49])).astype(int))
if __name__=='__main__':summary()
