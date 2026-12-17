from exp5_diag import *
from exp5 import _DEFAULT
def fc(u):
    c=u.control
    v=c.voiced
    hz=c.f0_hz
    base=np.median(hz[v])
    st=12*np.log2(hz[v]/base)
    x=np.interp(np.arange(len(v)),np.flatnonzero(v),st)
    result=[]
    for w,(l,s,r) in zip(u.units,u.spans):
        idx=np.flatnonzero(v[s:r])+s
        if len(idx)<3:idx=np.arange(s,r)
        length=len(idx)
        points=[np.mean(x[idx[max(0,round(q*length)-2):min(length,round(q*length)+2)]]) for q in (.08,.35,.64,.91)]
        result.append(points)
    return np.array(result)
def summary(v,g,sent):
    key,t=names()[sent]
    a=real(key)
    b=build(g,t,trials()['dp'])
    d=controls(v,t,_DEFAULT)
    print(t,'real',' '.join(str(x['tone']) for x in a.units))
    print('pred  target         stages  pre12    post   src   pitch1 pitch2')
    x,y,z=map(fc,(a,b,d))
    def st(p):return ','.join(str(int(round(i))) for i in p)
    for i,(w,k) in enumerate(zip(b.units,b.joins)):
        ta,tb=v.tokens[k.head],v.tokens[k.tail]
        print(w['hanzi']+str(w['tone'])+'[%s]'%w['pinyin'],st(w['f0_3pt_st']),st(x[i]) if i<len(x) else 'NA',st(z[i]),st(y[i]),str(ta['tone'])+str(tb['tone']),st(ta['pitch']),st(tb['pitch']))
if __name__=='__main__':
    v=Voice();g=Graph(v)
    for sent in [50,22,46,54]:summary(v,g,sent)
