from exp5_motion import *
from exp5_track import fc
def inspect(v,h,g,m,i):
    key,txt=names()[i]
    a=real(key)
    b=m.generate(g,txt)
    d=m.generate(g,txt,tests()['plain'])
    z=generate(g,h,txt)
    if len(a.units)!=len(b.units):return
    print(txt)
    def dat(u):
        x=u.control
        v=x.voiced.copy()
        hz=x.f0_hz
        ref=np.median(hz[v])
        f0=12*np.log2(hz[v]/ref)
        p=np.interp(np.arange(len(v)),np.flatnonzero(v),f0)
        db=rms_db(x.log_env)
        q=db-np.percentile(db,92)
        points=fc(u)
        def num(y):return ''.join('%3d'%round(t) for t in y)
        A=[]
        for j,(w,(l,s,r)) in enumerate(zip(u.units,u.spans)):
            z=(num([r-l,s-l])+num([p[l]])+"|"+num(points[j])+":"+num([q[l:r].max(),q[s:r].mean(),r-s-v[s:r].sum()]))
            A.append(z)
        return A
    A,B,C,D=map(dat,(a,b,d,z))
    for i,w in enumerate(b.units):
        print(w['hanzi']+str(w['tone']),A[i],B[i],C[i],D[i])
if __name__=='__main__':
    v=Voice();h=Phrase(v);g=Graph(v);m=Motion(v,h)
    for i in [50,22]:inspect(v,h,g,m,i)
