"""Crossing clocks and acoustic parameters on development speech only."""
from exp8_arc import *
from exp5_diag import parallel,borrow,take,put
from exp5_track import fc
from exp6 import clip

def present(u):
    f=fc(u)
    c=u.control
    db=rms_db(c.log_env)
    ref=np.percentile(db,93)
    def fields(i,l,s,r):
        h=np.round(f[i]).astype(int)
        lev=np.percentile(db[l:r],85)-ref
        mx=np.argmax(db[l:r])
        part=int(10.*mx/(r-l))
        w=u.units[i]
        return (f"{w['hanzi']}{w['tone']}:{r-l}/{s-l}/{np.count_nonzero(~c.voiced[s:r])} "+
            f"{lev:+.0f}dB@{part} "+"".join(f'{t:3d}' for t in h))
    return [fields(i,*s) for i,s in enumerate(u.spans)]
def remap(u,ref,key):
    c=parallel(u,ref,clock=True)
    return replace(ref,control=c)
def targets(u,a):
    target=parallel(u,a,clock=False)
    back=parallel(u,a,clock=True)
    data={'uni':u,'real':a,'reet':replace(a,control=back)}
    for name,field in [('r','f'),('e','e'),('p','fl'),('s','s'),('gain','l')]:
        data['sub'+name]=replace(u,control=borrow(u.control,target,field))
        if field in ('f','fl','l','e','s'):data['fix'+name]=replace(a,control=borrow(back,a.control,field))
    return data
def demo():
    v=Voice();h,P,G,A=build_arcs(v)
    for i in [50,22,46,1,7,40,55,15]:
        uid,text=names()[i]
        a=real(uid)
        u=deliver(P,G,A,text,variations()['read'])
        if i in [50,22]:
            print(text)
            for x,y in zip(present(a),present(u)):print(x,'   ',y)
        if len(a.spans)!=len(u.spans):continue
        for tag,w in targets(u,a).items():
            save8(f'd_{tag}_{i}',clip(w.control,w),v)
        print('ok',i,flush=True)
if __name__=='__main__':demo()
