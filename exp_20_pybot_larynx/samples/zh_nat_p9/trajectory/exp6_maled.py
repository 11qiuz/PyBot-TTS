from exp6_spect import *
def shift(u,k):
    c=u.control.copy()
    c.f0_hz*=k
    return c
if __name__=='__main__':
    v=Voice();b=Voice(ROOT/'male');e,m=voice(v,'welt')
    S=fragments(b,1863,25)
    n=single(b,1863,e,m)
    C=Color(S,e.frames,Mod())
    for i in [0,1,3]:
        u,hz=raw(b,i*36)
        print(i,hz,''.join(w['hanzi'] for w in u.units),flush=True)
        for name,x in [('native',u.control),('at94',shift(u,.94)),('at75',shift(u,.75)),('at65',shift(u,.65)),('at112',shift(u,1.12))]:
            render('man_'+name+'_'+str(i),x,n)
        u=replace(u,control=shift(u,238./hz))
        out=n.convert(u)
        for k,name in [(.75,'low'),(1.,'true')]:
            y=shift(u,hz*k/238.)
            X=C.apply(u,y,n,config=replace(C.c,ap=0.,gain=0.,detail=1.))
            render('man_'+name+'_'+str(i),X,n)
            z=X.copy()
            z.log_env[y.voiced]=shape(z.log_env[y.voiced])+DB*(rms_db(y.log_env[y.voiced])-rms_db(shape(z.log_env[y.voiced])))[:,None]
            a=n.voiced.axis
            fr=FREQ
            axis0=fr*.91
            t=interp(y.log_env[y.voiced],fr,n.voiced.axis)
            t+=DB*(rms_db(y.log_env[y.voiced])-rms_db(t))[:,None]
            z.log_env[y.voiced]=t
            render('man_'+name+'warp_'+str(i),z,n)
        y=out.copy()
        y.log_env[:]=u.control.log_env
        render('man_f0_'+str(i),y,n)
