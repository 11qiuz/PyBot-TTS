"""Matched DEV60 signal substitutions, never part of text synthesis."""
from exp5_join import *
from exp5 import _DEFAULT
from tools.naturalness.zh_p9_trajectory_bank import read_bznsyp_wav_24k, AUDIO

def take(c,ix):
    env=c.log_env[ix]
    return np.column_stack([c.f0_hz[ix],rms_db(env),c.bap[ix],shape(env)])
def put(c,ix,x,uv):
    f=x[:,0]
    c.voiced[ix]=uv
    c.f0_hz[ix]=np.where(uv,f,0.)
    c.log_env[ix]=x[:,8:]+DB*(x[:,1]-rms_db(x[:,8:]))[:,None]
    c.bap[ix]=x[:,2:8]
def parallel(u,ref,*,clock=True):
    parent,donor=(ref,u) if clock else (u,ref)
    base=parent.control.copy()
    base.f0_hz[:]=0.
    base.voiced[:]=False
    base.bap[:]=1.
    base.log_env[:]=-12.
    assert len(parent.spans)==len(donor.spans)
    for (l,s,r),(a,h,b) in zip(parent.spans,donor.spans):
        for ll,rr,aa,bb in [(l,s,a,h),(s,r,h,b)] if l<s and a<h else [(l,r,a,b)]:
            if not ll<rr:continue
            x=take(donor.control,slice(aa,bb))
            moved=stretch(x,np.linspace(0.,len(x)-1,rr-ll))
            put(base,slice(ll,rr),moved,moved[:,0]>50.)
    return base

def borrow(x,y,mode):
    # Synthetic stream on the same time grid. Copy selected diagnostics
    # only in this file, never in a deployable text-only renderer.
    c=x.copy()
    vv=np.flatnonzero(y.voiced)
    st=np.interp(np.arange(len(y.voiced)),vv,np.log(y.f0_hz[vv]))
    db=rms_db(c.log_env)
    if 'f' in mode:
        c.f0_hz[c.voiced]=np.exp(st[c.voiced])
    if 's' in mode:
        c.voiced[:]=y.voiced;c.f0_hz[:]=y.f0_hz;c.bap[:]=y.bap
    if 'e' in mode:
        c.log_env[:]=y.log_env
    if 'l' in mode:
        c.log_env[:]+=DB*np.clip(rms_db(y.log_env)-db,-25.,16.)[:,None]
    return c

def sample(v,g,k):
    uid,t=names()[k]
    parent=real(uid)
    original=read_bznsyp_wav_24k(AUDIO/(uid+'.wav'))
    wav(f'real_{k}',original)
    c=parent.control
    begin=max(0,parent.spans[0][0]-8);end=min(len(c.voiced),parent.spans[-1][2]+13)
    def saveu(tag,b):
        y=synthesize_larynx_v2(b,seed=2026,coherent_phasor=v.phasor,coh_mix=.73,uv_level_boost_db=.35)
        wav(f'{tag}_{k}',y[begin*120:end*120])
    saveu('c0',c)
    a=build(g,t,trials()['dp'])
    b=controls(v,t,_DEFAULT)
    emit(f'graph_{k}',a,v)
    emit(f'prev_{k}',b,v)
    if len(a.spans)!=len(parent.spans):
        print('misalignment',k);return
    n=parallel(a,parent)
    o=parallel(b,parent)
    saveu('sync',n)
    saveu('oldsync',o)
    for mode in ('f','s','fl','sl','e'):
        saveu('o'+mode,borrow(n,c,mode))
    saveu('oldofs',borrow(o,c,'s'))
    p=parallel(a,parent,clock=False)
    for mode in ('f','e','s','sl'):
        emit(f'g{mode}_{k}',replace(a,control=borrow(a.control,p,mode)),v)
    print(k,t,'real',' '.join(f'{r-l}' for l,s,r in parent.spans),'dp',' '.join(f'{r-l}' for l,s,r in a.spans),flush=True)
if __name__=='__main__':
    v=Voice();g=Graph(v)
    for k in [22,50,54,0,1,7,15,40,46,55]:
        sample(v,g,k)
