from exp4 import *
from collections import Counter
from tools.naturalness.zh_p9_trajectory_index import unpack
def accumulate(v):
 t=v.tokens
 labels,lab=np.unique(np.column_stack((t['onset'],t['final'])),axis=0,return_inverse=True)
 phases=np.array([.01,.12,.24,.39,.52,.65,.81,.94])
 means=np.zeros((len(labels)*len(phases),63))
 n=np.zeros(len(means))
 sq=np.zeros((63,63))
 for i in range(0,len(t),2000):
    u=t[i:i+2000]
    ids=lab[i:i+len(u)]
    s=u['start']+u['split']
    p=s[:,None]+(phases*(u['end']-s)[:,None]).astype(int)
    gate=((u['end']-s)>=8) & (u['penalty']<1.8)
    row=v.frames[p.ravel()]
    use=(row['pitch']>70)&(row['level']>-36.)&np.repeat(gate,len(phases))
    x=unpack(row[use])[:,9:].astype(float)
    k=(ids[:,None]*len(phases)+np.arange(len(phases))).ravel()[use]
    np.add.at(n,k,1)
    np.add.at(means,k,x)
    sq+=x.T@x
 mu=means.sum(0)/n.sum()
 avg=means/np.maximum(n,1.)[:,None]
 group=avg-mu
 between=group.T@(group*n[:,None])/n.sum()
 all_cov=sq/n.sum()-np.outer(mu,mu)
 print('data',int(n.sum()),len(labels),len(avg),np.diag(between)[:12]/np.diag(all_cov)[:12],flush=True)
 return dict(mu=mu,total=all_cov,between=between,n=n,mean=avg,labels=labels,phases=phases)
if __name__=='__main__':
 for name in ['bz','male']:
    v=Voice(ROOT/name)
    result=accumulate(v)
    np.savez(ROOT/(name+'_phone_stats.npz'),**result)
