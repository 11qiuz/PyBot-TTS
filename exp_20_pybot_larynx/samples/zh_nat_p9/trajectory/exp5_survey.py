from exp4_survey import *
from collections import Counter
from tools.naturalness.zh_p9_trajectory import _F_END, Settings
from tools.naturalness.zh_p9_trajectory_voice import _DEFAULT
from tools.naturalness.zh_p9_trajectory import _neighbors
v=Voice();t=v.tokens
print('TRAIN',len(t),len(v.train_ids))
print('finals',np.unique(t['final']).tolist())
for o in np.unique(t['onset']):
 q=t[t['onset']==o]
 print(o,len(q),np.percentile(q['split'],[5,25,50,75,95]).round(1).tolist(),round(q['voiced'].mean(),2))
adj=np.flatnonzero(_neighbors(t[:-1],t[1:])&(t['pause'][:-1]<35))
print('joint',len(adj))
def features(a,o,f,b,p,g):
    return ((a,o,f,b,p,g),(a,o,f,p,g),(o,f,p,g),(f,p,g),(f,p,g[:1]),(f,p),(_F_END.get(f,f),p,g),(_F_END.get(f,f),p,g[:1]),(_F_END.get(f,f),p),(_F_END.get(f,f),p,b))
def fst(u,w):
    return features(u['tone'],u['onset'],u['final'],w['tone'],w['onset'],w['final'])
counts=[Counter() for _ in fst(t[0],t[1])]
for i in adj:
 for ct,key in zip(counts,fst(t[i],t[i+1])):ct[key]+=1
for label,d in [('dev60',names()),('talk',corpus('conversation')+corpus('dev10'))]:
 p=[]
 for uid,txt in d:
  u=controls(v,txt,_DEFAULT,cadence=Cadence(1.,1.))
  for i,(a,w) in enumerate(zip(u.units,u.units[1:])):
   if a['pause_after_ms']<35:
    p.append([int(_neighbors(*t[u.path[i:i+2]]))]+[ct[key] for ct,key in zip(counts,fst(a,w))])
 print(label,len(p))
 x=np.array(p)
 for q in [1,4,15,50]:print('covered',q, np.sum(x>=q,0).tolist(),np.round(np.mean(x>=q,0),3))
 print('median',np.median(x,0))
