from exp10 import *
from exp4_survey import real
from tools.naturalness.zh_p9_trajectory import controls
from tools.naturalness.zh_p9_trajectory_voice import _DEFAULT
from tools.naturalness.zh_p9_trajectory_cadence import Cadence
def observe(u,fields):
    c=u.control
    db=rms_db(c.log_env)
    v=c.voiced
    x=shape(interp(c.log_env,FREQ,BAND))
    x=gf(x,.85,axis=1)/DB
    x=x[:,5:68]
    idx=np.arange(len(v))
    edge=np.zeros(len(v),bool)
    middle=edge.copy()
    seam=edge.copy()
    for j,((l,s,r),w) in enumerate(zip(u.spans,u.units)):
        if j and u.spans[j-1][2]+2>=l:edge[l-4:l+5]=True
        a=s+(r-s)//4
        b=r-(r-s)//4
        middle[a:b]=True
        i=w.get('cut_frame')
        if i is not None:seam[i-2:i+3]=True
    period=12.*np.log2(np.maximum(c.f0_hz,55.))
    strong=v & (db>-39.)
    active=minimum_filter1d(strong,5)
    center=minimum_filter1d(strong,9)
    def dist(a):
        return np.sqrt(np.mean(a**2,1))
    vel=dist(np.roll(x,2,axis=0)-np.roll(x,-2,axis=0))
    step=dist(np.roll(x,1,axis=0)-x)
    accel=dist(np.roll(x,2,axis=0)+np.roll(x,-2,axis=0)-2.*x)
    turnback=dist(np.roll(x,4,axis=0)+np.roll(x,-4,axis=0)-2.*x)
    st=abs(np.roll(period,2)-np.roll(period,-2))
    energy=abs(np.roll(db,2)-np.roll(db,-2))
    for region,m in [('edge',edge),('middle',middle),('seam',seam),('all',np.ones(len(v),bool))]:
        for field,y in [('velocity',vel),('step',step),('impulse',accel),('change',turnback),('pitch',st),('level',energy)]:
            fields[region+'_'+field].extend(y[m&(center if field=='change' else active)].tolist())
def batch(i):
    p=Planner.load();g=Variable(p.voice)
    counter=defaultdict(Counter);measure=defaultdict(lambda:defaultdict(list))
    for uid,txt in dev_texts()[i::3]:
        words=p.phrasing.plan(txt)
        p.arcs.plan(words,p.contour)
        d={'c0':real(uid),'phase4':controls(p.voice,txt,_DEFAULT,cadence=Cadence(1.,1.))}
        for label,opt in options().items():
            u=make(g,p,words,opt,1.)
            relieve(u.control,u,p.arcs)
            d[label]=u
        for label,u in d.items():
            observe(u,measure[label])
            if label!='c0':transitions(p.voice,u,counter[label])
    return {k:dict(v) for k,v in measure.items()},dict(counter)
def summarize(L,C):
    desc={}
    for k,M in L.items():
        desc[k]={}
        for name,x in M.items():
            if not len(x):continue
            desc[k][name]=[round(float(v),4) for v in [np.mean(x),np.percentile(x,95),np.percentile(x,99)]]
    obj={'paths':C,'mean_p95_p99':desc}
    (AREA/'motion.json').write_text(json.dumps(obj,indent=2),'utf8')
    print(list(L))
    print(C)
    for name in desc['full'].keys():
        print(name,' '.join('%.2f/%.2f'%(d[name][0],d[name][1]) if name in d else '-' for d in desc.values()))
if __name__=='__main__':
    L=defaultdict(lambda:defaultdict(list));C=defaultdict(Counter)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for a,b in pool.map(batch,range(3)):
            for k,v in a.items():
                for t,x in v.items():L[k][t].extend(x)
            for k,c in b.items():C[k].update(c)
    summarize(L,C)
