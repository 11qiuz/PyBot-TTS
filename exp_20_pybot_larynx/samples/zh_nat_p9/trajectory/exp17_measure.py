from exp17 import *
def track(p,m,text,c):
    words=m.plan(text,c)
    u=articulate(p.phones,words,c.rate)
    transfer17(m,u,c)
    return u
def summarize(u,m):
    out=prop(u)
    key=np.array([w["motion"] for w in u.units])
    out['adjacent']=((key[:-1]+1==key[1:])&m.link[key[:-1]]).astype(float).tolist()
    for j,(w,(l,s,r)) in enumerate(zip(u.units,u.spans)):
        row=m.v.tokens[w['motion']]
        out['motion_same'].append(row['hanzi']==w['hanzi'])
        out['motion_onset'].append(row['onset']==w['onset'])
        out['motion_final'].append(row['final']==w['final'])
        out['motion_tone'].append(row['tone']==w['tone'])
        if w['tone']==3:
            out['low_voicing'].append(u.control.voiced[s:r].mean())
            out['low_event'].append(m.voice[w['motion']]<.78)
    return out
def check17(i):
    p=Planner.load();m=Events(p)
    results=defaultdict(list)
    for j,(uid,text) in enumerate(dev_texts()[i::3]):
        for key in ('native','flow','tide'):
            c=choices17()[key]
            u=track(p,m,text,c)
            results[key].append(summarize(u,m))
        if not j%5:print(i,j,flush=True)
    return dict(results)
if __name__=='__main__':
    rows=defaultdict(list)
    with ProcessPoolExecutor(max_workers=3) as pool:
        for d in pool.map(check17,range(3)):
            for k,w in d.items():rows[k].extend(w)
    x={k:merge(v) for k,v in rows.items()}
    (ROOT17/'summary.json').write_text(json.dumps(x,indent=1),'utf8')
