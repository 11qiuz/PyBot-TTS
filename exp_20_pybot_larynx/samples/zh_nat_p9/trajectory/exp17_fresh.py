"""Independent ordinary development texts. No reference readings."""
from exp17 import *
from exp10 import _write_pcm24
from tools.naturalness.zh_p9_trajectory_voice import MandarinVoice
from tools.naturalness.zh_nat_p6_bank import collect_p6_zh_excluded_texts,normalize_zh_cjk
def fresh():
    return [
      "等一下，我好像把钥匙落在车里了。",
      "我都走到门口了，才想起来今天是星期天。",
      "你听，楼上是不是有人在弹钢琴？",
      "桌上那杯水已经凉了，我去给你换一杯。",
      "往前走两个路口，右手边有一家很小的书店。",
      "雨停了，树叶上还在往下滴水。",
      "我不是不想去，实在是这两天抽不开身。",
      "哎，你昨天说的那件事，后来怎么样了？",
      "咱们先坐一会儿吧，等车来了我叫你。",
      "她看了看表，什么也没说，就把电话挂了。",
      "只要再坚持几分钟，我们就能走到山顶了。",
      "你看那边，穿白衬衫的那个人，是不是很眼熟？"]
def targets17():
    banned=collect_p6_zh_excluded_texts()
    d=json.loads((ROOT.parent/'heldout_manifest.json').read_text('utf8'))
    for t in d['targets'].values():
        banned.update(normalize_zh_cjk(w.get('text','')) for w in t['ref_tiers']['60s']['clips']+t['eval_real'])
    from exp_20_pybot_larynx.acoustics.knowledge import load_v15_index_cached
    t=load_v15_index_cached()['train_utt_metas']
    banned.update(normalize_zh_cjk(q['text']) for q in t.values())
    banned.update(normalize_zh_cjk(q) for q in testset())
    for s in fresh():
        if normalize_zh_cjk(s) in banned:raise ValueError(s)
def paint(art,out,hz,r):
    b=r.paint(art,out,hz,Tone(low=1.,body=1.,high=1.,detail=1.,air=.0))
    return smooth_env(b,hz,1.,.0,.85,1.)
def cycle(p,m,opt,cl,r,text):
    rate=1.+.48*(cl.speaker.cadence.rate(1.)-1.)
    u,hz=prep17(m,text,opt,rate)
    out=cl.speaker.convert(u)
    restore_level(u.control,out,amount=.82)
    c=paint(u.control,out,hz,r)
    return u,out,c
def trial(sp):
    p=Planner.load()
    e,cl=bind(p,sp);m=Events(p)
    base=MandarinVoice(p.voice,e)
    r=Color(part(p.voice),e.frames,count=0)
    R=Color(part(p.voice),e.frames)
    def render(y,d,j):_write_pcm24(ROOT17/f'{sp}_{d}_{100+j}.wav',y)
    for j,text in enumerate(fresh()):
        i=j+100
        yield0=base.synthesize(text,seed=STUDIO_SEED+i)
        yield1=cl.synthesize(text,seed=STUDIO_SEED+i)
        render(yield0,'ref4',j);render(yield1,'ref9',j)
        a=choices17()['flow']
        u,o,d=cycle(p,m,a,cl,r,text)
        save17(f'{sp}_plain_{i}',o,e,i)
        save17(f'{sp}_event_{i}',d,e,i)
        if j<5:
            speed=a.rate*(1.+.48*(cl.speaker.cadence.rate(1.)-1.))
            hz=measured_hz(p,u,speed)
            b=paint(u.control,o,hz,R)
            save17(f'{sp}_sliced_{i}',b,e,i)
            u,o,d=cycle(p,m,choices17()['native'],cl,r,text)
            save17(f'{sp}_mild_{i}',d,e,i)
        print(sp,i,flush=True)
if __name__=='__main__':
    targets17()
    with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(trial,['welt','ssb0005','ssb0073','sparkle']))
