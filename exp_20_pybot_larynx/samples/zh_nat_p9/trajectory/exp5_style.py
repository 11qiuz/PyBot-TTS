from exp5_phrase import *
from exp5 import _DEFAULT
def repair(units):
    for i,w in enumerate(units):
        left=''.join(x['hanzi'] for x in units[max(0,i-6):i])
        right=''.join(x['hanzi'] for x in units[i+1:i+5])
        tone=None
        if w['hanzi']=='中' and ('彩票' in left or '奖' in right[:1] or left.endswith(('没','猜','射','击'))) and right.startswith(('过','奖','了','吗','的','啊','啦')):
            tone=4
        if w['hanzi']=='女' and left.endswith('闺'):
            tone=5
        if tone is not None:
            w['tone']=tone
            w['f0_3pt_st']=[2.,.3,-3.4] if tone==4 else [3.,1.,-.1]
            w['pinyin']=w['pinyin'][:-1]+str(tone)
    return units

def generate(g,h,txt,say=Say(),p=None,show=False):
    units=repair(plan(txt))
    h.plan(units,say,show)
    p=p or trials()['dp']
    u=build(g,txt,p,planned=units)
    return h.apply(u,say)
def recipes():
    return dict(wide=Say(),same=Say(chain=2.7,anchor=.19,follow=1.,stress=1.,lift=.72,local=.42,phrasing=.9),
                fit=Say(chain=.86,joint=1.22,anchor=1.34,follow=.65,inflect=.8,spread=1.1,lift=.7,local=.33))
def go():
    g=Graph(Voice())
    h=Phrase(g.v)
    for k in [22,50,46,0,7,55,15,1,40,54,104,107,108,113,126,129,131,132,133]:
        text=names()[k][1] if k<100 else textset()[k-100]
        for arm,c in recipes().items():
            u=generate(g,h,text,c,show=arm=='wide' and k in [22,50,46,126])
            emit(f'{arm}_{k}',u,g.v)
        print('ok',k,text,flush=True)
if __name__=='__main__':go()
