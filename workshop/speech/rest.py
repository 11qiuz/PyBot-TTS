"""Explicit quiet middle of an internal pause. Never infers the intent to remove a breath."""
import math,re
if __package__:
    from .client import decode,RATE
    from .api import assemble
else:
    from client import decode,RATE
    from api import assemble

MIN_MS=180
SAFE=RATE*50//1000
RAMP=RATE*20//1000
def ok(events,i):
    return (0<=i<len(events)-1 and events[i].get('part')==events[i+1].get('part')
            and events[i+1]['start']-events[i]['end']>=RATE*MIN_MS//1000)

def locate(request,tasks):
    if not isinstance(request,list):raise ValueError('rests 应为数组。')
    result=[[]for p in tasks]
    full=''.join(t['spoken']for t in tasks)
    for item in request:
        if not isinstance(item,dict) or not set(item)<=set(('word','occurrence')):
            raise ValueError('rests 每项只能有 word 和 occurrence。')
        c=item.get('word')
        if not isinstance(c,str)or not re.fullmatch('[一-鿿㐀-䶿]',c):
            raise ValueError('留静需要指定停顿前的单个汉字。')
        positions=[i for i,x in enumerate(full)if x==c]
        hit=item.get('occurrence',1)
        if len(positions)>1 and 'occurrence'not in item:raise ValueError(f'“{c}”有多处，请用 occurrence 指定。')
        if type(hit)is not int or not 1<=hit<=len(positions):raise ValueError(f'找不到指定的“{c}”。')
        j=positions[hit-1]
        for t,p in zip(tasks,result,strict=True):
            size=len(t['spoken'])
            if j<size:
                if j==size-1:raise ValueError('留静只用于同段两个字之间的长停顿。')
                if j in p:raise ValueError('一个停顿只能留静一次。')
                p.append(j);break
            j-=size
    for p in result:p.sort()
    return result

def soften(buf,at,gain):
    off=3*at
    v=int.from_bytes(buf[off:off+3],'little',signed=True)
    buf[off:off+3]=round(v*gain).to_bytes(3,'little',signed=True)

def apply(wav,meta,marks):
    if not marks:return wav,meta
    events=meta['events']
    data=bytearray(decode(wav))
    for i in marks:
        if not ok(events,i):
            raise ValueError(f'“{events[i]["char"]}”后没有同段至少 {MIN_MS} 毫秒的停顿。请取消留静或延长停顿。')
        lo=events[i]['end']+SAFE
        hi=events[i+1]['start']-SAFE
        assert 0<lo<lo+RAMP<hi-RAMP<hi<len(data)//3
        for j in range(RAMP):
            gain=.5+.5*math.cos(math.pi*j/(RAMP-1))
            soften(data,lo+j,gain)
            soften(data,hi-1-j,gain)
        data[3*(lo+RAMP):3*(hi-RAMP)]=bytes(3*(hi-lo-2*RAMP))
        events[i]['quiet_after']=True
    return assemble([data]),meta
