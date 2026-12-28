"""Deliver the native utterance blocks early. Input is one full score per line."""
import argparse,base64,copy,hashlib,sys
from pathlib import Path
from time import perf_counter
if __package__:
    from .client import loads,decode,RATE
    from .session import Engine
    from .say import parse,send
else:
    from client import loads,decode,RATE
    from session import Engine
    from say import parse,send

def speak(engine,voice,score,receive):
    """receive(pcm_bytes, block_info) synchronously, final event list in result.
    Raised exceptions interrupt delivery. Do not call this engine from the callback.
    PCM bytes for a block include its preceding gap and, for the final block, tail silence.
    """
    if not callable(receive):raise TypeError('receive 需要一个接收声音的回调。')
    score=copy.deepcopy(score)
    with engine._lock:
        begin=perf_counter()
        tasks=engine._call('b','compile',voice,score)
        events=[];n=0;prev=None;fingerprint=hashlib.sha256()
        for j,req in enumerate(tasks):
            pair=engine._call('b','emit',j)
            if pair is None:
                prepared=engine._call('a','prepare',req)
                pair=engine._call('b','emit',j,prepared)
                del prepared
            wav,part=pair
            raw=decode(wav)
            assert len(raw)==(part['frames']+13)*360
            lead=req['pre_gap']if prev is None else round(prev*RATE/1000)
            prev=req['pad']
            tail=round((prev or 0)*RATE/1000)if j==len(tasks)-1 else 0
            audio=bytes(3*lead)+raw+bytes(3*tail)
            assert req['spoken']==''.join(m['char']for m in part['events'])
            for m in part['events']:
                for k in ('start','nucleus','end'):m[k]+=n+lead
                m.update(index=len(events),part=j)
                events.append(m)
            info=dict(index=j,count=len(tasks),voice=voice,rate=RATE,encoding='s24le',channels=1,
                      start_sample=n,gap_before=lead,tail_padding=tail,samples=len(audio)//3,
                      spoken=req['spoken'],text=req['text'],seed=req['seed'])
            fingerprint.update(audio);n+=len(audio)//3
            if j==0:first=perf_counter()-begin
            receive(audio,info)
            del pair,part,wav,raw,audio
        for j,m in enumerate(events):
            until=events[j+1]['start']if j+1<len(events)else n
            m['gap_ms']=round(max(0,until-m['end'])*1000/RATE,4)
        return dict(voice=voice,rate=RATE,encoding='s24le',channels=1,count=len(tasks),samples=n,
                    seconds=n/RATE,first_wall=first,wall=perf_counter()-begin,
                    events=events,spoken=''.join(m['char']for m in events),pcm_sha256=fingerprint.hexdigest())

def serve(engine,raw):
    emitted=0;ticket={}
    def packet(buf,info):
        nonlocal emitted
        send(dict(ok=True,type='audio',pcm_base64=base64.b64encode(buf).decode('ascii'),**ticket,**info))
        emitted+=1
    try:
        doc=loads(raw.decode('utf-8-sig'))
        if isinstance(doc,dict)and type(doc.get('id'))in (str,int):
            str(doc['id']).encode('utf-8')
            ticket=dict(id=doc['id'])
        key,score=parse(doc)
        result=speak(engine,key,score,packet)
        send(dict(ok=True,type='done',**ticket,**result))
        return True
    except (ValueError,TypeError,KeyError,OverflowError,RecursionError)as e:
        message=(str(e)or type(e).__name__).encode('utf-8','backslashreplace').decode('utf-8')
        send(dict(ok=False,type='error',emitted=emitted,error=message,**ticket))
        return False

def main():
    cli=argparse.ArgumentParser(description='本机按自然段返回声音。音频块和结束消息各占一行。')
    group=cli.add_mutually_exclusive_group(required=True)
    group.add_argument('document',nargs='?',type=Path,help='含 voice、score 的 JSON 文件，- 则从标准输入读单份文件')
    group.add_argument('--stream',action='store_true',help='常驻，逐行接收完整台词和表演谱')
    opt=cli.parse_args()
    try:
        with Engine()as e:
            if opt.stream:
                for raw in sys.stdin.buffer:
                    if raw.strip():serve(e,raw)
                return 0
            raw=sys.stdin.buffer.read()if str(opt.document)=='-'else opt.document.read_bytes()
            return 0 if serve(e,raw)else 1
    except BrokenPipeError:return 1
    except (OSError,RuntimeError)as e:
        send(dict(ok=False,type='fatal',error=str(e)))
        return 1

if __name__=='__main__':
    import multiprocessing
    multiprocessing.freeze_support()
    raise SystemExit(main())
