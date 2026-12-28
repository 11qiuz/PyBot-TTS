"""Offline Python interface, independent of Qt. Use from a script's __main__ guard."""
from __future__ import annotations
from contextlib import suppress
from datetime import datetime
from time import perf_counter
from pathlib import Path
import sys,os,threading,multiprocessing as mp,traceback
import io,json,hashlib,wave,copy
if __package__:
    from .catalog import D,LIB,roster,voices,check_engine
else:
    from catalog import D,LIB,roster,voices,check_engine
RATE=24000
def unique(pairs):
    o={}
    for k,v in pairs:
        if k in o:raise ValueError('重复字段 '+k)
        o[k]=v
    return o
def bad_number(x):raise ValueError('需要有限数值。')
def loads(data):
    return json.loads(data,object_pairs_hook=unique,parse_constant=bad_number)
def encode(obj):
    return (json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=1)+'\n').encode('utf8')
def _worker(side,stream,catalog):
    actor=None
    try:
        for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
        sys.dont_write_bytecode=True
        sys.path[:0]=[str(D),str(LIB)]
        import shared
        if Path(shared.__file__).resolve()!=D/'shared.py':raise RuntimeError('重复的合成环境。')
        shared.configure(catalog)
        paths=shared.guard(side)
        from actors import Actions,Sound
        actor=Actions()if side=='a'else Sound()
        ops={'reads':lambda:sorted(paths)}
        if side=='a':ops.update(prepare=actor.prepare)
        else:ops.update(compile=actor.compile,emit=actor.emit)
        stream.send((True,None))
        while True:
            msg=stream.recv()
            if msg is None:break
            op,args=msg
            try:stream.send((True,ops[op](*args)))
            except Exception as err:stream.send((False,(str(err)or type(err).__name__,traceback.format_exc())))
    except (BrokenPipeError,EOFError):pass
    except Exception as err:
        with suppress(Exception):stream.send((False,(str(err)or type(err).__name__,traceback.format_exc())))
    finally:
        if actor:actor.close()
        stream.close()

class ScoreError(ValueError):
    def __init__(self,why,detail):
        super().__init__(why)
        self.detail=detail
def _get(conn):
    try:ok,res=conn.recv()
    except (OSError,EOFError):raise RuntimeError('本机语音进程已停止。')from None
    if not ok:raise ScoreError(*res)
    return res
def decode(buf):
    with wave.open(io.BytesIO(buf),'rb')as w:
        assert w.getnchannels()==1 and w.getframerate()==RATE and w.getsampwidth()==3
        n=w.getnframes();z=w.readframes(n)
        assert len(z)==3*n and n>0
        return z
def assemble(frames):
    f=io.BytesIO()
    with wave.open(f,'wb')as w:
        w.setnchannels(1);w.setframerate(RATE);w.setsampwidth(3)
        for buf in frames:w.writeframesraw(buf)
    return f.getvalue()
def position(source,dest,seconds):
    """Keep the cursor on the same spoken character across two timings."""
    a=source['events'];b=dest['events']
    if source['spoken']!=dest['spoken'] or not a or len(a)!=len(b):return 0.
    tick=max(0.,seconds*RATE)
    old=[0]+[m['start']for m in a]+[source['samples']]
    new=[0]+[m['start']for m in b]+[dest['samples']]
    for j in range(len(old)-1):
        if tick>=old[j+1]:continue
        f=(tick-old[j])/(old[j+1]-old[j])
        return (new[j]+(new[j+1]-new[j])*f)/RATE
    return dest['seconds']

class Engine:
    """Two persistent isolated local readers. render returns (WAV bytes, JSON trace)."""
    def __init__(self,):
        t=perf_counter()
        if not __debug__:raise RuntimeError('请不要使用 -O。')
        check_engine()
        self.registry=roster()
        self._lock=threading.Lock()
        self.work={}
        ctx=mp.get_context('spawn')
        try:
            for side in ('a','b'):
                p,c=ctx.Pipe()
                w=ctx.Process(target=_worker,name='LocalPerformance-'+side,args=(side,c,self.registry),daemon=True)
                w.start();c.close()
                self.work[side]=(w,p)
            for w,p in self.work.values():_get(p)
        except BaseException:
            self.close();raise
        self.startup=perf_counter()-t
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
    def close(self):
        with self._lock:
            work,self.work=self.work,{}
            for w,p in work.values():
                with suppress(Exception):p.send(None)
                p.close()
            for w,_ in work.values():
                w.join(3.)
                if w.is_alive():w.terminate();w.join(3.)
                if not w.is_alive():w.close()
    def _call(self,side,method,*args):
        if not self.work:raise RuntimeError('朗读进程已关闭。')
        pipe=self.work[side][1]
        pipe.send((method,args));return _get(pipe)
    def reads(self):
        with self._lock:return {k:self._call(k,'reads')for k in self.work}
    def describe(self,voice,spec):
        with self._lock:return self._call('b','compile',voice,spec)
    def render(self,voice,spec,progress=None):
        with self._lock:return self._render(voice,copy.deepcopy(spec),progress)
    def _render(self,voice,spec,progress):
        start=perf_counter()
        tasks=self._call('b','compile',voice,spec)
        parts=[];events=[];buffers=[];n=0;prev=None
        for j,req in enumerate(tasks):
            pair=self._call('b','emit',j)
            if pair is None:
                stat=self._call('a','prepare',req)
                pair=self._call('b','emit',j,stat)
                del stat
            wav,part=pair
            z=decode(wav)
            pad=req['pre_gap']if prev is None else round(prev*RATE/1000)
            prev=req['pad']
            if pad:buffers.append(bytes(3*pad));n+=pad
            assert len(z)//3==(part['frames']+13)*120
            for m in part.pop('events'):
                for field in ('start','nucleus','end'):m[field]+=n
                m.update(index=len(events),part=j)
                events.append(m)
            part.update(text=req['text'],seed=req['seed'],index=j,start_sample=n,samples=len(z)//3,gap_before=pad)
            parts.append(part)
            buffers.append(z);n+=len(z)//3
            if progress:progress(j+1,len(tasks))
        tail=round((prev or 0)*RATE/1000)
        if tail:buffers.append(bytes(3*tail));n+=tail
        for j,event in enumerate(events):
            follow=events[j+1]['start'] if j+1<len(events)else n
            event['gap_ms']=round(max(0,follow-event['end'])*1000/RATE,4)
        content=wav if len(buffers)==1 else assemble(buffers)
        assert len(decode(content))==n*3
        elapsed=perf_counter()-start
        spoken=''.join(e['char']for e in events)
        assert spoken==''.join(x['spoken']for x in tasks)
        info=dict(version=1,voice=voice,label=self.registry[voice]['label'],method='vlx',score=spec,spoken=spoken,
                  events=events,parts=parts,rate=RATE,samples=n,seconds=n/RATE,wall=elapsed,rtf=elapsed*RATE/n,
                  seed=tasks[0]['seed'],tail_padding=tail,sha256=hashlib.sha256(content).hexdigest())
        return content,info

def export(result,root=None):
    """Save a new lossless WAV, reusable score and trace. Never replace an existing take."""
    wav,info=result
    if hashlib.sha256(wav).hexdigest()!=info['sha256']:raise ValueError('试听稿和声音摘要不一致。')
    name=datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    folder=D.parent/'output' if root is None else Path(root)
    target=folder/name
    data={'voice.wav':wav,'score.json':encode(dict(voice=info['voice'],score=info['score'])),'trace.json':encode(info)}
    target.mkdir(parents=True)
    for k,b in data.items():
        with (target/k).open('xb')as f:f.write(b)
    return target
