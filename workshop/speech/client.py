"""Stable public facade around the original sealed per-part renderer."""
from __future__ import annotations
import multiprocessing as mp
import os,sys,threading,traceback
from contextlib import suppress
from pathlib import Path
from time import perf_counter
if __package__:
    from . import api
else:
    import api
D=api.D
ScoreError,voices,loads,encode=api.ScoreError,api.voices,api.loads,api.encode
position,export,RATE,decode=api.position,api.export,api.RATE,api.decode

def _child(side,stream,db):
    actor=None
    try:
        for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
        sys.dont_write_bytecode=True
        sys.path[:0]=[str(D),str(api.LIB)]
        import shared
        if Path(shared.__file__).resolve()!=D/'shared.py':raise RuntimeError('请在独立合成进程中加载。')
        shared.configure(db)
        paths=shared.guard(side)
        from local_guide import VoiceGuide,LocalSound
        actor=VoiceGuide()if side=='a'else LocalSound()
        dispatch={'reads':lambda:sorted(paths)}
        if side=='a':dispatch['prepare']=actor.prepare
        else:dispatch.update(compile=actor.compile,emit=actor.emit)
        stream.send((True,None))
        while True:
            msg=stream.recv()
            if msg is None:break
            method,args=msg
            try:stream.send((True,dispatch[method](*args)))
            except Exception as err:stream.send((False,(str(err)or type(err).__name__,traceback.format_exc())))
    except (BrokenPipeError,EOFError):pass
    except Exception as err:
        with suppress(Exception):stream.send((False,(str(err)or type(err).__name__,traceback.format_exc())))
    finally:
        if actor:actor.close()
        stream.close()

class Engine(api.Engine):
    """Local full word-level interface. No project research voice is offered to an application."""
    def __init__(self,):
        t=perf_counter()
        if not __debug__:raise RuntimeError('请不要使用 -O。')
        api.check_engine()
        self.registry=api.roster()
        self._lock=threading.Lock();self.work={}
        ctx=mp.get_context('spawn')
        try:
            for side in ('a','b'):
                p,c=ctx.Pipe()
                w=ctx.Process(target=_child,name='LocalWordVoice-'+side,args=(side,c,self.registry),daemon=True)
                w.start();c.close();self.work[side]=(w,p)
            for w,p in self.work.values():api._get(p)
        except BaseException:
            self.close();raise
        self.startup=perf_counter()-t
