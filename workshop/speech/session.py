"""A score-aware local wrapper. Desktop-only bounded reuse, before an optional quiet pause."""
from __future__ import annotations
from collections import OrderedDict
import json
if __package__:
    from . import client,rest
else:
    import client,rest

class Engine(client.Engine):
    """Full client compatible with render and parts.speak. No audio memoization."""
    def _start_score(self,voice,core,tasks):pass
    def _emit(self,*args):
        return super()._call('b','emit',*args)
    def _call(self,side,method,*args):
        if side!='b' or method not in ('compile','emit'):
            return super()._call(side,method,*args)
        if method=='compile':
            voice,spec=args
            if not isinstance(spec,dict):
                return super()._call(side,method,*args)
            core=dict(spec)
            holds=core.pop('rests',[])
            tasks=super()._call(side,method,voice,core)
            try:self._quiet=rest.locate(holds,tasks)
            except ValueError as e:raise client.ScoreError(str(e),'rests')from e
            self._start_score(voice,core,tasks)
            for j,markers in enumerate(self._quiet):
                if markers:tasks[j]['rests']=markers.copy()
            return tasks
        pair=self._emit(*args)
        if pair is None:return None
        try:return rest.apply(*pair,self._quiet[args[0]])
        except ValueError as e:raise client.ScoreError(str(e),'rests')from e

def keys(voice,core,tasks):
    """Bind only validated cues to their block. Keep their original 1-based indices."""
    # Every task includes its speaker, compiled spelling, text, seed, gaps and onset positions.
    # All explicit global values and the complete source text must match as well.
    head={k:v for k,v in core.items()if k not in ('cues','onsets')}
    full=''.join(t['spoken']for t in tasks)
    marks=[[]for t in tasks]
    for order,item in enumerate(core.get('cues',[]),1):
        word=item['word'];at=-1
        for _ in range(item.get('occurrence',1)):
            at=full.index(word,at+1)
        offset=at
        for t,local in zip(tasks,marks,strict=True):
            if offset<len(t['spoken']):
                if t['spoken'][offset:offset+len(word)]!=word:
                    raise ValueError('表演定位与实际文字不一致。')
                local.append((order,offset,item));break
            offset-=len(t['spoken'])
        else:raise ValueError('动作不在当前文字内。')
    return [json.dumps([voice,head,task,here],ensure_ascii=False,sort_keys=True,separators=(',',':'),
                       allow_nan=False).encode() for task,here in zip(tasks,marks,strict=True)]

class PreviewEngine(Engine):
    """For a desktop session only. Keep immutable synthesized parts for the current draft."""
    BUDGET=16*1024*1024
    def __init__(self,**kw):
        self._clear()
        self._editing=False
        super().__init__(**kw)
    def _clear(self):
        self._memo=OrderedDict();self._bytes=0
        self._doc=None;self._keys=None
    def close(self):
        super().close()
        self._clear()
    def _render(self,voice,spec,progress):
        self._editing=True
        try:
            return super()._render(voice,spec,progress)
        except BaseException:
            self._clear()
            raise
        finally:
            self._editing=False;self._keys=None
    def _start_score(self,voice,core,tasks):
        doc=(voice,core['text'],core.get('seed',3025))
        if doc!=self._doc:self._clear()
        if not self._editing:return
        self._doc=doc
        self._keys=keys(voice,core,tasks)
    def _emit(self,*args):
        if not self._editing or self._keys is None:return super()._emit(*args)
        sig=self._keys[args[0]]
        if len(args)==1 and sig in self._memo:
            self._memo.move_to_end(sig)
            wav,meta=self._memo[sig]
            info=json.loads(meta)
            info.update(cached=True,preview_reused=True,prepare_ms=0.,emit_ms=0.)
            return wav,info
        pair=super()._emit(*args)
        if pair is not None:
            wav,info=pair
            # api._render consumes events and rebases them in place. Save the block-local trace.
            meta=json.dumps(info,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
            size=len(sig)+len(wav)+len(meta)
            if size<=self.BUDGET and sig not in self._memo:
                self._memo[sig]=wav,meta
                self._bytes+=size
                while self._bytes>self.BUDGET:
                    old,(x,y)=self._memo.popitem(last=False)
                    self._bytes-=len(old)+len(x)+len(y)
        return pair
