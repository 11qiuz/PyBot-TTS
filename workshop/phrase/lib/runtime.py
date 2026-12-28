"""Runtime shared by CLI, desktop preview and tests. Offline, CPU only."""
from pathlib import Path
import sys,os
for var in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[var]='1'
sys.dont_write_bytecode=True
import io, hashlib
import numpy as np
import soundfile as sf
import engine,surface,compact,profiles,frontdata,common
from functools import lru_cache
ROOT=frontdata.ROOT
SR=24000
def check():
    common.clean()
    bad={'onnxruntime','distillmos','whisper','openai','safetensors','transformers','speechbrain','f5_tts','vocos','utmosv2','paddlespeech','sentencepiece','evaluate','judge','torch'}
    found=bad.intersection(sys.modules)
    if found:raise RuntimeError('请从独立的 Python 进程启动合成。'+str(sorted(found)))
    for m in (engine,surface,compact,profiles,frontdata,common):
        if Path(m.__file__).resolve().parent!=ROOT/'lib':raise RuntimeError('加载了错误的合成模块。')
def pcm(y):
    y=np.asarray(y,dtype=np.float64)
    if not len(y)or y.ndim!=1 or not np.isfinite(y).all()or np.max(abs(y))<=1.e-9:raise ValueError('生成音频无效。')
    f=io.BytesIO()
    sf.write(f,y*(.92/np.max(abs(y))),SR,format='WAV',subtype='PCM_24')
    return f.getvalue()
class Reader:
    def __init__(self,library=None,voices=None,wide=None):
        check()
        if wide is None:
            import json
            directory=Path(library or ROOT/'library')
            spec=json.loads((directory/'grid.json').read_text('utf8'))
            if spec.get('codec')=='bounded':
                import freqpack
                self.g=compact.Graph(directory,freqpack.Table(directory))
            else:
                from lookup import Windows
                self.g=compact.Graph(directory,Windows(directory))
        else:
            raise ValueError('This edition uses the compact shared library')
        self.shared=frontdata.unpack('personal'),np.load(frontdata.DATA/'V.npy',allow_pickle=False)
        self.files={p.stem:p for p in (Path(voices) if voices else ROOT/'voices').glob('*.voice')}
        self.cached=lru_cache(maxsize=2)(self._load)
    def _load(self,name):
        if name not in self.files:raise ValueError('没有找到这条声线。')
        m,p=profiles.restore(self.files[name],self.shared)
        return engine.Speaker(self.g,m,p,surface.pronounce)
    def speaker(self,name):
        return self.cached(name)
    def close(self):
        self.cached.cache_clear()
        self.g.close()
    def __enter__(self):return self
    def __exit__(self,*unused):self.close()
