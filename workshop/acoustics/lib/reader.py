"""Reader for an existing scalar registration, with zero learning or neural inference."""
from pathlib import Path
import os,sys
for v in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):
    os.environ[v]='1'
sys.dont_write_bytecode=True
import numpy as np
import wavefile
from functools import lru_cache
import common,frontdata,compact,surface,capsule,rd_voice3
from rd_context_voice import ContextVoice
from rd_relay_pair import embed
from rd_lexical_path import Protected
from rd_pressure_map import Response
from rd_clock_model import Forest
from rd_equivalence import Correct
from rd_phase_drive import Phase
from rd_segments import Reader as Recognizer
from rd_joint_moves import Boundary
from rd_junction import Counterfactual
from rd_phone_reader import Head
from frontdata import ROOT
SR=24000
CLASSES={'a':ContextVoice,'maker':Protected,'maker.map':Response,'model':Forest,'correct':Correct,'phase':Phase,'phase.reader':Recognizer,
         'boundary':Boundary,'boundary.model':Counterfactual,'root':rd_voice3.Voice,'embed':embed,**{'head'+str(i):Head for i in range(4)}}
def check():
    common.clean()
    extra=set(sys.modules)&{'onnxruntime','speechbrain','transformers','vocos','distillmos','whisper','utmosv2','evaluate',
                            'paddlespeech','torch','safetensors','f5_tts','jax','tensorflow','numba','sklearn'}
    if extra:raise RuntimeError('请在单独的进程运行本程序。'+str(sorted(extra)))
    for m in (rd_voice3,surface,capsule,compact,frontdata,common):
        if Path(m.__file__).resolve().parent!=ROOT/'lib':raise RuntimeError('合成组件路径错误。')
def pcm(y):
    y=np.asarray(y,dtype=np.float64)
    if y.ndim!=1 or not len(y) or not np.isfinite(y).all() or abs(y).max()<=1.e-9:raise ValueError('无效的语音。')
    return wavefile.encode(y,SR)
class Reader:
    def __init__(self,library=None,voices=None,wide=None):
        check()
        root=Path(library or ROOT/'library')
        if wide is None:
            from lookup import Windows
            backend=Windows(root)
        else:
            raise ValueError('This edition uses the compact shared library')
        self.g=compact.Graph(root,backend)
        self.files={p.stem:p for p in Path(voices or ROOT/'voices').glob('*.voice')}
        self.cached=lru_cache(maxsize=1)(self._load)
    def _load(self,name):
        if name not in self.files:raise ValueError('找不到这条声线。')
        v=capsule.restore(self.files[name].read_bytes(),CLASSES)
        v.a.graph=self.g
        return v
    def speaker(self,name):
        return self.cached(name)
    def close(self):
        self.cached.cache_clear()
        self.g.close()
    def __enter__(self):return self
    def __exit__(self,*unused):self.close()
