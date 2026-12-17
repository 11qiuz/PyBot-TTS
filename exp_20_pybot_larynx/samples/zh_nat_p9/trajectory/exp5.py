from exp4 import *
from exp4_survey import names,real
from tools.naturalness.zh_p9_trajectory import Utterance,Settings,decode,_neighbors,_F_END,_blend,_fade,_silence,_stretch,plan,select,bridge_vowels
from tools.naturalness.zh_p9_trajectory_voice import _DEFAULT
from tools.naturalness.zh_p9_trajectory_index import unpack
from scipy.ndimage import gaussian_filter1d as gf
from scipy.spatial.distance import cdist
from collections import defaultdict
from dataclasses import dataclass
import soundfile as sf

AREA=ROOT/'explore5'
AREA.mkdir(parents=True,exist_ok=True)
def wav(name,y):
    from tools.naturalness.zh_p9_trajectory_eval import _write_pcm24
    _write_pcm24(AREA/(name+'.wav'),y)
def emit(label,u,v,seed=2026):
    y=synthesize_larynx_v2(u.control,seed=seed,coherent_phasor=v.phasor,coh_mix=.73,uv_level_boost_db=.35)
    wav(label,y)
def textset():
    return list(CONVERSATION)+[q[1] for q in corpus('dev10')]+[
      '我今天早上醒得特别早，推开窗户一看，外面居然下雪了。',
      '你先别着急，我刚刚在楼下的便利店里，看到了一把一模一样的伞。',
      '他把纸条翻过来，背面只写了三个字，别回头。',
      '你不是说，这次肯定来得及吗？',
      '先别急。你把刚才那句话，再慢慢地说一遍。',
      '我本来以为，到了这里，就能看见海了。',
      '小林只是笑了笑，什么也没有说。',
      '就这么定了，明天见！',
      '那辆车后来怎么样了？你倒是说呀！']
