"""Three constant windows and the supported source response for the 24 kHz carrier."""
import numpy as np
from scipy import fft
from frontdata import DATA
from functools import lru_cache
@lru_cache(None)
def constants():
    with np.load(DATA/'windows.npz',allow_pickle=False)as z:
        return {k:z[k]for k in z}
class windows:
    @staticmethod
    def hann(n,sym=False):
        if sym or n not in (720,480):raise ValueError('unexpected Hann window')
        return constants()['hann'+str(n)]
    @staticmethod
    def tukey(n,alpha):
        if n!=1024 or alpha!=.4:raise ValueError('unexpected pulse taper')
        return constants()['tukey']
def distribution():
    return constants()['response']
def fftconvolve(x,h,mode):
    if mode!='same' or x.ndim!=1 or h.ndim!=1:raise ValueError('unsupported filter')
    n=fft.next_fast_len(len(x)+len(h)-1,real=True)
    k=(len(h)-1)//2
    return fft.irfft(fft.rfft(x,n)*fft.rfft(h,n),n)[k:k+len(x)]
