"""Store 24-bit audio and derive a 16-bit local playback copy."""
import io,wave
import numpy as np
def pcm(x,depth,rate=24000):
    f=io.BytesIO()
    with wave.open(f,'wb')as wav:
        wav.setnchannels(1)
        wav.setframerate(rate)
        wav.setsampwidth(depth)
        wav.writeframes(x)
    return f.getvalue()
def encode(y,rate):
    scale=.92/np.max(abs(y))
    b=np.rint(y*scale*(2.**31)).astype('<i4').view('u1').reshape(-1,4)[:,1:]
    return pcm(b.tobytes(),3,rate)
def preview(d):
    with wave.open(io.BytesIO(d),'rb')as wav:
        rate=wav.getframerate()
        if wav.getsampwidth()!=3 or wav.getnchannels()!=1:raise ValueError('invalid preview format')
        b=wav.readframes(wav.getnframes())
    y=np.frombuffer(b,np.uint8).reshape(-1,3)
    raw=y[:,1:].tobytes()
    x=np.frombuffer(raw,'<i2').astype(float)/32768.
    peak=np.max(abs(x[:len(x)//160*160].reshape(160,-1)),axis=1)**.62
    return pcm(raw,2,rate),peak.tolist()
