"""Opt-in, reference-conditioned Mandarin electronic voice.

Synthesis uses only text, the TRAIN trajectory bank and the speaker's own
enrollment parameters. There are no teacher assets or evaluation dependencies.
Run as a module with --help to see the text-to-WAV command.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, replace
import hashlib
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import resample_poly

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone.audio_io import _read_wav_bytes_raw
from exp_20_pybot_larynx.clone.profile import log_env_to_mel_dct
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env, synthesize_larynx_v2
from .zh_p9_trajectory import Settings, controls, save, _silence
from .zh_p9_trajectory_phase import contribution, average
from .zh_p9_trajectory_index import VOICE, Voice, unpack
from .zh_p9_trajectory_cadence import Cadence, close_voicing, phonation, pitch_factor
from .zh_p9_trajectory_match import DB, FREQ, Voiced, Unvoiced, rms_db, shape

_DEFAULT = Settings(rhythm=.45,pitch_range=1.17,pitch_mix=.30,duration_mix=.36,gain_mix=.24,
                    emphasis=1.35,pronunciation_weight=1.,bridge=True)
_PROFILE = "p9-enrollment-2"


def base_sample(voice,count):
    return unpack(voice.frames[np.linspace(0,len(voice.frames)-1,count).astype(int)])


def _analyze(wave):
    env, pitch, v, bap = analyze_true_harmonic_env(wave)
    return np.column_stack((np.where(v,pitch,0.),rms_db(env),bap,log_env_to_mel_dct(env,n_dim=64)))


@dataclass(frozen=True)
class Enrollment:
    frames: np.ndarray
    phasor: np.ndarray
    digest: str

    def __post_init__(self):
        f = self.frames
        if (f.ndim != 2 or f.shape[1] != 72 or len(f)<40 or f.dtype.kind != "f"
                or not np.isfinite(f).all() or (f[:,0]<0).any() or (f[:,0]>900).any()
                or np.count_nonzero((f[:,0]>60) & (f[:,1]>-77)) < 30
                or np.any((f[:,2:8]<0) | (f[:,2:8]>1.001)) or np.max(np.abs(f[:,8:])) > 500.
                or np.min(f[:,1]) < -160. or np.max(f[:,1]) > 12.
                or self.phasor.shape != (513,) or self.phasor.dtype.kind not in ("f","c")
                or not np.allclose(abs(self.phasor),1.,atol=1e-5)
                or len(self.digest) != 64 or any(c not in "0123456789abcdef" for c in self.digest)):
            raise ValueError("Invalid enrollment data or insufficient voiced speech")

    @classmethod
    def from_files(cls, refs):
        paths = [Path(p) for p in refs]
        if not paths:
            raise ValueError("At least one Mandarin reference WAV is required")
        frames, phase = [], []
        digest = hashlib.sha256()
        for path in paths:
            raw = path.read_bytes()
            digest.update(hashlib.sha256(raw).digest())
            x, sr, _ = _read_wav_bytes_raw(raw)
            if not 8000 <= sr <= 96000:
                raise ValueError(f"Expected a WAV between 8 and 96 kHz: {path.name}")
            x = x[:30*sr]
            if not np.isfinite(x).all() or len(x) < .12*sr or np.max(np.abs(x)) < 1e-5:
                raise ValueError(f"Reference audio is short, silent or invalid: {path.name}")
            if sr != SR:
                x = resample_poly(x,SR,sr)
            # Share a single pitch/voicing analysis with the phase estimator.
            clip = _analyze(x)
            phase.append(contribution(x,clip,limit=max(24,80//len(paths))))
            if frames:
                # A non-speech frame prevents sequence matches across WAVs.
                frames.append(_silence(1))
            frames.append(clip)
        # Make fresh and serialized profiles follow exactly the same signal path.
        signal = np.concatenate(frames).astype(np.float32).astype(np.float64)
        return cls(signal,average(phase),digest.hexdigest())

    def write(self,path):
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as file:
            np.savez(file,schema=_PROFILE,frames=self.frames.astype(np.float32),
                     phasor=self.phasor,digest=self.digest)

    @classmethod
    def read(cls,path):
        with np.load(path,allow_pickle=False) as z:
            if str(z["schema"]) != _PROFILE:
                raise ValueError("Unknown Mandarin enrollment format")
            frames = z["frames"]
            if frames.dtype != np.float32:
                raise ValueError("Expected float32 Mandarin control parameters")
            return cls(frames.astype(np.float64),z["phasor"],str(z["digest"]))


@dataclass(frozen=True)
class Articulation:
    release: float = 2.5
    sibilant: float = -1.2
    protect: float = .58
    transition: float = .75
    tone: float = 1.
    phase: float = .73
    contrast: float = .86
    dynamics: float = -.15
    breath: float = .025
    formants: float = .0
    sonorants: float = .0
    calibrate: float = 1.
    closure: float = 1.


def _masks(utt,sonorants=0.):
    n = len(utt.control.voiced)
    stop = np.zeros(n)
    obstruent = np.zeros(n)
    sibilant = np.zeros(n)
    transition = np.zeros(n)
    for u,(start,onset,end) in zip(utt.units,utt.spans):
        o = u["onset"]
        pos = np.linspace(0.,1.,end-onset)
        if o in ("m","n","l","r"):
            transition[start:onset] = sonorants
            transition[onset:end] = sonorants*np.exp(-6.*pos)
        if o in ("b","p","d","t","g","k"):
            stop[start:onset] = 1.
            obstruent[start:onset] = 1.
            transition[onset:end] = np.exp(-4.*pos)
        if o in ("z","c","zh","ch","j","q","h","f","s","sh","x"):
            obstruent[start:onset] = 1.
            if o in ("sh","s","x","zh","ch","j","q"):
                sibilant[start:onset] = 1.
            transition[onset:end] = .55*np.exp(-7.*pos)
    return stop,obstruent,sibilant,transition


def _accent(utt,out,hz):
    offset = np.zeros(len(out.voiced))
    for u,(_,s,r) in zip(utt.units,utt.spans):
        pos = np.linspace(0.,1.,r-s)
        f = out.f0_hz[s:r]
        if u["tone"] == 3 and np.any(f>60):
            st = 12*np.log2(np.median(f[f>60])/hz)
            offset[s:r] -= np.clip(st+1.6,0.,2.8)*(.46+.54*np.sin(np.pi*pos))
        if u["tone"] == 2:
            offset[s:r] += .56*(pos-.4)
    return gaussian_filter1d(offset,2.)


class MandarinVoice:
    """Reuse a loaded voice and an in-memory speaker profile for multiple texts."""
    def __init__(self,voice,enrollment,*,settings=_DEFAULT,articulation=Articulation()):
        self.voice = voice
        self.settings = settings
        self.art = articulation
        self.phasor = enrollment.phasor
        ref = enrollment.frames
        self.cadence = Cadence.measure(ref)
        self.voiced = Voiced(base_sample(voice,19000),ref)
        self.unvoiced = Unvoiced(base_sample(voice,24000),ref)
        self.pitch_hz = float(np.median(ref[ref[:,0]>60,0]))
        self.excursion = pitch_factor(ref, self.voiced.pitch_scale)

    def convert(self,utt):
        a = self.art
        src = utt.control
        out = src.copy()
        stop,obs,sib,transition = _masks(utt,a.sonorants)
        self.voiced.apply(src,out,gaussian_filter1d(transition,1.8)*a.transition,a.formants)
        phonation(utt,out,self.pitch_hz)
        self.unvoiced.apply(src,out)
        f0 = out.f0_hz
        f0 *= np.exp2(_accent(utt,out,self.voiced.hz)*a.tone/12.)
        f0[out.voiced] = np.clip(f0[out.voiced],59.,490.)
        # Preserve high-frequency release cues without copying any source waveform.
        uv = ~src.voiced
        level = rms_db(out.log_env)
        target = shape(out.log_env)
        weight = gaussian_filter1d(.9*stop+.17*obs,.92).clip(0,1)*a.protect
        band = np.interp(FREQ,[0,420,1300,3800,6500,10500],[.2,.35,.8,1.,1.,.4])
        target[uv] += weight[uv,None]*band*(shape(src.log_env[uv])-target[uv])
        rise = gaussian_filter1d(stop*uv*np.clip((rms_db(src.log_env)+52.)/12.,0.,1.),.72)
        level += rise*a.release+sib*uv*a.sibilant
        target += a.contrast*(target-gaussian_filter1d(target,5.,axis=1))
        level += np.clip((level+24.)/7.,-2.,1.5)*a.dynamics
        out.log_env[:] = target+DB*(level-rms_db(target))[:,None]
        out.bap[out.voiced,:3] = np.clip(out.bap[out.voiced,:3]+a.breath*np.array([.6,1.,1.]),.004,.70)
        if a.calibrate:
            v = out.voiced
            scale = 1. + a.calibrate*(self.excursion - 1.)
            f0[v] = np.clip(self.voiced.hz*(f0[v]/self.voiced.hz)**scale, 60., 490.)
        close_voicing(out, level, a.closure)
        return out

    def synthesize(self,text,*,seed=2026,rate=1.):
        cfg = replace(self.settings,rate=rate)
        utt = controls(self.voice,text,cfg,cadence=self.cadence)
        ctrl = self.convert(utt)
        return synthesize_larynx_v2(ctrl,seed=seed,coherent_phasor=self.phasor,
                                    coh_mix=self.art.phase,uv_level_boost_db=.35)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--voice",type=Path,default=VOICE)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--ref",type=Path,nargs="+")
    group.add_argument("--profile",type=Path)
    parser.add_argument("--save-profile",type=Path)
    parser.add_argument("--text",required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--rate",type=float,default=1.)
    parser.add_argument("--seed",type=int,default=2026)
    args = parser.parse_args()
    if args.out.exists() or (args.save_profile and args.save_profile.exists()):
        parser.error("Choose new output paths")
    if args.save_profile and args.out.resolve()==args.save_profile.resolve():
        parser.error("Profile and WAV paths must be different")
    voice = Voice(args.voice)
    profile = Enrollment.read(args.profile) if args.profile else Enrollment.from_files(args.ref)
    model = MandarinVoice(voice,profile)
    x = model.synthesize(args.text,rate=args.rate,seed=args.seed)
    save(args.out,x)
    if args.save_profile:
        profile.write(args.save_profile)


if __name__ == "__main__":
    main()
