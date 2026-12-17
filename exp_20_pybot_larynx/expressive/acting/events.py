"""Nonverbal events synthesized on the actor's control clock. No sample playback."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.ndimage import gaussian_filter1d

from exp_20_pybot_larynx import HOP, N_BAP, N_BINS
from exp_20_pybot_larynx.larynx.synth import LarynxControl, cep_to_log_env

from .phonation import DB, HZ, log_rms


def silence(n):
    return LarynxControl(np.zeros(n),np.zeros(n,bool),np.full((n,N_BINS),-16.),
                         np.full((n,N_BAP),.99),n_samples=n*HOP)


def _normalize(env):
    return env-log_rms(env)[:,None]


@dataclass(frozen=True)
class Resonances:
    """Unit-energy median spectral shapes from a speaker's vowel and frication tables."""
    f0: float
    relaxed: np.ndarray
    open: np.ndarray
    smile: np.ndarray
    closed: np.ndarray
    turbulence: np.ndarray
    opening_path: np.ndarray
    humming: np.ndarray
    friction: np.ndarray

    @classmethod
    def from_knowledge(cls,kb):
        def path(k):
            item = (kb.on_only if k in ("h","m","n","sh","x") else kb.fin_f).get(k)
            if item is None:
                item = kb.fin_f["a"]
            env = cep_to_log_env(np.median(item.cep,axis=0))
            return _normalize(env)
        def shape(k):
            e = path(k)
            return np.median(e[1:-1],axis=0)
        relaxed = .54*shape("e")+.18*shape("o")+.28*shape("a")
        smiling = .37*shape("i")+.40*shape("a")+.23*shape("e")
        open_mouth = .82*shape("a")+.18*relaxed
        closed = .44*shape("en")+.14*shape("i")+.14*shape("m")+.28*relaxed
        turbulent = gaussian_filter1d(.64*shape("h")+.36*relaxed,6.)
        curve = .71*path("a")+.29*path("e")
        curve -= np.median(curve[1:-1],axis=0)
        humming = .35*shape("n")+.31*shape("m")+.34*path("en")[-3]
        friction = gaussian_filter1d(.57*shape("sh")+.34*shape("x")+.09*shape("v"),3.)
        return cls(float(kb.speaker_f0_med_hz),relaxed,open_mouth,smiling,closed,turbulent,
                   np.clip(curve,-9.*DB,9.*DB),humming,friction)

    def move(self,phase):
        """Median opening/closing around the middle vowel, at arbitrary speeds."""
        table = self.opening_path
        x = np.clip(phase,0.,1.)*(len(table)-1)
        k = np.minimum(x.astype(int),len(table)-2)
        return table[k]+(table[k+1]-table[k])*(x-k)[:,None]


def _bell(t,center,width):
    return np.exp(-.5*((t-center)/width)**2)


def _flow_noise(t,rng):
    knots = np.linspace(0.,1.,max(4,round(len(t)/9)))
    return np.interp(t,knots,rng.normal(size=len(knots)))


def event_control(kind: str, voice: Resonances, *, seed: int, intensity: float,
                  duration_ms: float = 0., air: float = 1., context: str = "") -> LarynxControl:
    """Make one new pressure and voicing trajectory for this event."""
    if kind=="pause":
        return silence(max(1,round(duration_ms/5)))
    typical = {"breath":271., "refill":332., "gasp":239., "catch":289., "sob":935., "whimper":1660.,
               "sigh":846., "exhale":358., "pant":389., "laugh":1025., "chuckle":455.}
    if kind not in typical:
        raise ValueError(f"Unsupported vocal gesture {kind}")
    rng = np.random.default_rng(seed)
    length = typical[kind]*(rng.uniform(.74,1.26) if kind=="laugh" else rng.uniform(.88,1.13))
    if kind in ("breath","refill","gasp"):
        length *= 1.12-.22*air
    n = max(10,round((duration_ms or length)/5))
    if intensity<=0:
        return silence(n)
    t = (np.arange(n)+.5)/n
    breeze = _flow_noise(t,rng)
    width = np.zeros(n)
    glottis = np.zeros(n)
    trajectory = np.zeros(n)
    smile = np.zeros(n)
    closed = np.zeros(n)
    level = np.full(n,-70.)
    amplitude = np.zeros(n)
    offset = float(np.clip(10*math.log10(max(.05,intensity)/.85),-13,2.3))
    rough = False
    phase = np.full(n,.5)
    color = np.zeros(n)
    laugh = kind in ("laugh","chuckle")

    if kind in ("breath","refill","gasp","catch","exhale","pant"):
        sudden = kind in ("gasp","catch")
        out = kind=="exhale"
        apex = (.24 if sudden else .34 if out else .57) + rng.normal(0,.04)
        rise = np.clip(t/apex,0.,1.)
        fall = np.clip((1.-t)/(1.-apex),0.,1.)
        amplitude = np.sin(.5*np.pi*rise)**1.8 * np.sin(.5*np.pi*fall)**1.65
        if sudden:
            amplitude *= np.exp(-1.9*np.maximum(0,t-apex))
        if kind=="pant":
            # Organic exhale-then-inhale panting cycle rather than two broadband noise blasts.
            p_out = _bell(t,.24,.105)
            p_in = _bell(t,.70,.125)
            amplitude = p_out + .72*p_in
            width = np.clip(.24+.58*p_out+.34*p_in+.06*breeze,0.,1.)
        else:
            width = np.clip(.18+.60*amplitude+.07*breeze+.09*sudden,0.,1.)
        if kind=="gasp":
            # Crisp startled ingressive intake ending in a clean glottal arrest.
            amplitude *= 1. - .82*np.clip((t-.74)/.18,0.,1.)**1.6
        closed = .35*(1.-width)
        level[:] = {"breath":-44.2, "refill":-44.8,"gasp":-39.2,"catch":-38.5,
                    "exhale":-41.2, "pant":-40.2}[kind]
        if kind=="catch":
            # An inward choke has a low onset and an abrupt, pinched phonation
            # near the end. Leave time for the noisy intake before constriction.
            close = rng.uniform(.53,.68)
            glottis = .86*_bell(t,close,.115)
            amplitude = .41*_bell(t,.35,.176) + .70*glottis
            amplitude *= 1.-.79*_bell(t,close+.137,.032)
            closed = .83*glottis+.20*t
            trajectory = .9+2.9*t+2.36*_bell(t,close,.095)+.58*breeze
            level += 5.5*glottis
    elif kind=="sigh":
        # Soft, breathy human sigh: brief /h/ onset -> gentle falling breathy voicing -> silky long exhale.
        release = rng.uniform(.16,.24)
        width = .24+.48*_bell(t,.30,.24)
        glottis = rng.uniform(.46,.62)*_bell(t,release,rng.uniform(.065,.092))
        trajectory = rng.uniform(1.8,3.2)+1.8*_bell(t,.08,.07)-13.5*t+.35*breeze
        amplitude = (1.-np.exp(-12*t))*(1.-t)**1.75
        closed = .20*t + .12*glottis
        phase = .10+.80*t**.75
        level[:] = -32.2-5.8*t
    elif kind in ("sob","whimper"):
        # Recognizable human sob/whimper: crisp unvoiced double inward sniff-gasps
        # separated by brief quiet holds, followed by fragile closed-mouth downward whimper.
        long = kind=="whimper"
        rough = True
        sec = t*n*.005
        tremor = (rng.uniform(2.5,3.8)*sec+.18*breeze)*2*np.pi
        shake = .65*np.sin(tremor)+.35*np.sin(.63*tremor+1.0)
        if not long:
            # Double sharp unvoiced inward sniff/gasp (0.10, 0.25) -> silent catch -> fragile breaking cry (0.42..0.76)
            sniff1 = _bell(t,rng.uniform(.09,.13),.030)
            sniff2 = _bell(t,rng.uniform(.23,.28),.026)
            cry_c = rng.uniform(.50,.56)
            cry = _bell(t,cry_c,.115) * (1.-.78*_bell(t,cry_c+.025,.020))
            tail_w = _bell(t,rng.uniform(.78,.84),.055)
            amplitude = .55*sniff1 + .62*sniff2 + .92*cry + .32*tail_w
            glottis = np.clip(.76*cry + .48*tail_w, 0., 1.)
            cry_prog = np.clip((t-(cry_c-.16))/.42, 0., 1.)
            trajectory = (rng.uniform(3.2,4.8) - 5.2*cry_prog**1.15
                          + (.45+.65*cry_prog)*shake + .45*breeze)
            width = .10 + .22*sniff1 + .26*sniff2 + .24*cry
            closed = .58 + .26*cry + .18*(1.-cry)
            phase = .15 + .55*cry_prog
            level[:] = -28.8
        else:
            # Whimper: 3 soft muffled closed-mouth cries separated by sharp quiet inward sniffs.
            s1 = _bell(t,.08,.022)
            c1 = _bell(t,.22,.072)
            s2 = _bell(t,.39,.020)
            c2 = _bell(t,.54,.078) * (1.-.72*_bell(t,.56,.016))
            s3 = _bell(t,.71,.018)
            c3 = _bell(t,.84,.065)
            amplitude = .48*s1 + .95*c1 + .52*s2 + .82*c2 + .42*s3 + .52*c3
            glottis = np.clip(.78*c1 + .74*c2 + .64*c3, 0., 1.)
            trajectory = (rng.uniform(3.4,5.0) - 4.8*t**1.10
                          + 1.1*c1 - .4*c2 - 1.2*c3
                          + (.42+.60*t)*shake + .45*breeze)
            width = .08 + .20*(s1+s2+s3) + .20*(c1+c2+c3)
            closed = .65 + .22*(c1+c2+c3)
            phase = .15 + .65*t
            level[:] = -29.2
    elif laugh:
        from .laugh import bout
        short = kind=="chuckle"
        low_voice = float(np.clip((190.-voice.f0)/70.,0.,1.))
        amplitude,glottis,width,closed,smile,trajectory,phase,color = bout(
            t,breeze,rng,short=short,air=air,effort=intensity,low_voice=low_voice)
        level[:] = -28.4 if short else -23.2
    glottis = np.clip(glottis,0.,1.)
    v = (glottis>(.24 if laugh else .22))&(amplitude>(.025 if laugh else .07))
    f0 = np.where(v,np.clip(voice.f0*np.exp2(trajectory/12.),78.,432.),0.)
    # Interpolate in log magnitude and give oblique, moving noise jets a distinct filter.
    w_open = np.clip(width,0.,1.)
    tract = voice.relaxed + w_open[:,None]*(voice.open-voice.relaxed)
    tract += np.clip(smile,0.,.7)[:,None]*(voice.smile-voice.relaxed)
    tract += np.clip(closed,0.,.80)[:,None]*(voice.closed-voice.relaxed)
    if laugh or kind in ("sob","whimper","sigh"):
        tract += .65*voice.move(phase)
    breath = np.clip(1.-glottis,0.,1.)
    jet = np.clip(.62*breath + .04*breeze + .04*t,0.,.94)
    # Smooth unvoiced breath tract slightly so /h/ puffs and sigh/sniff air sound silky, not static.
    smooth_turb = gaussian_filter1d(voice.turbulence,3.2,mode="nearest")
    tract = (1.-jet[:,None])*tract+jet[:,None]*smooth_turb
    hp = np.interp(HZ,[0,160,480,950,2100,4000,7200,12000],[-24.,-14.,-5.5,-.5,.8,-.4,-3.8,-8.])
    tract += DB*breath[:,None]*hp
    tract += DB*(.45*breeze+.20*(t-.5))[:,None]*np.tanh((HZ-1700)/1550)
    if laugh:
        # Clean light modal vowel pulses alternating with silky /h/ aspiration puffs.
        nose = np.clip(.16*closed - .14*w_open,0.,.12)*glottis
        tract += nose[:,None]*np.clip(voice.humming-voice.relaxed,-1.0,1.0)
        harmonic = HZ/np.maximum(f0[:,None],66.)
        tract += DB*glottis[:,None]*(.65*_bell(harmonic,2.0,.68)+.35*_bell(harmonic,1.,.52))
        tract += DB*np.interp(HZ,[0,250,600,1200,2200,4000,7000,10500],
                                  [.6,1.0,.9,.3,.5,-.9,-3.0,-6.2])
        tract += DB*breath[:,None]*(1.3*_bell(HZ,1650.,780.)+.5*_bell(HZ,3500.,1350.))
        tract += DB*color[:,None]*(1.2*_bell(HZ,1550.,520.)-1.0*_bell(HZ,650.,240.))
    elif kind in ("sob","whimper"):
        # Closed-mouth nasal warmth on voiced whimpers + crisp audible sniff/gasp air on unvoiced intakes.
        tract += (.42*glottis)[:,None]*np.clip(voice.humming-voice.relaxed,-1.2,1.2)
        tract -= DB*(1.8+2.2*glottis[:,None])*np.clip((HZ-3200.)/2800.,0.,1.)
        tract += DB*breath[:,None]*(2.8*_bell(HZ,2400.,1100.)+1.8*_bell(HZ,4800.,1500.))
    elif kind=="sigh":
        # Soft breathy falling onset into silky, velvety open-mouth exhalation air.
        soft_tract = gaussian_filter1d(tract,3.0,axis=1,mode="nearest")
        tract = (1.-.75*breath[:,None])*tract + (.75*breath[:,None])*soft_tract
        tract += DB*(1.3*_bell(HZ,1100.,620.)
                     + breath[:,None]*np.interp(HZ,[0,200,700,1500,2600,4500,8000,12000],
                                                [-8.,-4.,-.5,.8,-.4,-5.2,-11.0,-15.]))
        tract += DB*(2.4*_bell(t,.20,.14))[:,None]*_bell(HZ,300.,170.)
    elif kind=="gasp":
        # Focused pharyngeal/oral ingressive intake without blowtorch white-noise hiss.
        tract = gaussian_filter1d(tract,2.6,axis=1,mode="nearest")
        tract += DB*np.interp(HZ,[0,220,750,1550,2500,4500,8000,12000],
                              [-15.,-8.5,-.5,1.8,.6,-5.5,-11.5,-15.])
    elif kind in ("breath","refill","exhale","pant"):
        # Intimate, silky studio breathing/panting: warm mid-air without harsh 3-6 kHz wind-mic hiss.
        tract = gaussian_filter1d(tract,3.2,axis=1,mode="nearest")
        tract += DB*np.interp(HZ,[0,200,700,1500,2600,4500,8000,12000],
                              [-16.,-9.,-2.,1.0,0.,-4.8,-10.5,-14.5])
    if context in ("hush","low","whisper","restrained"):
        level -= 2.8
    fade = np.sin(.5*np.pi*np.clip(np.minimum(t,1.-t)*n/4.,0.,1.))**2
    level += offset + .74*breeze + 20*np.log10(np.maximum(.00001,amplitude*fade))
    env = np.clip(_normalize(tract)+DB*level[:,None],-16.,3.)
    bap = np.full((n,N_BAP),.99)
    noise_floor = np.array([.09,.24,.44,.64,.80,.90])
    if laugh:
        noise_floor = np.array([.03,.08,.18,.34,.52,.72])
    elif kind=="sigh":
        noise_floor = np.array([.12,.30,.54,.74,.86,.94])
    bap_scale = np.array([.20,.42,.74,.95,1.,1.])
    bap[v] = np.sqrt(noise_floor**2 + (bap_scale*(1.-glottis[v,None]))**2*(1.-noise_floor**2))
    return LarynxControl(f0,v,env,np.clip(bap,.02,.995),
                          jitter_frac=.006+.004*breath+.005*rough+.002*laugh,
                          shimmer_frac=.030+.018*breath+.018*rough+.012*laugh,n_samples=n*HOP,
                          rd=np.clip(1.08+.62*breath+.06*breeze,.8,2.05))
