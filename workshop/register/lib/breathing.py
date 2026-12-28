"""Five-clip registration. Breathing."""

from __future__ import annotations
from decoder import DF, GRID, env_level, gauss, logpower
from speaker import Profile, toshape

from common import *

from pressure import *

from perf import characterize

from perf import Performer

from release import estimate as ending

from release import End

from scipy.fft import dct

from scipy.fft import idct

from dataclasses import dataclass

def islands(mask, join=1):
    pos = np.flatnonzero(mask)
    return [] if not len(pos) else np.split(pos, np.flatnonzero(np.diff(pos) > join) + 1)

def coarse(x, n):
    c = dct(x, norm='ortho')
    c[n:] = 0.0
    return idct(c, norm='ortho')

@dataclass
class Intake:
    seconds: float
    relative: float
    shape: np.ndarray
    slope: np.ndarray
    confidence: float
    instances: int

def inspiration(s):
    a = gauss(env_level(s.db), 1.45)
    a -= np.percentile(a, 90.0)
    w = toshape(s.db)
    active = s.f0 > 0
    events = []
    for t in islands(a > -34.0, join=2):
        if t[0] < 6 or t[-1] >= len(a) - 6 or active[t].mean() > 0.055:
            continue
        if not (16 <= len(t) <= 87 and -30.0 < np.max(a[t]) < -12.5):
            continue
        if not (active[:t[0]].any() and active[t[-1]:].any()):
            continue
        if max(min(a[max(t[0] - 8, 0):t[0]]), min(a[t[-1] + 1:t[-1] + 9])) > -35.0:
            continue
        low = levelof(w[t, :10]) + logpower(DF)
        high = levelof(w[t, 53:]) + logpower(DF)
        if np.median(low) > -4.5 or np.median(high) > -1.15:
            continue
        first = w[t[:len(t) // 2]].mean(0)
        last = w[t[len(t) // 2:]].mean(0)
        shape = coarse(0.5 * (first + last), 17)
        slope = coarse(last - first, 8).clip(-6.0, 6.0)
        events.append((len(t) * 0.005, np.percentile(a[t], 92), shape, slope))
    if events:
        sec, rel, shape, slope = [np.mean(u, 0) for u in zip(*events)]
        return Intake(float(sec), float(rel), shape, slope, 0.95, len(events))
    shape = -22.0 + np.interp(GRID, [0, 290, 820, 1650, 2600, 4250, 6400, 8400, 12000], [-25, -14, -3, 0, -4, -2, -9, -10, -18])
    return Intake(0.185, -26.0, shape, np.zeros_like(GRID), 0.0, 0)

@dataclass
class Actor:
    profile: Profile
    role: Performer
    end: End
    air: Intake
    active_period: float
    register: float
    level_sd: float
    vu: float
    pause: float
    decline: float
    burst: float
    breath_run: float
    attack: float
    turns: int

def assess(s, k, nwords=None):
    l = env_level(s.db)
    l = gauss(l, 1.18)
    l -= np.percentile(l, 90)
    v = s.f0 > 0
    y = toshape(s.db)
    low = levelof(y[:, :24]) + logpower(DF)
    strong = v & (l > -20)
    end = ending(s)
    air = inspiration(s)
    role = characterize(s, k)
    parts = [t for t in islands(l > -33, join=20) if len(t) > 23 and v[t].sum() >= 8]
    if not parts:
        parts = [np.flatnonzero(strong)]
    total = sum((z[-1] + 1 - z[0] for z in parts)) * 0.005
    prompt_period = total / nwords if nwords else role.period
    tempo = 0.64 * role.period + 0.36 * np.clip(prompt_period, 0.117, 0.21)
    tempo = float(np.clip(tempo, 0.126, 0.199))
    pauses = np.array([(b[0] - a[-1] - 1) * 0.005 for a, b in zip(parts, parts[1:])])
    period = np.median(pauses) if len(pauses) else role.pause
    pause = float(np.clip(0.52 * period + 0.48 * role.pause, 0.25, 0.62))
    hz = s.f0[strong]
    register = float(np.clip(12 * np.log2(np.exp(np.mean(np.log(hz))) / k.hz), -2.0, 3.2))
    delta = []
    tail = []
    attacks = []
    for part in parts:
        core = part[(low[part] > -9.0) & (l[part] > -26)]
        if len(core) < 13:
            continue
        vv = core[v[core]]
        if not len(vv):
            continue
        delta.append(np.median(l[core[-12:]]) - np.median(l[core[:12]]))
        tail.append((core[-1] - vv[-1]) * 0.005)
        attacks.append((vv[0] - core[0]) * 0.005)
    frac = float(np.mean(v[l > -25.0]))
    burst = float(np.clip(0.24 + 0.66 * role.emotion + 0.18 * air.confidence, 0, 1))
    return Actor(k, role, end, air, tempo, register, float(np.std(l[strong])), frac, pause, float(np.mean(delta)) if delta else -6.0, burst, float(np.mean(tail)) if tail else 0.0, float(np.mean(attacks)) if attacks else 0.0, len(parts))
