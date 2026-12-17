"""Estimate the smooth excess source phase from *aggregate* harmonic statistics.

Only applies to one native voice. Sign convention and phase delay are arbitrary.
The fit matches relative harmonic phases, never a reference waveform.
"""
from __future__ import annotations

import argparse,json
import numpy as np
from scipy.optimize import least_squares
from . import OUT
from .measure import write_report


def profile(n,bias,lift,roll):
    return bias+lift*np.exp(-.5*((n-2.)/.43)**2)-roll/(1.+np.exp((5.65-n)/.58))


def fit(label="E10c_texture_dev",out="phase_fit"):
    data = json.loads((OUT/(label+".json")).read_text(encoding="utf8"))
    i = data["columns"].index("pulse")
    k = np.arange(2,11)
    rows = [data["partial_phase"][str(j)] for j in k]
    # The phase table already compensates for inversion of the reference.
    angles = np.array([v["angle"][0]-v["angle"][i] for v in rows])
    mass = np.array([min(v["strength"][0],v["strength"][i]) for v in rows])
    # At near-zero resultant length the mean direction is uninformative.
    # Do not fit it even if a noisy high harmonic has a very large error.
    confidence = mass.copy()
    mass[mass<.10] = 0.
    weight = np.sqrt(mass)
    def errors(params):
        changes = profile(k,*params)-k*profile(1.,*params)
        delta = np.angle(np.exp(1j*(changes-angles)))
        return np.r_[delta*weight,.27*params[1],.18*params[2]]
    result = least_squares(errors,[.73,.2,.45],bounds=([0.,-.5,-.95],[1.5,.65,.95]))
    base = errors(np.zeros(3))[:-2]
    new = errors(result.x)[:-2]
    def score(v):
        return np.sqrt((v@v)/mass.sum())
    residual = np.angle(np.exp(1j*(profile(k,*result.x)-k*profile(1.,*result.x)-angles)))
    summary = dict(input=label,polarities="invert observed reference",harmonics=k,
                   old_radians=score(base),new_radians=score(new),fit=result.x,confidence=confidence,retained=mass>0,
                   measured=angles,residual=residual)
    write_report(out+".json",summary)
    print("fit",result.x.round(4),"observed moment errors in rad",score(base),score(new))
    return summary


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--label",default="E10c_texture_dev")
    ap.add_argument("--out",default="phase_fit")
    a = ap.parse_args()
    fit(a.label,a.out)
