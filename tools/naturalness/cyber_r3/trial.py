"""Offline control-only probes. None of these arms changes the runtime or default preset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .anchors import FORBIDDEN, record_audio
from .common import DEFAULT_OUT, SPEAKERS, SR, check_prompts, read, save, sha
from .physics import runs
from .replicate import SIZES
from .stages import control_path, corpus_rows, recadence, unpack

ARMS = ("Motion", "Timing", "Joint")
HZ = np.fft.rfftfreq(1024, 1.0 / SR)
DB = np.log(10.0) / 20.0


def log_rms(x):
    return 0.5 * np.log(np.maximum(np.mean(np.exp(2 * x), axis=1), 1e-30))


def motion(state, strength=1.0):
    """Restore a bounded, time-varying spectral contrast from the planner.

    Compare source and target on a common vocal-tract frequency axis. Remove both
    frame levels and the sentence-wide spectral bias before transferring detail.
    """
    from tools.naturalness.zh_p9_trajectory_match import interp

    source = state["Source"]
    result = state["BeforeStretch"].copy()
    active = source.voiced & result.voiced & (state["stop"] < 0.12)
    level = log_rms(result.log_env)
    active &= level > np.percentile(level, 92) - 25.0 * DB
    if active.sum() < 10:
        return result
    x = interp(source.log_env[active], HZ, state["axis"]).astype(np.float64)
    y = result.log_env[active]
    window = np.interp(HZ, [0.0, 300.0, 600.0, 3000.0, 4200.0, 12000.0], [0.0, 0.0, 1.0, 1.0, 0.0, 0.0])
    # Discard harmonic ripple. Limit changes before restoring the original broadband RMS.
    diff = gaussian_filter1d(x - y, 3.0, axis=1)
    diff -= np.average(diff, axis=1, weights=window)[:, None]
    diff -= np.median(diff, axis=0)
    edit = np.zeros_like(result.log_env)
    edit[active] = (strength * 3.0 * DB) * np.tanh(diff / (7.0 * DB)) * window
    # Do not transfer articulation across an unvoiced gap.
    for span in runs(active, 1):
        edit[span] = gaussian_filter1d(edit[span], 0.8, axis=0, mode="nearest")
    changed = y + edit[active]
    result.log_env[active] = changed + (level[active] - log_rms(changed))[:, None]
    return result


def timing_positions(core, pause, target_length, vowel_stretch, pause_stretch):
    """Interpolate only inside eligible intervals and preserve every other frame exactly."""
    if np.any(core & pause):
        raise ValueError("The voiced and pause masks must be disjoint")
    spans = sorted(
        [(s.start, s.stop, (s.stop - s.start) * (vowel_stretch - 1.0)) for s in runs(core, 10)]
        + [(s.start, s.stop, (s.stop - s.start) * (pause_stretch - 1.0)) for s in runs(pause, 16)]
    )
    if not spans:
        if target_length != len(core):
            raise ValueError("No safe interval for the requested length")
        return np.arange(len(core), dtype=float)
    # Round cumulative changes to avoid accumulating one rounding error per syllable.
    changes = np.rint(np.cumsum([e[2] for e in spans])).astype(int)
    adjust = target_length - len(core) - int(changes[-1])
    if abs(adjust) > 1:
        raise ValueError("Clock and stop-safe region lengths disagree")
    changes[-1] += adjust
    segments = []
    cursor = 0
    for (a, b, _), shift in zip(spans, np.diff(np.r_[0, changes])):
        if b - a + shift < 2:
            raise ValueError("Interval would collapse")
        segments.extend((np.arange(cursor, a, dtype=float), np.linspace(a, b - 1, b - a + shift)))
        cursor = b
    positions = np.concatenate([*segments, np.arange(cursor, len(core), dtype=float)])
    if len(positions) != target_length or np.any(np.diff(positions) <= 0):
        raise ValueError("Invalid local clock")
    return positions


def timing(ctrl, state, baseline):
    from exp_20_pybot_larynx.larynx.synth import retime

    kw = state["stretch"]
    if not kw or len(ctrl.voiced) < 24:
        return ctrl.copy()
    stop, trans = state["stop"], state["transition"]
    # Match the production selection of stable 50 ms vowel cores and 80 ms internal pauses.
    level = log_rms(ctrl.log_env) / DB
    p92 = np.percentile(level, 92)
    core = ctrl.voiced & (trans < 0.22) & (stop < 0.12)
    pause = (~ctrl.voiced) & (stop < 0.10) & (level < p92 - kw["sil_thresh_db"])
    speech = np.flatnonzero(level > p92 - 30.0)
    if len(speech) >= 2:
        pause[: speech[0]] = False
        pause[speech[-1] :] = False
    else:
        pause[:] = False
    pos = timing_positions(core, pause, len(baseline.voiced), kw["vowel_stretch"], kw["pause_stretch"])
    result = retime(ctrl, pos, baseline.n_samples)
    # Avoid even a log/exp round trip on exact F0 samples.
    fixed = pos == np.floor(pos)
    result.f0_hz[fixed] = ctrl.f0_hz[pos[fixed].astype(int)]
    return result


def run(out, names, followup=False, half_motion=False):
    from pybot_cyber_larynx import CyberLarynx, NaturalV4Config, RenderConfig
    import exp27_cadence_vc  # noqa: F401

    renderer = CyberLarynx(
        RenderConfig(
            mode="harmonic",
            wide_glottal=True,
            natural_v3=True,
            natural_v4=True,
            nat_v4_cfg=NaturalV4Config.for_speech(),
        )
    )
    data = corpus_rows(out)
    for name in names:
        recorded = {(r["sp"], r["uid"]): r["sha256"] for r in read(out / f"replay_{name}.json")}
        arms = ("Light",) if followup else ARMS
        if half_motion:
            arms = ("HalfMotion",)
        if followup and name == "dev10":
            arms += ("Rebuilt",)
        groups = {f"{name}_{k}": [] for k in arms}
        for sp in SPEAKERS:
            for idx, row in enumerate(r for r in data[name] if r["sp"] == sp):
                uid = row["uid"]
                path = control_path(out, name, sp, uid)
                if recorded[sp, uid] != sha(path):
                    raise ValueError(f"Control checksum mismatch {path}")
                state, _ = unpack(path, row["sha256"])
                before = state["BeforeStretch"]
                base = recadence(before, state)
                edited = motion(state, 0.5 if followup or half_motion else 1.0)
                if half_motion:
                    variants = [recadence(edited, state)]
                elif followup:
                    variants = [timing(edited, state, base)]
                    if name == "dev10":
                        variants.append(base)
                else:
                    variants = [
                        recadence(edited, state),
                        timing(before, state, base),
                        timing(edited, state, base),
                    ]
                for arm, ctrl in zip(arms, variants, strict=True):
                    if len(ctrl.voiced) != len(base.voiced):
                        raise ValueError(f"Duration mismatch for {sp} {uid} {arm}")
                    result = renderer.render(ctrl, mode="harmonic", seed=2026 + idx)
                    if len(result.wav) != row["frames"]:
                        raise ValueError("Duration mismatch against the archived waveform")
                    record_audio(
                        out, groups, f"{name}_{arm}", sp, uid, result.wav, row["text"], seed=2026 + idx
                    )
            print(name, sp, "complete", flush=True)
        if FORBIDDEN.intersection(sys.modules):
            raise RuntimeError("Judges loaded in trial renderer")
        for rows in groups.values():
            check_prompts(rows, SIZES[name])
        prefix = "half" if half_motion else ("followup" if followup else "trial")
        save(out / f"{prefix}_{name}.json", groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--sets", nargs="+", choices=SIZES, default=["dev10"])
    option = parser.add_mutually_exclusive_group()
    option.add_argument(
        "--followup", action="store_true", help="Render the fixed half-strength joint probe"
    )
    option.add_argument("--half-motion", action="store_true", help="Half strength without changing timing")
    args = parser.parse_args()
    run(args.out, args.sets, args.followup, args.half_motion)
