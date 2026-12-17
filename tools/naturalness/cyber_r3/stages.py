"""Locate changes in articulation with the same v4 renderer. Offline development use only."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

from .anchors import FORBIDDEN, record_audio
from .common import DEFAULT_OUT, SPEAKERS, check_prompts, load_manifest, save, sha
from .replicate import SIZES, groups_for

FIELDS = (
    "f0_hz",
    "voiced",
    "log_env",
    "bap",
    "glottal_tilt_db_per_oct",
    "jitter_frac",
    "shimmer_frac",
    "rd",
)
STAGES = ("Source", "Converted", "BeforeStretch")
SCHEMA = 1


def capture(studio, voice, text, idx):
    """Observe the public speech path once, copying controls before any later mutations."""
    import exp27_cadence_vc as cadence
    from pybot_cyber_larynx.clone import _masks

    m30 = studio.clone_engine._v4_profiles[voice.name].m30
    model = m30.base_h["model"]
    convert, stretch = model.convert, cadence._stretch_stop_safe
    state = {"axis": m30.vd.axis.copy(), "stretch": {}}

    def observe(u, *args, **kwargs):
        if "Source" in state:
            raise ValueError("Multiple conversion stages")
        state["Source"] = u.control.copy()
        state["stop"], _, _, state["transition"] = _masks(u, 0.55)
        ctrl = convert(u, *args, **kwargs)
        state["Converted"] = ctrl.copy()
        return ctrl

    def stretch_tap(ctrl, transition, stop, **kwargs):
        if "BeforeStretch" in state:
            raise ValueError("Multiple cadence stages")
        state.update(
            BeforeStretch=ctrl.copy(), transition=transition.copy(), stop=stop.copy(), stretch=kwargs
        )
        return stretch(ctrl, transition, stop, **kwargs)

    with patch.object(model, "convert", observe), patch.object(cadence, "_stretch_stop_safe", stretch_tap):
        result = studio.speak(text, voice=voice, preset="max_likeness", seed_idx=idx)
    if result.meta["engine"] != "cyber_larynx_v4":
        raise ValueError("Unexpected rendering path")
    state.setdefault("BeforeStretch", result.ctrl.copy())
    if len({len(state[k].voiced) for k in STAGES}) != 1:
        raise ValueError("Controls must share the pre-cadence frame clock")
    return state, result.wav


def recadence(ctrl, state):
    if not state["stretch"]:
        return ctrl.copy()
    from exp27_cadence_vc import _stretch_stop_safe

    return _stretch_stop_safe(ctrl, state["transition"], state["stop"], **state["stretch"])


def pack(path, state, key, corr):
    data = dict(
        schema=SCHEMA,
        key=key,
        corr=corr,
        axis=state["axis"],
        stop=state["stop"],
        transition=state["transition"],
        **state["stretch"],
    )
    for stage in STAGES:
        c = state[stage]
        data.update({stage + "_" + f: getattr(c, f) for f in FIELDS})
        data[stage + "_n_samples"] = -1 if c.n_samples is None else c.n_samples
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez(tmp, **data)
    tmp.replace(path)


def unpack(path, key):
    from pybot_cyber_larynx.core import LarynxControl

    with np.load(path, allow_pickle=False) as data:
        if int(data["schema"]) != SCHEMA or str(data["key"]) != key:
            raise ValueError(f"Stale control file {path}")
        state = {k: data[k] for k in ("axis", "stop", "transition")}
        state["stretch"] = {
            k: float(data[k]) for k in ("vowel_stretch", "pause_stretch", "sil_thresh_db") if k in data
        }
        for stage in STAGES:
            n = int(data[stage + "_n_samples"])
            state[stage] = LarynxControl(
                **{f: data[stage + "_" + f] for f in FIELDS}, n_samples=n if n >= 0 else None
            )
        return state, float(data["corr"])


def control_path(out, name, sp, uid):
    return out / "controls" / name / f"{sp}_{uid}.npz"


def corpus_rows(out):
    data = load_manifest(out)
    rep = groups_for(out, ["replication.json"])
    return {"dev10": data["CyberV4"], **{n: rep[f"{n}_CyberV4"] for n in SIZES if n != "dev10"}}


def compare(x, y, threshold=None):
    if len(x) != len(y):
        raise ValueError(f"Duration mismatch: {len(x)} vs {len(y)}")
    corr = float(np.corrcoef(x, y)[0, 1])
    if not np.isfinite(corr) or (threshold is not None and corr < threshold):
        raise ValueError(f"Control replay mismatch ({corr})")
    return corr


def run(out, names):
    from pybot_cyber_larynx import CyberLarynxStudio

    studio = CyberLarynxStudio()
    import soundfile as sf

    data = corpus_rows(out)
    for name in names:
        groups = {f"{name}_{s}": [] for s in STAGES if not (name == "dev10" and s == "Source")}
        if name != "dev10":
            groups[f"{name}_Rebuilt"] = []
        report = []
        for sp in SPEAKERS:
            voice = studio.enroll_dev(sp)
            for i, row in enumerate(r for r in data[name] if r["sp"] == sp):
                uid, text, key = row["uid"], row["text"], row["sha256"]
                path = control_path(out, name, sp, uid)
                ref = sf.read(out / row["wav"])[0]
                raw = None
                if not path.exists() or name != "dev10":
                    state, raw = capture(studio, voice, text, i)
                    pack(path, state, key, compare(raw, ref))
                state, corr = unpack(path, key)

                def render(ctrl):
                    return studio.clone_engine.larynx.render(ctrl, mode="harmonic", seed=2026 + i).wav

                before = state["BeforeStretch"]
                baseline = render(recadence(before, state))
                if name != "dev10":
                    # Keep a paired baseline even if numerics differ from the historical render.
                    record_audio(out, groups, f"{name}_Rebuilt", sp, uid, baseline, text, seed=2026 + i)
                report.append(
                    dict(
                        sp=sp,
                        uid=uid,
                        corr=corr,
                        replay=compare(baseline, ref),
                        replay_vs_current=compare(baseline, raw if raw is not None else ref, 0.99999),
                        stretch=state["stretch"],
                        sha256=sha(path),
                    )
                )
                for stage in STAGES:
                    group = f"{name}_{stage}"
                    if group in groups:
                        wave = (
                            baseline
                            if stage == "BeforeStretch" and not state["stretch"]
                            else render(state[stage])
                        )
                        record_audio(out, groups, group, sp, uid, wave, text, seed=2026 + i)
            print(name, sp, "min replay correlation", min(v["replay"] for v in report), flush=True)
        for rows in groups.values():
            check_prompts(rows, SIZES[name])
        if FORBIDDEN.intersection(sys.modules):
            raise RuntimeError("Judges loaded in synthesis process")
        save(out / f"replay_{name}.json", report)
        save(out / f"stages_{name}.json", groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--sets", nargs="+", choices=SIZES, default=list(SIZES))
    args = parser.parse_args()
    run(args.out, args.sets)
