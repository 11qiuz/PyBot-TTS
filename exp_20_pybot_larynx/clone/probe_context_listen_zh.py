"""Render two fresh Mandarin lines from text only, for a final identity listen.

Run from the repository root after the C-stage decision, e.g.

    python -m exp_20_pybot_larynx.clone.probe_context_listen_zh --candidate none
    python -m exp_20_pybot_larynx.clone.probe_context_listen_zh --candidate bznsyp-context \\
        --direction exp_20_pybot_larynx/samples/bznsyp_context_wide/context_direction.json

The candidate applies one generic spectral-shape direction per syllable-context class,
scaled by a single speaker gain taken from the three enrollment clips. Nothing here is
fitted to the target lines, and no recording of them exists in this repository, so the
outputs can only be judged by ear.
"""
from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from exp_20_pybot_larynx.clone import probe_zh_final_coverage as cov
from exp_20_pybot_larynx.clone.probe_sparkle_control_swap import TRAIN

# Two lines that appear nowhere in the 30-clip development set nor in any prior probe.
LINES = (
    ("line1", "你要不要赌一把，反正输了也不亏。"),
    ("line2", "笑到最后的人，才配拿到面具。"),
)


def table_from_direction(direction, gain):
    table = {}
    for key, anchor in direction.items():
        shape = np.asarray(anchor, dtype=float)
        corr = np.zeros((3, len(cov.FREQ)))
        hz = np.geomspace(250, 4500, shape.shape[0])
        for i in range(3):
            corr[i] = gain * np.interp(cov.FREQ, hz, shape[i]) / cov.DB
        corr[:, cov.BAND] -= corr[:, cov.BAND].mean(axis=1, keepdims=True)
        table[key] = (np.clip(corr, -6 / cov.DB, 6 / cov.DB), 999)
    return table


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--candidate", choices=("none", "bznsyp-context"), required=True)
    ap.add_argument("--direction", type=Path)
    ap.add_argument("--gain", type=float, default=1.0)
    ap.add_argument("--out", type=Path, default=cov.EXP_DIR / "samples" / "context_listen_zh")
    args = ap.parse_args()
    if args.candidate == "bznsyp-context" and args.direction is None:
        raise SystemExit("--direction is required for the calibrated candidate")

    clips = {c.uid: c for c in cov.load_clips(cov.DEMO / "sparkle_manifest.json")}
    enroll = [clips[uid] for uid in TRAIN]
    profile = cov.extract_clone_profile([cov._rms_norm(c.wav) for c in enroll], name="花火", profile_id="listen")
    kb = cov.AcousticKnowledgeStage7.load(cov.STAGE7_KNOWLEDGE_PATH)
    base = cov.load_base_speaker_profile()
    phase = cov.load_speaker_assets_v15()["glottal_bank"].coherent_phasor
    table = None
    if args.candidate == "bznsyp-context":
        table = table_from_direction(json.loads(args.direction.read_text(encoding="utf8")), args.gain)

    args.out.mkdir(parents=True, exist_ok=True)
    report = dict(candidate=args.candidate, gain=args.gain, enrollment=list(TRAIN), rows=[])
    for uid, text in LINES:
        clip = cov.Clip(uid, 0, text, np.empty(0))
        ctrl, spans, settings, v10 = cov.plan(clip, profile, kb, base, phase)
        waves = {"v10": v10}
        if table is not None:
            edited = cov.residual_control(ctrl, spans, table)
            cov.check_controls(ctrl, edited)
            waves["candidate"] = cov.synthesize_larynx_v2(edited, **settings)
            assert len(waves["candidate"]) == len(v10)
        # Same loudness reference for both versions of a line, so only spectral shape differs.
        levels = cov.listen_levels(waves)
        for name, wav in levels.items():
            path = args.out / f"{uid}_{name}.wav"
            wavfile.write(path, cov.SR, (np.clip(wav, -1, 1) * 32767).astype(np.int16))
            report["rows"].append(dict(uid=uid, text=text, version=name, path=str(path),
                                       seconds=round(len(wav) / cov.SR, 3),
                                       seed=zlib.crc32(text.encode()) % 1_000_000))
        print(uid, text, {k: round(len(v) / cov.SR, 3) for k, v in waves.items()}, flush=True)
    (args.out / "render.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
