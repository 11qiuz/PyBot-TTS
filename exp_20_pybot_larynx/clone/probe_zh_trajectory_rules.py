"""Check where native Mandarin text-only control trajectories change in Studio."""
import argparse
from contextlib import ExitStack
import json
from unittest.mock import patch

import numpy as np

from exp_20_pybot_larynx.clone.probe_zh_context_trajectory import (
    EXP_DIR, SR, OUTPUT, _rms_norm, _active_slice, engine, crossling, get_splits, load_v15_index_cached,
    build_stage7_control, TrainingTrajectories, MODES, compute_spectral_distances, read_bznsyp_wav_24k, means,
)
from pybot_webui.presets import RULE_NAMES


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--modes", nargs="+", default=["studio", "norules", "neutral", "bare", "bare16", "barepower"])
    parser.add_argument("--count", type=int, default=12)
    args = parser.parse_args()
    _, dev, _ = get_splits()
    selected = [dev[i] for i in np.rint(np.linspace(0,len(dev)-1,args.count)).astype(int)]
    studio = engine.LarynxStudioEngine()
    studio.ensure_ready()
    bank = TrainingTrajectories()
    index = load_v15_index_cached()
    output = OUTPUT / "rules_dev"
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for uid in selected:
        item = index["train_utt_metas"][uid]
        scores = {}
        candidates = {}
        for name in args.modes:
            params = {}
            with ExitStack() as stack:
                if name in ("neutral", "bare", "bare16", "barepower"):
                    params.update(emotion_mode="neutral", emotion_intensity=0., auto_breath=False)
                if name in ("norules", "bare", "bare16","barepower"):
                    params["rules_enabled"] = {r:False for r in RULE_NAMES}
                if name in ("bare","bare16","barepower"):
                    stack.enter_context(patch.object(engine,"apply_voice_params",lambda ctrl,*a:ctrl))
                    stack.enter_context(patch.object(engine,"apply_timbre_synth",lambda ctrl,*a,**k:(ctrl,{})))
                if name in ("bare16","barepower"):
                    def replace(ctx, pitch, voice, knowledge, **kw):
                        base, log = build_stage7_control(ctx,pitch,voice,knowledge,**kw)
                        mode = MODES["power16" if name == "barepower" else "joint16"]
                        return bank.apply(ctx,base,mode), log
                    stack.enter_context(patch.object(crossling,"build_stage7_control",replace))
                candidates[name] = studio.synthesize_segment(item["text"],params,clip_id=uid).samples
        ref = _rms_norm(_active_slice(read_bznsyp_wav_24k(EXP_DIR.parent/"legacy"/item["wav_path"]),None,None))
        for name,wav in candidates.items():
            (output/f"{uid}_{name}.wav").write_bytes(engine.encode_wav_bytes(wav))
            scores[name] = compute_spectral_distances(ref,_rms_norm(_active_slice(wav,None,None)),sr=SR)["mel_lsd_db"]
        rows.append({"id":uid,"scores_db":scores})
        print(uid,{k:round(v,3) for k,v in scores.items()},flush=True)
    report = dict(rows=rows, means=means(rows))
    (output/"scores.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(report["means"],flush=True)


if __name__ == "__main__":
    run()
