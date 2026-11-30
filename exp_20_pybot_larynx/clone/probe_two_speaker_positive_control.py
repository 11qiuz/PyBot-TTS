"""Per-sentence V10 features for the two-reader positive control.

Both readers share one protocol: rime boundaries from the same Stage-7 plan, reading
keys (onset, final, tone), and one pause definition. Each sentence's V10 is built with
a profile that excludes that sentence, so real-minus-V10 has the same meaning in
enrollment and in held sentences.

    python -m exp_20_pybot_larynx.clone.probe_two_speaker_positive_control
    python -m exp_20_pybot_larynx.clone.probe_two_speaker_positive_eval
"""
from __future__ import annotations

import json

import numpy as np

from exp_20_pybot_larynx.clone import probe_zh_final_coverage as cov
from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice, _read_wav, _rms_norm
from exp_20_pybot_larynx.clone.verify_studio_pairs import recordings_by_speaker

SPEAKERS = ("SSB0502", "SSB1593")
LADDER = (12, 8, 5, 3)
REPEATS = 8
PAUSE_MS, BREAK_LEVEL = 25.0, 1
BRANCHES = ("v10", "self", "wrong", "shuffled", "oracle")
OUTPUT = cov.EXP_DIR / "samples" / "two_speaker_positive_control"


def load_speakers():
    recs = recordings_by_speaker()
    out = {}
    for name in SPEAKERS:
        rows = [cov.Clip(r.uid, 0, r.text, _active_slice(_read_wav(r.path), r.start, r.stop))
                for r in recs[("zh", name)]]
        assert len({c.uid for c in rows}) == len(rows)
        out[name] = rows
    return out


def boundary_flags(spans):
    """Text-only boundary per syllable under the one shared pause definition."""
    flags = []
    for i, sp in enumerate(spans):
        nxt = spans[i + 1] if i + 1 < len(spans) else None
        flags.append(nxt is None or sp.pause_after_ms >= PAUSE_MS or sp.prosodic_break >= BREAK_LEVEL)
    return flags


def analyse_sentence(clip, profile, kb, base, phase):
    ctrl, spans, _, v10 = cov.plan(clip, profile, kb, base, phase)
    flags = boundary_flags(spans)
    natural = cov.analyse(clip.wav)
    emitted = cov.analyse(v10)
    matches = cov.matched_frames(natural, emitted, ctrl, spans)
    real_shape, v10_shape = cov.frame_shape(natural[0]), cov.frame_shape(emitted[0])
    tokens = []
    for sp, r, t in matches:
        phase_u = (t - sp.split_fr + .5) / max(1, sp.end_fr - sp.split_fr)
        use = (phase_u >= .35) & (phase_u <= .65)
        r, t = r[use], t[use]
        if len(t) < 3 or len(np.unique(r)) < 3:
            continue
        tokens.append(dict(index=int(sp.index), key=(sp.onset, sp.final, int(sp.tone)), final=sp.final,
                           tone=int(sp.tone), boundary=bool(flags[sp.index]), frames=int(len(t)),
                           real=real_shape[r].mean(axis=0), v10=v10_shape[t].mean(axis=0)))
    return dict(tokens=tokens, boundary_frac=float(np.mean(flags)) if flags else 0.0)


def run():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows_by = load_speakers()
    kb = cov.AcousticKnowledgeStage7.load(cov.STAGE7_KNOWLEDGE_PATH)
    base = cov.load_base_speaker_profile()
    phase = cov.load_speaker_assets_v15()["glottal_bank"].coherent_phasor
    cache = {}
    for name, rows in rows_by.items():
        for c in rows:
            others = [x.wav for x in rows if x.uid != c.uid]
            prof = cov.extract_clone_profile([_rms_norm(w) for w in others], name=name, profile_id="nc")
            got = analyse_sentence(c, prof, kb, base, phase)
            cache[f"{name}/{c.uid}"] = dict(
                speaker=name, uid=c.uid, text=c.text, boundary_frac=got["boundary_frac"],
                tokens=[dict(index=t["index"], key=list(t["key"]), final=t["final"], tone=t["tone"],
                             boundary=t["boundary"], frames=t["frames"],
                             real=t["real"].tolist(), v10=t["v10"].tolist())
                        for t in got["tokens"]])
            print(name, c.uid, len(got["tokens"]), flush=True)
    (OUTPUT / "features.json").write_text(json.dumps(cache, ensure_ascii=False), encoding="utf8")
    print("cached", len(cache), flush=True)


if __name__ == "__main__":
    run()
