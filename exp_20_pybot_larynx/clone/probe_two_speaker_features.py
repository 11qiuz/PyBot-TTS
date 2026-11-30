"""Cache per-sentence V10 features for the two-reader positive control.

Separated from the evaluation so the expensive plan/render pass runs once:

    python -m exp_20_pybot_larynx.clone.probe_two_speaker_features
"""
from __future__ import annotations

import json

from exp_20_pybot_larynx.clone import probe_zh_final_coverage as cov
from exp_20_pybot_larynx.clone import probe_two_speaker_positive_control as P


def run():
    P.OUTPUT.mkdir(parents=True, exist_ok=True)
    rows_by = P.load_speakers()
    kb = cov.AcousticKnowledgeStage7.load(cov.STAGE7_KNOWLEDGE_PATH)
    base = cov.load_base_speaker_profile()
    phase = cov.load_speaker_assets_v15()["glottal_bank"].coherent_phasor
    cache = {}
    for name, rows in rows_by.items():
        for c in rows:
            others = [x.wav for x in rows if x.uid != c.uid]
            prof = cov.extract_clone_profile([cov._rms_norm(w) for w in others], name=name, profile_id="nc")
            got = P.analyse_sentence(c, prof, kb, base, phase)
            cache[f"{name}/{c.uid}"] = dict(
                speaker=name, uid=c.uid, text=c.text, boundary_frac=got["boundary_frac"],
                tokens=[dict(index=t["index"], key=list(t["key"]), final=t["final"], tone=t["tone"],
                             boundary=t["boundary"], frames=t["frames"],
                             real=t["real"].tolist(), v10=t["v10"].tolist())
                        for t in got["tokens"]])
            print(name, c.uid, len(got["tokens"]), flush=True)
    (P.OUTPUT / "features.json").write_text(json.dumps(cache, ensure_ascii=False), encoding="utf8")
    print("cached", len(cache), "sentences", flush=True)


if __name__ == "__main__":
    run()
