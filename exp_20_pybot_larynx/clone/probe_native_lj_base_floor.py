"""Compare text-only native LJSpeech controls with same-recording C0 controls.

From the repository root, run
python -m exp_20_pybot_larynx.clone.probe_native_lj_base_floor
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from exp_20_pybot_larynx import EXP_DIR, REPO_ROOT, SR
from exp_20_pybot_larynx.clone.render_bilingual_id import render_c0
from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice, _read_wav, _rms_norm
from exp_20_pybot_larynx.crossling.en_stage10_renderer import build_stage10_en_control
from exp_20_pybot_larynx.crossling.knowledge_en_stage10 import get_en_stage10_knowledge
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from exp_v5_eval.metrics import compute_spectral_distances
from pybot_webui.presets import VoiceParams


MANIFEST = EXP_DIR / "crossling_data" / "ljspeech_s11" / "manifest.json"
OUTPUT = EXP_DIR / "samples" / "native_lj_base_floor" / "scores.json"
SEED = 20261129


def run(output: Path) -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    by_id = {u["id"]: u for u in manifest["utterances"]}
    heldout = sorted(manifest["heldout_ids"])
    assert len(heldout) == len(set(heldout)) == 30 and set(heldout).isdisjoint(manifest["train_ids"])
    positions = np.rint(np.linspace(0, len(heldout) - 1, 8)).astype(int)
    selected = [heldout[i] for i in positions]
    train_texts = {by_id[uid]["text"].strip().casefold() for uid in manifest["train_ids"]}

    bank = get_en_stage10_knowledge()
    if bank is None:
        raise FileNotFoundError("Missing native English acoustic bank")
    rows = []
    for index, uid in enumerate(selected):
        item = by_id[uid]
        assert item["split"] == "heldout" and item["text"].strip().casefold() not in train_texts
        seed = SEED + index
        control, _ = build_stage10_en_control(
            item["text"], bank.speaker_f0_med_hz, VoiceParams(seed=seed),
            en_kb=bank, project_to_zh_speaker=False, clone_target_profile=None,
        )
        native = synthesize_larynx_v2(control, seed=seed)
        native = _rms_norm(_active_slice(native, None, None), target_dbfs=-20)
        ref_path = REPO_ROOT / item["path"]
        real = _rms_norm(_active_slice(_read_wav(ref_path), None, None), target_dbfs=-20)
        c0 = _rms_norm(render_c0(real, seed), target_dbfs=-20)
        assert len(real) == len(c0)
        native_db = compute_spectral_distances(real, native, sr=SR)["mel_lsd_db"]
        c0_db = compute_spectral_distances(real, c0, sr=SR)["mel_lsd_db"]
        rows.append({
            "uid": uid,
            "text": item["text"],
            "seed": seed,
            "reference_input_sha256": hashlib.sha256(ref_path.read_bytes()).hexdigest(),
            "native_seconds": len(native) / SR,
            "real_seconds": len(real) / SR,
            "native_mel_lsd_db": native_db,
            "c0_mel_lsd_db": c0_db,
            "paired_gap_db": native_db - c0_db,
        })
        print(f"{uid}  native={native_db:.3f}  c0={c0_db:.3f}", flush=True)

    fields = ("native_mel_lsd_db", "c0_mel_lsd_db", "paired_gap_db")
    summary = {}
    for field in fields:
        values = [row[field] for row in rows]
        summary[field] = {"mean": float(np.mean(values)), "median": float(np.median(values))}
    result = {
        "bank": "native LJSpeech English acoustic and prosody bank; no donor, target profile, or Chinese projection",
        "bank_training_utterances": manifest["n_train"],
        "bank_median_f0_hz": float(bank.speaker_f0_med_hz),
        "selection": "8 evenly spaced sorted IDs from the 30 LJ050 held-out items; train/test IDs and selected transcripts checked",
        "renderer": "Both use synthesize_larynx_v2 with default arguments except the same seed per pair; no coherent phasor override, no subharmonics or UV boost",
        "scoring": "DTW-aligned, 40-band per-frame mean-centered Mel-LSD against the original PCM, active trimming and -20 dBFS normalization. C0 analyzes the trimmed reference with bap_scale=1 and follows its exact clock. Text uses only transcript and native bank.",
        "interpretation": "This measures acoustic reconstruction of one performance by one native speaker. It is not a listener score, a lower bound over renderers, or a clone-system score.",
        "summary": summary, "c0_better_count": sum(r["paired_gap_db"] > 0 for r in rows), "rows": rows,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args().output)
