"""Compare the baseline and release clone on identical, prompt-disjoint WebUI inputs.

Run from the repository root with:
    python -m exp_20_pybot_larynx.clone.verify_studio_pairs <output-directory>
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
import zlib

import numpy as np

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone.verify_clone_melcd import (
    EXT_INDEX_PATH, MANIFEST_PATH, REPO_ROOT, _active_slice, _index_path, _read_wav, _rms_norm,
)
from exp_v5_eval.metrics import check_wav_sanity, compute_spectral_distances
from pybot_webui.engine import LarynxStudioEngine, encode_wav_bytes


@dataclass(frozen=True)
class Recording:
    uid: str
    text: str
    path: Path
    start: int | None = None
    stop: int | None = None


def recordings_by_speaker() -> dict[tuple[str, str], list[Recording]]:
    groups = defaultdict(list)
    english = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["english"]["utterances"]
    mandarin = json.loads(EXT_INDEX_PATH.read_text(encoding="utf-8"))["utterances"]
    for row in english:
        if row.get("text"):
            groups[("en", row["speaker"])].append(Recording(
                row["id"], row["text"], REPO_ROOT / "legacy" / row["path"],
            ))
    for row in mandarin:
        if row.get("text"):
            groups[("zh", row["speaker"])].append(Recording(
                row["id"], row["text"], _index_path(row["path"]),
                int(row["active_start"]), int(row["active_stop"]),
            ))
    return dict(groups)


def evaluation_sets(code_switches: bool) -> Iterator[tuple[str, str, list[Recording], list[Recording]]]:
    if code_switches:
        manifest_path = REPO_ROOT / "exp_20_pybot_larynx/crossling_data/sf_bilingual/manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        splits = defaultdict(list)
        for row in sorted(manifest["utterances"], key=lambda r: r["id"]):
            text = row["text"]
            if re.search(r"[A-Za-z]", text) and re.search(r"[\u3400-\u9fff]", text):
                splits[row["split"]].append(Recording(row["id"], text, REPO_ROOT / row["wav_path"]))
        yield "zh+en", manifest["speaker"], splits["train"][:3], splits["heldout"]
        return
    for (lang, speaker), recordings in sorted(recordings_by_speaker().items()):
        ordered = sorted(recordings, key=lambda r: r.uid)
        yield lang, speaker, ordered[:3], ordered[3:]


def run(output_dir: Path, *, code_switches: bool = False) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    eng = LarynxStudioEngine()
    eng.ensure_ready()
    rows = []
    prompt_ids = {}
    for lang, speaker, prompts, targets in evaluation_sets(code_switches):
        paths = [r.path.resolve() for r in prompts + targets]
        if len(prompts) != 3 or not targets or len(set(paths)) != len(paths):
            raise ValueError(f"Missing targets or repeated recordings for {speaker}")
        if {r.text.casefold().strip() for r in prompts} & {r.text.casefold().strip() for r in targets}:
            raise ValueError(f"Enrollment transcript repeated in targets for {speaker}")
        profile = eng.extract_and_save_clone_profile(
            speaker, [r.path.read_bytes() for r in prompts], profile_id=f"paired_{speaker}", save_to_disk=False,
        )
        prompt_ids[speaker] = [r.uid for r in prompts]
        for i, target in enumerate(targets):
            seed = zlib.crc32(target.text.encode("utf-8")) % 1000000
            params = {"clone_profile_id": profile.profile_id, "seed": seed, "imitation_strength": 0.90}
            ref = _rms_norm(_active_slice(_read_wav(target.path), target.start, target.stop), target_dbfs=-20.0)
            # Fixed before scoring. The SF example has an English word
            # ("AMAZON") between two Mandarin phrases.
            audition = target.uid == "com_SF_ce998" if code_switches else i == 4
            if audition:
                (output_dir / f"{target.uid}_ref.wav").write_bytes(encode_wav_bytes(ref))
            row = {"id": target.uid, "speaker": speaker, "lang": lang,
                   "text": target.text, "seed": seed, "audition": audition}
            order = ("baseline", "release") if i % 2 == 0 else ("release", "baseline")
            for preset in order:
                clip = eng.synthesize_segment(target.text, params, clip_id=target.uid, clone_ceiling=preset)
                wav = _rms_norm(_active_slice(clip.samples, None, None), target_dbfs=-20.0)
                scores = compute_spectral_distances(ref, wav, sr=SR)
                if not scores or not all(np.isfinite(list(scores.values()))):
                    raise ValueError(f"Undefined spectral distance for {speaker}/{target.uid}/{preset}")
                pcm = encode_wav_bytes(wav)
                row[preset] = {
                    **{k: round(float(v), 6) for k, v in scores.items()},
                    "sanity_ok": bool(check_wav_sanity(wav, SR, expected_sr=SR)["ok"]),
                    "sha256": hashlib.sha256(pcm).hexdigest(),
                }
                if audition:
                    (output_dir / f"{target.uid}_{preset}.wav").write_bytes(pcm)
            rows.append(row)
        print(f"{speaker}: {len(targets)} pairs", flush=True)
    report = {
        "engine_stage": eng.status_dict()["engine_stage"], "strength": 0.90,
        "reference_level_dbfs": -20, "prompt_ids": prompt_ids, "rows": rows,
    }
    (output_dir / "studio_pairs.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--code-switches", action="store_true",
                        help="Use the SF corpus's train/held-out split for natural ZH+EN speech.")
    args = parser.parse_args()
    run(args.output_dir, code_switches=args.code_switches)
