"""Offline evaluation for P9 Phase 2C. Existing Phase 0 audio is read-only.

Run at the repository root with the same evaluation site as the P9 ladder.
The reference pool always uses the frozen 30 s tier. R1 uses new renders, never
the F5 teacher, target-specific banks, or neural speaker embeddings at synthesis.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import soundfile as sf

from .zh_nat_p6_bank import _read_24k_pcm, load_p6_zh_eval_texts, normalize_zh_cjk
from .zh_p9_ceiling_ladder import GATE_DIR, SR, STUDIO_SEED, _ScoringRig, _write_pcm24, bootstrap_ci
from .zh_p9_heldout import MANIFEST_PATH, OUT_ROOT, verify_heldout_manifest
from .zh_p9_phase2c import Mandarin2C
from .zh_p9_transport import correct_timbre, reference_shapes

ROOT = OUT_ROOT / "phase2c"
PRESETS = ("p8_full", "clean_traj")
ARMS = (*PRESETS, "p8_s65", "p8_s90_transport", "p8_s65_transport")
LIGHT = "p8_s65_light"


def _references(td):
    return [Path(row["wav"]) for row in td["ref_tiers"]["30s"]["clips"]]


def _corpus(name):
    dev, r1 = load_p6_zh_eval_texts()
    if ({uid for uid, _ in dev} & {uid for uid, _ in r1}
            or {normalize_zh_cjk(t) for _, t in dev} & {normalize_zh_cjk(t) for _, t in r1}):
        raise ValueError("ZH_DEV10 and ZH_R1_20 overlap")
    if len(dev) != 10 or len(r1) != 20:
        raise ValueError("Unexpected size for frozen text lists")
    return dev if name == "dev10" else r1


def _speakers(split):
    check = verify_heldout_manifest()
    if not check["ok"]:
        raise ValueError(check["errors"])
    targets = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["targets"]
    return {k: v for k, v in targets.items() if split == "all" or v["split"] == split}


def _source(corpus, speaker, preset, uid):
    if corpus == "dev10" and preset in PRESETS:
        return OUT_ROOT / "ladder_wavs" / "L6" / preset / speaker / "30s" / f"{uid}.wav"
    return ROOT / corpus / speaker / preset / f"{uid}.wav"


def _render_speaker(task):
    speaker, td, corpus, texts, candidates = task
    presets = [("p8_s65", "p8_full", 0.65)] if candidates else [(k, k, 0.90) for k in PRESETS]
    ref_paths = _references(td)
    pid = f"p9_l6_{speaker}_30s"
    model = Mandarin2C(ref_paths, policy=td["policy"], pid=pid)
    for key, preset, strength in presets:
        for i, (uid, text) in enumerate(texts):
            dest = _source(corpus, speaker, key, uid)
            if not dest.is_relative_to(ROOT):
                raise ValueError("Phase 0 audio is read-only")
            samples = model.source(text, preset=preset, strength=strength, seed=STUDIO_SEED + i)
            _write_pcm24(dest, samples)
        print(f"[2C] rendered {corpus} {speaker} {key} ({len(texts)})", flush=True)
    if candidates:
        _filter_speaker(speaker, model.pool, corpus, texts, light=False)


def _filter_speaker(speaker, pool, corpus, texts, *, light):
    filters = [(LIGHT, "p8_s65", .45)] if light else [
        ("p8_s90_transport", "p8_full", .70), ("p8_s65_transport", "p8_s65", .70)
    ]
    for key, source, amount in filters:
        elapsed = seconds = 0.0
        for uid, _ in texts:
            x, sr = sf.read(_source(corpus, speaker, source, uid))
            if sr != SR:
                raise ValueError(f"Unexpected sample rate: {sr}")
            started = time.perf_counter()
            y = correct_timbre(x, pool, amount=amount)
            elapsed += time.perf_counter() - started
            seconds += len(x) / SR
            _write_pcm24(_source(corpus, speaker, key, uid), y)
        print(f"[2C] {corpus} {speaker} {key} filter RTF={elapsed / seconds:.3f}", flush=True)


def render(speakers, corpus, workers, candidates):
    if corpus == "dev10" and not candidates:
        raise ValueError("Use the archived L6 waveforms for dev10")
    texts = _corpus(corpus)
    tasks = [(sp, td, corpus, texts, candidates) for sp, td in speakers.items()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(_render_speaker, tasks))


def _digest(files):
    """The ladder keys transcripts by pathname. Also key the cache file by content."""
    h = hashlib.sha256()
    for path in files:
        h.update(path.name.encode())
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def score(speakers, corpus, split, *, light=False):
    texts = _corpus(corpus)
    arms = (LIGHT,) if light else ARMS
    groups = {
        (sp, arm): [dict(id=uid, text=txt, wav=str(_source(corpus, sp, arm, uid)))
                    for uid, txt in texts]
        for sp in speakers for arm in arms
    }
    items = [(Path(r["wav"]), r["text"]) for rows in groups.values() for r in rows]
    fingerprint = _digest([p for p, _ in items])
    cache = ROOT / "asr" / f"{corpus}_{split}_{fingerprint[:24]}.json"
    rig = _ScoringRig(load_asr=True, asr_cache_path=cache)
    refs = [p for td in speakers.values() for p in _references(td)]
    rig.embed_both(refs[0])
    with ThreadPoolExecutor(max_workers=4) as pool:
        transcription = pool.submit(rig.transcribe_batch, items)
        paths = dict.fromkeys(refs + [p for p, _ in items])
        for _ in pool.map(rig.embed_both, paths):
            pass
        transcription.result()
    report = {
        "corpus": corpus, "split": split, "items_per_speaker": len(texts),
        "utterances_sha256": fingerprint, "refs_sha256": _digest(refs),
        "asr": f"Whisper large-v3-turbo {rig.jm.whisper_device} {rig.jm.whisper_compute_type}",
        "per_target": {},
    }
    for sp, td in speakers.items():
        metrics = {}
        for arm in arms:
            sc = rig.score_group(items=groups[sp, arm], ref_paths=_references(td))
            if sc["n"] != len(texts) or sc["cer"] is None:
                raise RuntimeError(f"Incomplete scoring for {sp}/{arm}")
            metrics[arm] = dict(ecapa=sc["ecapa_mean"], campp=sc["campplus_mean"], cer=sc["cer"])
        report["per_target"][sp] = {"split": td["split"], "arms": metrics}
        print(f"[2C] {sp} {metrics}", flush=True)
    suffix = "light" if light else "scores"
    path = ROOT / f"{corpus}_{split}_{suffix}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[2C] {path}", flush=True)


def _independent_references(speakers, texts):
    """Keep the enrollment and verification waveforms disjoint, including across IDs."""
    enrolled = {row["sha256"] for td in speakers.values() for row in td["ref_tiers"]["30s"]["clips"]}
    prompts = {normalize_zh_cjk(text) for _, text in texts}
    result = {}
    for sp, td in speakers.items():
        clips = td["eval_real"]
        if not clips or any(c["sha256"] in enrolled for c in clips):
            raise ValueError(f"Missing or overlapping evaluation clips for {sp}")
        for row in clips + td["ref_tiers"]["30s"]["clips"]:
            if normalize_zh_cjk(row.get("text") or "") in prompts:
                raise ValueError(f"Evaluation text in speaker audio for {sp}")
        result[sp] = [Path(c["wav"]) for c in clips]
    return result


def _audit_wave(path):
    x, sr = sf.read(path)
    if sr != SR or x.ndim != 1 or not np.isfinite(x).all() or not 0 < np.max(abs(x)) < .999:
        raise ValueError(f"Invalid audio: {path}")
    # Same drop counters as the P7 long-form audit (5 ms frames).
    frames = x[:len(x) // 120 * 120].reshape(-1, 120)
    db = 10 * np.log10(np.mean(frames**2, axis=1) + 1e-12)
    return [int(np.count_nonzero((db[:-lag] > -28) & (db[:-lag] - db[lag:] > threshold)))
            for lag, threshold in ((1, 18), (2, 24))]


def independent_audit():
    speakers = _speakers("heldout")
    texts = _corpus("r1")
    refs = _independent_references(speakers, texts)
    arms = (*ARMS, LIGHT)
    groups = {(sp, arm): [_source("r1", sp, arm, uid) for uid, _ in texts]
              for sp in speakers for arm in arms}
    files = [p for ps in refs.values() for p in ps] + [p for ps in groups.values() for p in ps]
    rig = _ScoringRig(load_asr=False)
    rig.embed_both(files[0])
    with ThreadPoolExecutor(max_workers=4) as pool:
        embeddings = dict(zip(files, pool.map(rig.embed_both, files)))
    result = {"eval_ref_counts": {sp: len(ps) for sp, ps in refs.items()},
              "audio_sha256": _digest(files), "per_target": {}}
    for sp in speakers:
        result["per_target"][sp] = {}
        for arm in arms:
            paths = groups[sp, arm]
            drops = np.sum([_audit_wave(p) for p in paths], axis=0)
            metrics = {"drop18": int(drops[0]), "drop24": int(drops[1])}
            for idx, label in enumerate(("ecapa", "campp")):
                centers = np.stack([np.mean([embeddings[p][idx] for p in ps], axis=0)
                                    for ps in refs.values()])
                centers /= np.linalg.norm(centers, axis=1, keepdims=True)
                sim = np.stack([embeddings[p][idx] for p in paths]) @ centers.T
                target = list(refs).index(sp)
                metrics[label] = round(float(sim[:, target].mean()), 6)
                metrics[label + "_top1"] = int(np.count_nonzero(sim.argmax(axis=1) == target))
            result["per_target"][sp][arm] = metrics
    path = ROOT / "r1_independent.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"[2C] independent verification: {path}")


def archive():
    """Collect both comparisons only when their frozen references and audio still match."""
    def load(name):
        return json.loads((ROOT / f"{name}.json").read_text(encoding="utf-8"))

    report = {"schema": "p9-phase2c-v1", "corpora": {}}
    for corpus, split in (("dev10", "all"), ("r1", "heldout")):
        speakers = _speakers(split)
        texts = _corpus(corpus)
        tag = f"{corpus}_{split}"
        scores, light = load(tag + "_scores"), load(tag + "_light")
        hashes = {}
        ref_hash = _digest([p for td in speakers.values() for p in _references(td)])
        for run, arms in ((scores, ARMS), (light, (LIGHT,))):
            files = [_source(corpus, sp, arm, uid)
                     for sp in speakers for arm in arms for uid, _ in texts]
            current = _digest(files)
            if (current != run["utterances_sha256"] or run["asr"] != scores["asr"]
                    or run["refs_sha256"] != ref_hash
                    or run["items_per_speaker"] != len(texts)
                    or (run["corpus"], run["split"]) != (corpus, split)
                    or set(run["per_target"]) != set(speakers)):
                raise ValueError(f"Mismatched evaluation files for {tag}")
            hashes[",".join(arms)] = current
        scores["wave_groups_sha256"] = hashes
        del scores["utterances_sha256"]
        data = scores["per_target"]
        for sp, td in data.items():
            td["arms"].update(light["per_target"][sp]["arms"])
        scores["means"] = {}
        for group in ("all", "dev", "heldout"):
            rows = [td["arms"] for td in data.values() if group == "all" or td["split"] == group]
            if rows:
                scores["means"][group] = {
                    k: {m: round(float(np.mean([r[k][m] for r in rows])), 6)
                        for m in ("ecapa", "campp", "cer")} for k in (*ARMS, LIGHT)
                }
        scores["paired_95ci_light_minus_p8"] = {
            m: bootstrap_ci([r["arms"][LIGHT][m] - r["arms"]["p8_full"][m]
                             for r in data.values()]) for m in ("ecapa", "campp", "cer")
        }
        report["corpora"][corpus] = scores
    speakers = _speakers("heldout")
    texts = _corpus("r1")
    audit = load("r1_independent")
    refs = _independent_references(speakers, texts)
    audit_files = [p for ps in refs.values() for p in ps] + [
        _source("r1", sp, arm, uid) for sp in speakers for arm in (*ARMS, LIGHT) for uid, _ in texts
    ]
    if _digest(audit_files) != audit["audio_sha256"]:
        raise ValueError("Independent verification inputs changed")
    report["r1_independent"] = audit
    GATE_DIR.mkdir(parents=True, exist_ok=True)
    out = GATE_DIR / "p9_phase2c.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["render", "candidates", "score", "light", "audit", "archive"])
    parser.add_argument("--corpus", choices=["dev10", "r1"], default="r1")
    parser.add_argument("--split", choices=["dev", "heldout", "all"], default="heldout")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.action == "archive":
        archive()
        return
    if args.action == "audit":
        independent_audit()
        return
    speakers = _speakers(args.split)
    if args.action == "score":
        score(speakers, args.corpus, args.split)
    elif args.action == "light":
        texts = _corpus(args.corpus)
        for sp, td in speakers.items():
            pool = reference_shapes(_read_24k_pcm(p)[0] for p in _references(td))
            _filter_speaker(sp, pool, args.corpus, texts, light=True)
        score(speakers, args.corpus, args.split, light=True)
    else:
        render(speakers, args.corpus, args.workers, args.action == "candidates")


if __name__ == "__main__":
    main()
