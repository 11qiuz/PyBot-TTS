"""Fit paired full Stage 10 acoustic banks and exchange them under one English front end."""

from __future__ import annotations

import argparse
from collections import defaultdict
from difflib import SequenceMatcher
import pickle
from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from exp_20_pybot_larynx import HOP
from exp_20_pybot_larynx.clone import bilingual_id_common as data
from exp_20_pybot_larynx.clone.probe_arctic_label_bank import (
    category,
    LabelClockMismatch,
    read_lab,
)
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import (
    load_json,
    write_json,
)
from exp_20_pybot_larynx.clone.probe_timbre_coupling_cross import (
    PhoneCapture,
    aligned_carriers,
    cross_text_vowels,
    summarize,
)
from exp_20_pybot_larynx.clone.probe_timbre_coupling_native import (
    axis_position,
    real_centers,
    lock_shape,
    mel_contour,
    paired_rms,
)
from exp_20_pybot_larynx.clone.probe_c0_vowel_controls import write_listening_wavs
from exp_20_pybot_larynx.clone.synthesize_arctic_phone import synthesize
from exp_20_pybot_larynx.clone.verify_clone_melcd import _rms_norm
from exp_20_pybot_larynx.crossling import en_stage10_renderer as english
from exp_20_pybot_larynx.crossling.align_en_stage10 import _extract_utt_tokens
from exp_20_pybot_larynx.crossling.build_knowledge_en_stage10 import (
    build_knowledge_en_stage10,
)
from exp_20_pybot_larynx.crossling.en_frontend_v2 import plan_en_v2
from exp_20_pybot_larynx.crossling.en_articulation import VOWEL_IPAS
from exp_20_pybot_larynx.crossling.knowledge_en_stage10 import (
    AcousticKnowledgeEnStage10,
)
from exp_20_pybot_larynx.larynx.synth_v2 import (
    analyze_true_harmonic_env,
    synthesize_larynx_v2,
)

SAMPLES = data.OUT.parent
OUT = SAMPLES / "timbre_coupling_matched"
READERS = data.SPEAKERS


def token_doc(speaker, sid, text, plan, common, bounds, wav, path):
    env, f0, voiced, bap = analyze_true_harmonic_env(wav, bap_scale=0.5)
    good = voiced & (f0 > 50)
    wanted = [bounds[p] for p in common]
    rec = dict(
        id=sid,
        speaker=speaker,
        wav_path=path,
        text=text,
        clean_text=plan["text"],
        is_question=plan["is_question"],
        trim_s0=0,
        trim_s1=len(wav),
        plan_words=plan["words"],
        plan_phones=[plan["phones"][i] for i in common],
        feats=SimpleNamespace(log_env=env, f0_hz=f0, voiced=voiced),
        bap6=bap,
        wav=wav,
        utt_f0_med=np.median(f0[good]),
        utt_log_ref=np.median(env[good, 1:257].mean(1)),
        utt_voiced_db=env[good].mean() * (20 / np.log(10)),
    )
    doc = _extract_utt_tokens(
        rec, [(lo, (lo + hi) // 2, hi) for lo, hi in wanted], include_full_frames=False
    )
    return doc


def train():
    OUT.mkdir(exist_ok=True)
    split = data.load_split()
    items = data.by_key(data.load_manifest())
    docs = {s: [] for s in READERS}
    selected, skipped = [], []
    for sid in split["enroll_indices"]:
        text = items["bdl", sid]["text"]
        assert text == items["rms", sid]["text"]
        plan = plan_en_v2(text)
        phones = [category(p["ipa"]) for p in plan["phones"]]
        audio, maps = {}, {}
        for speaker in READERS:
            wav = data.read_wav_24k(data.REPO / items[speaker, sid]["path"])
            try:
                labels = read_lab(speaker, sid, len(wav))
            except LabelClockMismatch:
                break
            matches = SequenceMatcher(
                a=phones, b=[v[0] for v in labels], autojunk=False
            ).get_matching_blocks()
            maps[speaker] = {
                a + j: labels[b + j][1:]
                for a, b, n in matches
                for j in range(n)
                if labels[b + j][2] - labels[b + j][1] >= 3
                and labels[b + j][2] * HOP <= len(wav)
            }
            audio[speaker] = wav
        if len(maps) < 2:
            skipped.append((sid, "published label duration differs from one recording"))
            continue
        common = sorted(set(maps["bdl"]) & set(maps["rms"]))
        if len(common) < max(5, len(phones) * 0.60):
            skipped.append((sid, "insufficient matched phone positions"))
            continue
        both = {
            s: token_doc(
                s, sid, text, plan, common, maps[s], audio[s], items[s, sid]["path"]
            )
            for s in READERS
        }
        for a, b in zip(both["bdl"]["phones"], both["rms"]["phones"], strict=True):
            assert a["phone_idx"] == b["phone_idx"] and a["ipa"] == b["ipa"]
            a["purity_ok"] = b["purity_ok"] = a["purity_ok"] and b["purity_ok"]
        for s in READERS:
            docs[s].append(both[s])
        selected.append(dict(id=sid, common=len(common), phones=len(phones)))
        if len(selected) % 20 == 0:
            print("training pairs extracted", len(selected), flush=True)
    summaries = {}
    with TemporaryDirectory() as tmp:
        for s in READERS:
            pieces = docs[s]
            total_sil = sum(v["sil_cnt"] for v in pieces)
            payload = dict(
                tokens=[t for u in pieces for t in u["phones"]],
                train_ids=[v["id"] for v in pieces],
                heldout_ids=split["test_indices"],
                n_utts=len(pieces),
                speaker_f0_med_hz=np.median([v["utt_f0_med"] for v in pieces]),
                ref_log_amp=np.median([v["utt_log_ref"] for v in pieces]),
                sil_cep64=sum(v["sil_cep"] * v["sil_cnt"] for v in pieces) / total_sil,
                sil_bap6=sum(v["sil_bap"] * v["sil_cnt"] for v in pieces) / total_sil,
            )
            path = Path(tmp) / f"{s}.pkl"
            path.write_bytes(pickle.dumps(payload, protocol=4))
            summaries[s] = build_knowledge_en_stage10(
                path, OUT / f"bank_{s}.npz", OUT / f"bank_{s}.json"
            )
    for key in (
        "n_train_utts",
        "n_train_tokens",
        "n_strict_tokens",
        "ridge_counts",
        "medoid_counts",
    ):
        assert summaries["bdl"][key] == summaries["rms"][key], key
    write_json(
        OUT / "training.json",
        dict(
            requested=split["enroll_indices"],
            selected=selected,
            skipped=skipped,
            summaries=summaries,
            protocol="Include every pair from the original 200 enrollment texts with label clocks consistent in both readers and at least 60% / 5 common matched phones. Each included phone must match the same plan position in both readings and last at least three frames. Same token identities, contexts, common purity flags and full Stage10 builder/selection/thresholds. Complete-recording clocks; original published per-reader boundaries and full-recording 24-kHz true-harmonic analysis. No fresh test recordings or text used to train either bank.",
        ),
    )


def capture_banks(studio, item, banks):
    controls, raw_inputs = {}, {}
    builder = english.build_en_stage10_control
    canonical = {}
    for target in READERS:
        synthesize(item["text"], target, studio=studio)
        canonical[target] = (
            studio.control.copy(),
            studio.options.copy(),
            studio.clip,
            tuple(studio.spans),
        )
    same_spans = canonical["bdl"][3]
    assert canonical["rms"][3] == same_spans
    for src in READERS:
        for target in READERS:
            raw_phones = []

            def swap(plans, pitch, voiced, knowledge, **kwargs):
                lj, diag = builder(plans, pitch, voiced, knowledge, **kwargs)
                alt, _ = builder(plans, pitch, voiced, banks[src], **kwargs)
                for p in plans:
                    if not p.get("is_pause"):
                        raw_phones.append(
                            (p["ipa"], alt.log_env[p["start_fr"] : p["end_fr"]].copy())
                        )
                return lock_shape(lj, alt), diag

            with patch.object(english, "build_en_stage10_control", swap):
                synthesize(item["text"], target, studio=studio)
            assert tuple(studio.spans) == same_spans
            ctrl = studio.control.copy()
            controls[src, target] = ctrl
            if target == READERS[0]:
                raw = canonical[READERS[0]][0].copy()
                for sp, (phone, shape) in zip(same_spans, raw_phones, strict=True):
                    assert sp.phone == phone and len(shape) == sp.end - sp.start
                    raw.log_env[sp.start : sp.end] = shape
                raw_inputs[src] = raw
            else:
                for sp, (phone, shape) in zip(same_spans, raw_phones, strict=True):
                    assert sp.phone == phone and np.array_equal(
                        shape, raw_inputs[src].log_env[sp.start : sp.end]
                    )
    return canonical, raw_inputs, controls


def vowel_effects(diffs, measured, spans):
    frames = np.flatnonzero(measured)
    tokens = defaultdict(list)
    for s in spans:
        if s.phone not in VOWEL_IPAS:
            continue
        bounds = np.linspace(s.start, s.end, 4)
        bins = [(frames >= a) & (frames < b) for a, b in zip(bounds[:-1], bounds[1:])]
        if min(z.sum() for z in bins) < 2:
            continue
        tokens[s.phone].append(
            {k: np.stack([v[z].mean(0) for z in bins]) for k, v in diffs.items()}
        )
    return {
        p: {k: np.mean([v[k] for v in obs], 0) for k in obs[0]}
        for p, obs in tokens.items()
    }


def evaluate_once(studio, item, banks, centers, save):
    sid = item["sentence"]
    canonical, raw_inputs, controls = capture_banks(studio, item, banks)
    ref = {
        s: _rms_norm(
            data.active_region(
                data.read_wav_24k(
                    SAMPLES / "arctic_fresh_texts" / "recordings" / f"{s}_{sid}.wav"
                )
            ),
            target_dbfs=-20,
        )
        for s in READERS
    }
    positions, stats, folds = {}, [], []
    for carrier in READERS:
        perf, settings, clip, spans = canonical[carrier]
        area = np.zeros(len(perf.voiced), bool)
        for sp in spans:
            area[sp.start : sp.end] = True
        real_ctrl, common, active = aligned_carriers(clip, perf, ref)
        measured = perf.voiced & common & area
        full = perf.voiced & active & area

        def replay(ctrl):
            return synthesize_larynx_v2(lock_shape(perf, ctrl), **settings)

        sound = {f"in_{s}": replay(raw_inputs[s]) for s in READERS}
        sound.update({f"out_{s}_{t}": replay(c) for (s, t), c in controls.items()})
        sound.update({f"measured_{s}": replay(real_ctrl[s]) for s in READERS})
        pos = {k: axis_position(v, centers) for k, v in sound.items()}
        positions[carrier] = pos
        effects = summarize(
            {s: {t: pos[f"out_{s}_{t}"] for t in READERS} for s in READERS}
        )
        score = dict(
            out_target_axis=effects["target_shift"],
            out_bank_axis=effects["carrier_shift"],
            out_interaction=effects["interaction"],
            in_bank_axis=pos["in_rms"] - pos["in_bdl"],
            aligned_real_axis=pos["measured_rms"] - pos["measured_bdl"],
        )
        spectra = {k: mel_contour(v, perf, full) for k, v in sound.items()}
        score["in_bank_db"] = paired_rms(spectra["in_bdl"], spectra["in_rms"])
        score["out_bank_db"] = np.mean(
            [
                paired_rms(spectra["out_bdl_" + t], spectra["out_rms_" + t])
                for t in READERS
            ]
        )
        score["out_target_db"] = np.mean(
            [
                paired_rms(spectra["out_" + s + "_bdl"], spectra["out_" + s + "_rms"])
                for s in READERS
            ]
        )
        score["correct_target_cells"] = sum(
            (pos[f"out_{s}_{t}"] > 0.5) == (t == "rms")
            for s in READERS
            for t in READERS
        )
        score["positive_input_bank_rms_minus_bdl"] = score["in_bank_axis"] > 0
        keep = measured[full]
        diffs = {
            "reference": spectra["measured_rms"] - spectra["measured_bdl"],
            "in_bank": spectra["in_rms"] - spectra["in_bdl"],
            "out_bank": np.mean(
                [spectra["out_rms_" + t] - spectra["out_bdl_" + t] for t in READERS], 0
            ),
            "out_target": np.mean(
                [
                    spectra["out_" + s + "_rms"] - spectra["out_" + s + "_bdl"]
                    for s in READERS
                ],
                0,
            ),
        }
        folds.append(
            vowel_effects({k: v[keep] for k, v in diffs.items()}, measured, spans)
        )
        stats.append(score)
        if save and carrier == "bdl":
            write_listening_wavs(OUT, sid, sound)
    fold = {
        p: {
            k: np.mean([f[p][k] for f in folds if p in f], 0)
            for k in next(f[p] for f in folds if p in f)
        }
        for p in set(folds[0]) | set(folds[1])
    }
    return dict(
        sentence=sid,
        text=item["text"],
        positions=positions,
        stats={k: float(np.mean([v[k] for v in stats])) for k in stats[0]},
        real_positions={s: axis_position(ref[s], centers) for s in READERS},
    ), fold


def evaluate():
    banks = {s: AcousticKnowledgeEnStage10.load(OUT / f"bank_{s}.npz") for s in READERS}
    train_log = load_json(OUT / "training.json")
    fresh = load_json(SAMPLES / "arctic_fresh_texts/frozen_texts.json")["rows"]
    assert len(fresh) == 20
    centers, gallery_ids, gallery_texts = real_centers()
    assert not {r["sentence"] for r in fresh} & (
        gallery_ids | {r["id"] for r in train_log["selected"]}
    )
    assert not {r["text"].strip().lower() for r in fresh} & gallery_texts
    studio = PhoneCapture()
    rows, folds = [], []
    for ix, item in enumerate(fresh):
        row, fold = evaluate_once(studio, item, banks, centers, ix == 0)
        rows.append(row)
        folds.append(fold)
        print("test", ix + 1, item["sentence"], row["stats"], flush=True)
    res = {}
    draws = np.random.default_rng(381).integers(len(rows), size=(5000, len(rows)))
    for k in rows[0]["stats"]:
        vals = np.array([v["stats"][k] for v in rows])
        res[k] = dict(
            mean=float(vals.mean()),
            ci95=np.quantile(vals[draws].mean(1), [0.025, 0.975]).tolist(),
            positive_texts=int((vals > 0).sum()),
        )
    write_json(
        OUT / "results.json",
        dict(
            protocol="Paired training details in training.json. Frozen 20 evaluation texts. Instrumented actual released reader-profile path: replace only the source filter returned by build_en_stage10_control, pass the identical LJ plan, preserve originals' nonfilter controls and frame energy. Retain released donor transport and original prefit target models calibrated for the LJ carrier. Measure the source filter before donor transport ('in') and final filter ('out') with common final LJ carrier controls for each of the two clocks, then average per text. Independent 40 original texts for whole-utterance target-axis positions, BDL=0 RMS=1. Same-vowel (three thirds) direction comes from held-out natural spectra mapped to the common clock on at least 3 other texts; no held-out audio enters the source-bank building or predictions. Each paired source and target is the same named speaker in this controlled two-by-two. Reader identity and any microphone differences between readers remain associated. These are two additional same-budget full Stage10 fits, not two production-sized large training corpora.",
            input_bank_positive_control="Raw source (in) contains only bank filter traces within phone spans. Output voice id may reflect downstream target processors. Report magnitude in dB as well as signed target identity projection. One is not the other.",
            selected_training_pairs=len(train_log["selected"]),
            summary=res,
            rows=rows,
            cross_text_vowels=cross_text_vowels(folds),
        ),
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("train", "evaluate"))
    if ap.parse_args().action == "train":
        train()
    else:
        evaluate()
