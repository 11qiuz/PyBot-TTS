"""Confirm locked EigenTract v0 on the 12 frozen unseen texts across 3/12/199-shot budgets (bidirectional, no .lab)."""

from __future__ import annotations

import argparse
import hashlib
import pickle
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone import probe_eigenvtract_v0 as dev
from exp_20_pybot_larynx.clone.probe_studio_en_base_floor import measured_controls
from exp_20_pybot_larynx.samples.english_buzz_20261127.measure import measures

prior = dev.prior
DEV_DIR = dev.OUT
OUT = prior.SAMPLES / "eigenvtract_v0_unseen"
SAVE_SIDS = frozenset({"b0427", "b0438"})


def paired_bootstrap(rows):
    draws = np.random.default_rng(302908).integers(0, len(rows), size=(10000, len(rows)))
    metrics = ("mel_6k", "mel_full", "gallery_dist", "dur_rel_err", "f0_med_err", "buzz_score", "id_correct")
    out = {}
    for tgt_sp in prior.READERS:
        tgt_rows = [r["targets"][tgt_sp] for r in rows]
        sp_out = {}
        for n_utts, n_seeds in dev.BUDGETS:
            b_out = {}
            for m in metrics:
                diffs = []
                for tr in tgt_rows:
                    seed_diffs = [
                        tr[f"n{n_utts}_s{k}"]["5_full_v0"][m] - tr[f"n{n_utts}_s{k}"]["1_baseline_v9"][m]
                        for k in range(n_seeds)
                    ]
                    diffs.append(float(np.mean(seed_diffs)))
                d = np.asarray(diffs, dtype=np.float64)
                b_out[m] = dict(
                    mean=float(d.mean()),
                    better_lt0=int((d < 0).sum()),
                    ci95=np.quantile(d[draws].mean(axis=1), (0.025, 0.975)).tolist(),
                )
            sp_out[f"n{n_utts}"] = b_out
        out[tgt_sp] = sp_out
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    bundle = pickle.loads((DEV_DIR / "models.pkl").read_bytes())
    dev_sha = hashlib.sha256(Path(dev.__file__).read_bytes()).hexdigest()
    assert bundle["code_sha256"] == dev_sha, "models.pkl does not match probe_eigenvtract_v0.py"
    models = bundle["models"]

    unseen_proto = prior.load_json(prior.SAMPLES / "voicecue_unseen/protocol.json")
    unseen_rows = unseen_proto["rows"]
    dev_rows = prior.load_json(prior.SAMPLES / "audible_bank_transfer/protocol.json")["rows"]
    enroll_ids = set(pickle.loads(dev.unlock.CACHE_PATH.read_bytes())["ids"])
    matched_ids = {r["id"] for r in prior.load_json(prior.MATCHED / "training.json")["selected"]}
    unseen_ids = {r["sentence"] for r in unseen_rows}
    dev_ids = {r["sentence"] for r in dev_rows}
    assert len(unseen_ids) == 12
    assert not (unseen_ids & (enroll_ids | matched_ids | dev_ids | {"b0303"}))

    protocol = dict(
        dev_py_sha256=dev_sha,
        models_sha256=hashlib.sha256((DEV_DIR / "models.pkl").read_bytes()).hexdigest(),
        budgets=dev.BUDGETS,
        modes=dev.MODES,
        anchor_of=dev.ANCHOR_OF,
        sentences=unseen_rows,
        design=(
            "Locked strictly on 20 dev texts before loading unseen audio. Evaluates 5-step EigenTract v0 "
            "ablation (1_baseline_v9, 2_anchor_only, 3_anchor_vtln, 4_anchor_vtln_res, 5_full_v0) plus c0 "
            "across n=3 (3 seeds), n=12 (3 seeds), and n=199 (1 seed) for both BDL and RMS with zero .lab."
        ),
    )
    prior.write_json(OUT / "protocol.json", protocol)

    studio = prior.PhoneCapture()
    studio.ensure_ready()
    banks = {s: prior.AcousticKnowledgeEnStage10.load(prior.MATCHED / f"bank_{s}.npz") for s in prior.READERS}
    enroll_utts = dev.load_or_build_anchor_enroll_cache(studio, banks)
    subsets = dev.build_subsets(enroll_utts)

    v9_slots = {}
    for n_utts, seed_idx, sub in subsets:
        for tgt_sp in prior.READERS:
            tag = f"v9_etv0_{tgt_sp}_n{n_utts}_s{seed_idx}"
            prof = dev.build_v9_profile(sub, tgt_sp, tag)
            with studio._clone_lock:
                studio._clone_profiles[prof.profile_id] = prof
            v9_slots[tgt_sp, n_utts, seed_idx] = prof.profile_id

    centers, _, _ = prior.real_centers()
    takes = prior.recordings(unseen_rows)

    eval_rows = []
    for i, r in enumerate(unseen_rows):
        sid = r["sentence"]
        text = r["text"]
        text_seed = int(hashlib.sha256(text.encode("utf8")).hexdigest()[:6], 16)
        per_tgt = {}
        for tgt_sp in prior.READERS:
            anc_sp = dev.ANCHOR_OF[tgt_sp]
            real_w = prior._rms_norm(prior.data.active_region(takes[tgt_sp, sid]), target_dbfs=-20)
            real_c = measured_controls(real_w)
            real_dur = len(real_w) / SR
            real_f0_med = float(np.median(real_c.f0_hz[real_c.voiced & (real_c.f0_hz > 40.0)]))
            real_bz = measures(real_w)
            gold_mel24 = prior.mel_frames(real_w, SR)
            gold_mel12 = prior.mel_frames(resample_poly(real_w, 1, 2), SR // 2)

            anc_ctrl, anc_w = dev.synthesize_anchor_ctrl(studio, text, banks[anc_sp], seed=text_seed)
            anc_score = dev.score_waveform(anc_w, tgt_sp, anc_sp, real_w, gold_mel24, gold_mel12, real_bz, centers, real_dur, real_f0_med)
            c0_w = dev.ab.unlock.render_c0(real_w, text_seed)
            c0_score = dev.score_waveform(c0_w, tgt_sp, anc_sp, real_w, gold_mel24, gold_mel12, real_bz, centers, real_dur, real_f0_med)

            to_save = {}
            if sid in SAVE_SIDS:
                to_save["recorded"] = real_w
                to_save["2_anchor_only"] = prior._rms_norm(prior.data.active_region(anc_w), target_dbfs=-20)
                to_save["c0"] = prior._rms_norm(prior.data.active_region(c0_w), target_dbfs=-20)

            by_budget = {}
            for n_utts, seed_idx, _ in subsets:
                key = f"n{n_utts}_s{seed_idx}"
                slot = v9_slots[tgt_sp, n_utts, seed_idx]
                clip_v9 = studio.synthesize_segment(text, {"seed": text_seed, "clone_profile_id": slot}, english_phone_transform=(lambda c, s: c))
                mod = models[tgt_sp, n_utts, seed_idx]
                cells = {
                    "1_baseline_v9": dev.score_waveform(clip_v9.samples, tgt_sp, anc_sp, real_w, gold_mel24, gold_mel12, real_bz, centers, real_dur, real_f0_med),
                    "2_anchor_only": anc_score,
                    "c0": c0_score,
                }
                if sid in SAVE_SIDS and n_utts == 12 and seed_idx == 0:
                    to_save["1_baseline_v9"] = prior._rms_norm(prior.data.active_region(clip_v9.samples), target_dbfs=-20)
                for step, mname in ((3, "3_anchor_vtln"), (4, "4_anchor_vtln_res"), (5, "5_full_v0")):
                    cm = dev.apply_eigenvtract(anc_ctrl, mod, step)
                    wm = dev.clean_render(cm, seed=text_seed)
                    cells[mname] = dev.score_waveform(wm, tgt_sp, anc_sp, real_w, gold_mel24, gold_mel12, real_bz, centers, real_dur, real_f0_med)
                    if sid in SAVE_SIDS and step == 5 and seed_idx == 0:
                        if n_utts == 12:
                            to_save["5_full_v0"] = prior._rms_norm(prior.data.active_region(wm), target_dbfs=-20)
                        elif n_utts == 3:
                            to_save["5_full_v0_n3"] = prior._rms_norm(prior.data.active_region(wm), target_dbfs=-20)
                by_budget[key] = cells

            if sid in SAVE_SIDS:
                prior.write_listening_wavs(OUT, f"{sid}_{tgt_sp}", to_save)
            per_tgt[tgt_sp] = by_budget
        eval_rows.append(dict(sentence=sid, text=text, targets=per_tgt))
        print(f"unseen {i + 1}/12 ({sid}) done", flush=True)

    summary = {}
    print("\n=== UNSEEN 12 SENTENCES: EIGENTRACT v0 5-STEP ABLATION (NO .lab) ===")
    for tgt_sp in prior.READERS:
        summary[tgt_sp] = {}
        print(f"\n[Target: {tgt_sp.upper()} | Anchor Donor: {dev.ANCHOR_OF[tgt_sp].upper()}]")
        tgt_rows = [r["targets"][tgt_sp] for r in eval_rows]
        for n_utts, n_seeds in dev.BUDGETS:
            seed_sums = [dev.summarize_budget(tgt_rows, f"n{n_utts}_s{k}") for k in range(n_seeds)]
            agg = {}
            for m in dev.MODES:
                agg[m] = {
                    k: dict(
                        mean=float(np.mean([ss[m][k] for ss in seed_sums])),
                        std=float(np.std([ss[m][k] for ss in seed_sums])),
                    )
                    for k in seed_sums[0][m]
                }
            summary[tgt_sp][f"n{n_utts}"] = agg
            print(f"  -- n={n_utts} ({n_seeds} seed(s)) --")
            for m in dev.MODES:
                c = agg[m]
                print(
                    f"    {m:18s} | 6k={c['mel_6k']['mean']:.3f}({c['mel_6k']['std']:.2f}) "
                    f"full={c['mel_full']['mean']:.3f} | gal_d={c['gallery_dist']['mean']:.3f} "
                    f"ax={c['gallery_axis']['mean']:+.3f} id={100*c['id_correct']['mean']:4.0f}% | "
                    f"dur_e={c['dur_rel_err']['mean']:.3f} f0_e={c['f0_med_err']['mean']:4.1f} "
                    f"bz={c['buzz_score']['mean']:.3f}"
                )

    paired = paired_bootstrap(eval_rows)
    print("\n=== UNSEEN PAIRED 95% CIs: 5_full_v0 - 1_baseline_v9 (n=12 texts) ===")
    for tgt_sp in prior.READERS:
        print(f"[{tgt_sp.upper()}]")
        for n_utts, _ in dev.BUDGETS:
            b = paired[tgt_sp][f"n{n_utts}"]
            parts = []
            for m in ("mel_6k", "gallery_dist", "dur_rel_err", "buzz_score"):
                v = b[m]
                lo, hi = v["ci95"]
                parts.append(f"{m}={v['mean']:+.3f}[{lo:+.3f},{hi:+.3f}]({v['better_lt0']}/12)")
            print(f"  n={n_utts:<3d}: " + " | ".join(parts))

    prior.write_json(OUT / "results.json", dict(rows=eval_rows))
    prior.write_json(OUT / "summary.json", dict(unseen=summary, paired=paired))


if __name__ == "__main__":
    main()
