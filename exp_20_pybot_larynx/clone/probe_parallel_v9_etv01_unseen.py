"""Confirm Path 1 (V9+DSP+rate) and Path 2 (EigenTract v0.1) on the 12 frozen unseen texts (n=3/12, no .lab)."""

from __future__ import annotations

import argparse
import hashlib
import pickle
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone import probe_parallel_v9_etv01 as dev
from exp_20_pybot_larynx.clone.probe_studio_en_base_floor import measured_controls
from exp_20_pybot_larynx.samples.english_buzz_20261127.measure import measures

prior = dev.prior
DEV_DIR = dev.OUT
OUT = prior.SAMPLES / "parallel_v9_etv01_unseen"
SAVE_SIDS = frozenset({"b0427", "b0438"})


def paired_bootstrap(rows) -> dict:
    draws = np.random.default_rng(302909).integers(0, len(rows), size=(10000, len(rows)))
    metrics = ("mel_6k", "mel_full", "gallery_dist", "dur_rel_err", "f0_med_err", "buzz_score", "id_correct")
    contrasts = (
        ("3_v9_clean_rate_vs_1_v9_base", "3_v9_clean_rate", "1_v9_base"),
        ("5_et_v01_full_vs_1_v9_base", "5_et_v01_full", "1_v9_base"),
        ("5_et_v01_full_vs_3_v9_clean_rate", "5_et_v01_full", "3_v9_clean_rate"),
    )
    out = {}
    for cname, m_a, m_b in contrasts:
        c_out = {}
        for tgt_sp in prior.READERS:
            tgt_rows = [r["targets"][tgt_sp] for r in rows]
            sp_out = {}
            for n_utts, n_seeds in dev.BUDGETS:
                b_out = {}
                for m in metrics:
                    diffs = [
                        float(np.mean([tr[f"n{n_utts}_s{k}"][m_a][m] - tr[f"n{n_utts}_s{k}"][m_b][m] for k in range(n_seeds)]))
                        for tr in tgt_rows
                    ]
                    d = np.asarray(diffs, dtype=np.float64)
                    b_out[m] = dict(
                        mean=float(d.mean()),
                        better_lt0=int((d < 0).sum()),
                        ci95=np.quantile(d[draws].mean(axis=1), (0.025, 0.975)).tolist(),
                    )
                sp_out[f"n{n_utts}"] = b_out
            c_out[tgt_sp] = sp_out
        out[cname] = c_out
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    bundle = pickle.loads((DEV_DIR / "models.pkl").read_bytes())
    dev_sha = hashlib.sha256(Path(dev.__file__).read_bytes()).hexdigest()
    assert bundle["code_sha256"] == dev_sha, "models.pkl does not match probe_parallel_v9_etv01.py"
    et_models = bundle["et_models"]
    v9_addons = bundle["v9_addons"]

    unseen_proto = prior.load_json(prior.SAMPLES / "voicecue_unseen/protocol.json")
    unseen_rows = unseen_proto["rows"]
    dev_rows = prior.load_json(prior.SAMPLES / "audible_bank_transfer/protocol.json")["rows"]
    enroll_ids = pickle.loads(dev.unlock.CACHE_PATH.read_bytes())["ids"]
    matched_ids = {r["id"] for r in prior.load_json(prior.MATCHED / "training.json")["selected"]}
    unseen_ids = {r["sentence"] for r in unseen_rows}
    dev_ids = {r["sentence"] for r in dev_rows}
    assert len(unseen_ids) == 12
    assert not (unseen_ids & (set(enroll_ids) | matched_ids | dev_ids | {"b0303"}))

    protocol = dict(
        dev_py_sha256=dev_sha,
        models_sha256=hashlib.sha256((DEV_DIR / "models.pkl").read_bytes()).hexdigest(),
        budgets=dev.BUDGETS,
        modes=dev.MODES,
        anchor_of=dev.ANCHOR_OF,
        sentences=unseen_rows,
        design=(
            "Locked strictly on 20 dev texts before loading unseen audio. Evaluates Path 1 (1_v9_base, "
            "2_v9_clean, 3_v9_clean_rate) and Path 2 (4_et_v01_vtln, 5_et_v01_full) plus c0 on 12 unseen "
            "sentences across n=3 (3 seeds) and n=12 (3 seeds) for both BDL and RMS with zero .lab."
        ),
    )
    prior.write_json(OUT / "protocol.json", protocol)

    studio = prior.PhoneCapture()
    studio.ensure_ready()
    banks = {s: prior.AcousticKnowledgeEnStage10.load(prior.MATCHED / f"bank_{s}.npz") for s in prior.READERS}
    subsets = dev.build_subsets(enroll_ids)
    used_sids = {sid for _, _, sids in subsets for sid in sids}
    by_sid = dev.load_or_build_enroll_cache_v01(studio, banks, used_sids)

    v9_slots = {}
    for n_utts, seed_idx, sub_sids in subsets:
        sub_utts = [by_sid[s] for s in sub_sids]
        for tgt_sp in prior.READERS:
            tag = f"v9_p01_{tgt_sp}_n{n_utts}_s{seed_idx}"
            prof = dev.build_v9_profile(sub_utts, tgt_sp, tag)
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

            anc_ctrl, _ = dev.synthesize_anchor_ctrl_v01(studio, text, banks[anc_sp], seed=text_seed)
            c0_w = dev.unlock.render_c0(real_w, text_seed)
            c0_score = dev.score_waveform(c0_w, tgt_sp, anc_sp, gold_mel24, gold_mel12, real_bz, centers, real_dur, real_f0_med)

            to_save = {}
            if sid in SAVE_SIDS:
                to_save["recorded"] = real_w
                to_save["c0"] = prior._rms_norm(prior.data.active_region(c0_w), target_dbfs=-20)

            by_budget = {}
            for n_utts, seed_idx, _ in subsets:
                key = f"n{n_utts}_s{seed_idx}"
                slot = v9_slots[tgt_sp, n_utts, seed_idx]
                clip_v9 = studio.synthesize_segment(
                    text,
                    {"seed": text_seed, "clone_profile_id": slot},
                    english_phone_transform=(lambda c, s: c),
                )
                v9_ctrl = studio.control.copy()
                v9_opts = studio.options.copy()
                addon = v9_addons[tgt_sp, n_utts, seed_idx]
                w_v9_clean = dev.render_v9_upgraded(v9_ctrl, v9_opts, addon, with_rate=False)
                w_v9_clean_rate = dev.render_v9_upgraded(v9_ctrl, v9_opts, addon, with_rate=True)

                mod = et_models[tgt_sp, n_utts, seed_idx]
                c_vtln, _ = dev.apply_et_v01(anc_ctrl, mod, full=False)
                w_vtln = dev.clean_render(c_vtln, seed=text_seed)
                c_full, _ = dev.apply_et_v01(anc_ctrl, mod, full=True)
                w_full = dev.clean_render(c_full, seed=text_seed)

                by_budget[key] = {
                    "1_v9_base": dev.score_waveform(clip_v9.samples, tgt_sp, anc_sp, gold_mel24, gold_mel12, real_bz, centers, real_dur, real_f0_med),
                    "2_v9_clean": dev.score_waveform(w_v9_clean, tgt_sp, anc_sp, gold_mel24, gold_mel12, real_bz, centers, real_dur, real_f0_med),
                    "3_v9_clean_rate": dev.score_waveform(w_v9_clean_rate, tgt_sp, anc_sp, gold_mel24, gold_mel12, real_bz, centers, real_dur, real_f0_med),
                    "4_et_v01_vtln": dev.score_waveform(w_vtln, tgt_sp, anc_sp, gold_mel24, gold_mel12, real_bz, centers, real_dur, real_f0_med),
                    "5_et_v01_full": dev.score_waveform(w_full, tgt_sp, anc_sp, gold_mel24, gold_mel12, real_bz, centers, real_dur, real_f0_med),
                    "c0": c0_score,
                }
                if sid in SAVE_SIDS and n_utts == 12 and seed_idx == 0:
                    to_save["1_v9_base"] = prior._rms_norm(prior.data.active_region(clip_v9.samples), target_dbfs=-20)
                    to_save["2_v9_clean"] = prior._rms_norm(prior.data.active_region(w_v9_clean), target_dbfs=-20)
                    to_save["3_v9_clean_rate"] = prior._rms_norm(prior.data.active_region(w_v9_clean_rate), target_dbfs=-20)
                    to_save["5_et_v01_full"] = prior._rms_norm(prior.data.active_region(w_full), target_dbfs=-20)

            if sid in SAVE_SIDS:
                prior.write_listening_wavs(OUT, f"{sid}_{tgt_sp}", to_save)
            per_tgt[tgt_sp] = by_budget
        eval_rows.append(dict(sentence=sid, text=text, targets=per_tgt))
        print(f"unseen {i + 1}/12 ({sid}) done", flush=True)

    summary = {}
    print("\n=== UNSEEN 12 SENTENCES: PATH 1 (V9+DSP+RATE) vs PATH 2 (EIGENTRACT v0.1) ===")
    for tgt_sp in prior.READERS:
        summary[tgt_sp] = {}
        print(f"\n[Target: {tgt_sp.upper()} | ET Anchor: {dev.ANCHOR_OF[tgt_sp].upper()}]")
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
                    f"    {m:16s} | 6k={c['mel_6k']['mean']:.3f}({c['mel_6k']['std']:.2f}) "
                    f"full={c['mel_full']['mean']:.3f} | gal_d={c['gallery_dist']['mean']:.3f} "
                    f"ax={c['gallery_axis']['mean']:+.3f} id={100*c['id_correct']['mean']:4.0f}% | "
                    f"dur_e={c['dur_rel_err']['mean']:.3f} f0_e={c['f0_med_err']['mean']:4.1f} "
                    f"bz={c['buzz_score']['mean']:.3f} flux={c['seam_flux_p95']['mean']:.2f}"
                )

    paired = paired_bootstrap(eval_rows)
    print("\n=== UNSEEN PAIRED 95% CIs (n=12 texts) ===")
    for cname, sp_map in paired.items():
        print(f"\n[{cname}]")
        for tgt_sp in prior.READERS:
            print(f"  [{tgt_sp.upper()}]")
            for n_utts, _ in dev.BUDGETS:
                b = sp_map[tgt_sp][f"n{n_utts}"]
                parts = []
                for m in ("mel_6k", "gallery_dist", "dur_rel_err", "buzz_score"):
                    v = b[m]
                    lo, hi = v["ci95"]
                    parts.append(f"{m}={v['mean']:+.3f}[{lo:+.3f},{hi:+.3f}]({v['better_lt0']}/12)")
                print(f"    n={n_utts:<3d}: " + " | ".join(parts))

    prior.write_json(OUT / "results.json", dict(rows=eval_rows))
    prior.write_json(OUT / "summary.json", dict(unseen=summary, paired=paired))


if __name__ == "__main__":
    main()
