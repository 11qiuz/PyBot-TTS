"""Confirm locked V9 clean anti-buzz ablation on the 12 frozen unseen texts (n=3/12, no .lab)."""

from __future__ import annotations

import argparse
import hashlib
import pickle
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone import probe_parallel_v9_etv01 as p
from exp_20_pybot_larynx.clone import probe_v9_clean_ablation as dev
from exp_20_pybot_larynx.samples.english_buzz_20261127.measure import measures

prior = p.prior
DEV_DIR = dev.OUT
OUT = prior.SAMPLES / "v9_clean_ablation_unseen"
SAVE_SIDS = frozenset({"b0427", "b0438"})


def paired_bootstrap(rows) -> dict:
    draws = np.random.default_rng(302910).integers(0, len(rows), size=(10000, len(rows)))
    metrics = ("mel_6k", "gallery_dist", "buzz_score", "err_v_air")
    contrasts = (
        ("2_v9_tap64_vs_1_v9_base", "2_v9_tap64", "1_v9_base"),
        ("3_v9_tap64_mild_vs_1_v9_base", "3_v9_tap64_mild", "1_v9_base"),
        ("4_v9_tap64_gradC0_vs_1_v9_base", "4_v9_tap64_gradC0", "1_v9_base"),
    )
    out = {}
    for cname, m_a, m_b in contrasts:
        c_out = {}
        for tgt_sp in prior.READERS:
            tgt_rows = [r["targets"][tgt_sp] for r in rows]
            sp_out = {}
            for n_utts, n_seeds in p.BUDGETS:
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
    assert bundle["code_sha256"] == dev_sha, "models.pkl does not match probe_v9_clean_ablation.py"
    bap_models = bundle["bap_models"]

    unseen_proto = prior.load_json(prior.SAMPLES / "voicecue_unseen/protocol.json")
    unseen_rows = unseen_proto["rows"]
    dev_rows = prior.load_json(prior.SAMPLES / "audible_bank_transfer/protocol.json")["rows"]
    enroll_ids = pickle.loads(p.unlock.CACHE_PATH.read_bytes())["ids"]
    matched_ids = {r["id"] for r in prior.load_json(prior.MATCHED / "training.json")["selected"]}
    unseen_ids = {r["sentence"] for r in unseen_rows}
    dev_ids = {r["sentence"] for r in dev_rows}
    assert len(unseen_ids) == 12
    assert not (unseen_ids & (set(enroll_ids) | matched_ids | dev_ids | {"b0303"}))

    protocol = dict(
        dev_py_sha256=dev_sha,
        models_sha256=hashlib.sha256((DEV_DIR / "models.pkl").read_bytes()).hexdigest(),
        budgets=p.BUDGETS,
        modes=dev.MODES,
        sentences=unseen_rows,
        design=(
            "Locked strictly on 20 dev texts before loading unseen audio. Evaluates no-retime, "
            "Band-0-untouched V9 pure-DSP anti-buzz modes (1_v9_base, 2_v9_tap64, 3_v9_tap64_mild, "
            "4_v9_tap64_gradC0) plus c0 across n=3 (3 seeds) and n=12 (3 seeds) for BDL and RMS."
        ),
    )
    prior.write_json(OUT / "protocol.json", protocol)

    studio = prior.PhoneCapture()
    studio.ensure_ready()
    banks = {s: prior.AcousticKnowledgeEnStage10.load(prior.MATCHED / f"bank_{s}.npz") for s in prior.READERS}
    subsets = p.build_subsets(enroll_ids)
    used_sids = {sid for _, _, sids in subsets for sid in sids}
    by_sid = p.load_or_build_enroll_cache_v01(studio, banks, used_sids)

    v9_slots = {}
    for n_utts, seed_idx, sub_sids in subsets:
        sub_utts = [by_sid[s] for s in sub_sids]
        for tgt_sp in prior.READERS:
            tag = f"v9_ca_u_{tgt_sp}_n{n_utts}_s{seed_idx}"
            prof = p.build_v9_profile(sub_utts, tgt_sp, tag)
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
            anc_sp = p.ANCHOR_OF[tgt_sp]
            real_w = prior._rms_norm(prior.data.active_region(takes[tgt_sp, sid]), target_dbfs=-20)
            real_dur = len(real_w) / SR
            real_bz = measures(real_w)
            real_f0_med = float(real_bz["f0"]) if real_bz.get("f0") is not None else 0.0
            gold_mel24 = prior.mel_frames(real_w, SR)
            gold_mel12 = prior.mel_frames(resample_poly(real_w, 1, 2), SR // 2)

            c0_w = p.unlock.render_c0(real_w, text_seed)
            c0_score = dev.score_v9_waveform(c0_w, tgt_sp, anc_sp, gold_mel24, gold_mel12, real_bz, centers, real_dur, real_f0_med)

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
                ctrl = studio.control.copy()
                opts = studio.options.copy()
                tgt_bap_med = bap_models[tgt_sp, n_utts, seed_idx]

                cells = {
                    "1_v9_base": dev.score_v9_waveform(clip_v9.samples, tgt_sp, anc_sp, gold_mel24, gold_mel12, real_bz, centers, real_dur, real_f0_med),
                    "c0": c0_score,
                }
                if sid in SAVE_SIDS and n_utts == 12 and seed_idx == 0:
                    to_save["1_v9_base"] = prior._rms_norm(prior.data.active_region(clip_v9.samples), target_dbfs=-20)

                for mname in ("2_v9_tap64", "3_v9_tap64_mild", "4_v9_tap64_gradC0"):
                    wm = dev.render_v9_clean_mode(mname, ctrl, opts, tgt_bap_med, n_utts)
                    cells[mname] = dev.score_v9_waveform(wm, tgt_sp, anc_sp, gold_mel24, gold_mel12, real_bz, centers, real_dur, real_f0_med)
                    if sid in SAVE_SIDS and n_utts == 12 and seed_idx == 0:
                        to_save[mname] = prior._rms_norm(prior.data.active_region(wm), target_dbfs=-20)
                by_budget[key] = cells

            if sid in SAVE_SIDS:
                prior.write_listening_wavs(OUT, f"{sid}_{tgt_sp}", to_save)
            per_tgt[tgt_sp] = by_budget
        eval_rows.append(dict(sentence=sid, text=text, targets=per_tgt))
        print(f"unseen {i + 1}/12 ({sid}) done", flush=True)

    summary = {}
    print("\n=== UNSEEN 12 SENTENCES: V9 CLEAN ANTI-BUZZ ABLATION (NO RETIME, BAND-0 UNTOUCHED) ===")
    for tgt_sp in prior.READERS:
        summary[tgt_sp] = {}
        print(f"\n[Target: {tgt_sp.upper()}]")
        tgt_rows = [r["targets"][tgt_sp] for r in eval_rows]
        for n_utts, n_seeds in p.BUDGETS:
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
                    f"bz={c['buzz_score']['mean']:.3f} rm={c['rho_mid']['mean']:.3f} rh={c['rho_high']['mean']:.3f} "
                    f"va={c['v_air']['mean']:.1f}(e={c['err_v_air']['mean']:.1f}) flux={c['seam_flux_p95']['mean']:.2f}"
                )

    paired = paired_bootstrap(eval_rows)
    print("\n=== UNSEEN PAIRED 95% CIs (n=12 texts) ===")
    for cname, sp_map in paired.items():
        print(f"\n[{cname}]")
        for tgt_sp in prior.READERS:
            print(f"  [{tgt_sp.upper()}]")
            for n_utts, _ in p.BUDGETS:
                b = sp_map[tgt_sp][f"n{n_utts}"]
                parts = []
                for m in ("mel_6k", "gallery_dist", "buzz_score", "err_v_air"):
                    v = b[m]
                    lo, hi = v["ci95"]
                    parts.append(f"{m}={v['mean']:+.3f}[{lo:+.3f},{hi:+.3f}]({v['better_lt0']}/12)")
                print(f"    n={n_utts:<3d}: " + " | ".join(parts))

    prior.write_json(OUT / "results.json", dict(rows=eval_rows))
    prior.write_json(OUT / "summary.json", dict(unseen=summary, paired=paired))


if __name__ == "__main__":
    main()
