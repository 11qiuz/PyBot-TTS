"""12-unseen confirmation: Full-Pool Audio CORAL-Viterbi vs V9-ResRidge + Phone-Plan Speed (n=3/12, no .lab)."""

from __future__ import annotations

import argparse
import hashlib
import pickle
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone import probe_parallel_v9_etv01 as p
from exp_20_pybot_larynx.clone import probe_v9_clean_ablation as v9c
from exp_20_pybot_larynx.clone import probe_v9_resridge_dev as dev
from exp_20_pybot_larynx.samples.english_buzz_20261127.measure import measures

prior = dev.prior
DEV_DIR = dev.OUT
OUT = prior.SAMPLES / "v9_resridge_unseen"
SAVE_SIDS = frozenset({"b0427", "b0438"})


def paired_bootstrap(rows) -> dict:
    draws = np.random.default_rng(302911).integers(0, len(rows), size=(10000, len(rows)))
    metrics = ("mel_6k", "mel_full", "gallery_dist", "dur_rel_err", "buzz_score", "err_v_air")
    contrasts = (
        ("3_coral_vit_vs_2_gradC0", "3_v9_audio_coral_vit", "2_v9_gradC0"),
        ("4_resridge_vs_2_gradC0", "4_v9_resridge", "2_v9_gradC0"),
        ("5_resridge_spd_vs_2_gradC0", "5_v9_resridge_spd", "2_v9_gradC0"),
        ("5_resridge_spd_vs_1_base", "5_v9_resridge_spd", "1_v9_base"),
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
    assert bundle["code_sha256"] == dev_sha, "models.pkl does not match probe_v9_resridge_dev.py"
    src_p_fixed = bundle["src_p_fixed"]
    profiles = bundle["profiles"]
    tgt_bap_meds = bundle["tgt_bap_meds"]
    coral_models = bundle["coral_models"]
    resridge_models = bundle["resridge_models"]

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
        budgets=p.BUDGETS,
        modes=dev.MODES,
        sentences=unseen_rows,
        design=(
            "Locked strictly on 20 dev texts before loading unseen audio. Evaluates V9 baseline, "
            "Band-0-untouched gradC0, 100% audio-only Full-Pool CORAL+Viterbi, and DTW-paired "
            "V9-ResRidge with/without Phone-Plan Speed across n=3/12 (3 seeds each) with zero .lab."
        ),
    )
    prior.write_json(OUT / "protocol.json", protocol)

    studio = prior.PhoneCapture()
    studio.ensure_ready()
    subsets = p.build_subsets(enroll_ids)
    with studio._clone_lock:
        for prof in profiles.values():
            studio._clone_profiles[prof.profile_id] = prof

    centers, _, _ = prior.real_centers()
    takes = prior.recordings(unseen_rows)
    active_rules0 = p._active_rules(studio, p.engine.VoiceParams.from_dict({"seed": 123}))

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

            c0_w = dev.unlock.render_c0(real_w, text_seed)
            c0_sc = v9c.score_v9_waveform(c0_w, tgt_sp, anc_sp, gold_mel24, gold_mel12, real_bz, centers, real_dur, real_f0_med)

            to_save = {}
            if sid in SAVE_SIDS:
                to_save["recorded"] = real_w
                to_save["c0"] = prior._rms_norm(prior.data.active_region(c0_w), target_dbfs=-20)

            by_budget = {}
            for n_utts, seed_idx, _ in subsets:
                key = f"n{n_utts}_s{seed_idx}"
                prof = profiles[tgt_sp, n_utts, seed_idx]
                slot = prof.profile_id
                tgt_bap_med = tgt_bap_meds[tgt_sp, n_utts, seed_idx]
                cmod = coral_models[tgt_sp, n_utts, seed_idx]
                rmod = resridge_models[tgt_sp, n_utts, seed_idx]

                clip_v9 = studio.synthesize_segment(
                    text,
                    {"seed": text_seed, "clone_profile_id": slot},
                    english_phone_transform=(lambda c, s: c),
                )
                c_v9 = studio.control.copy()
                o_v9 = studio.options.copy()

                vp = p.engine.VoiceParams.from_dict({"seed": text_seed, "clone_profile_id": slot})
                with studio._synth_lock:
                    base_c, _ = p.engine.build_utterance_control(
                        text,
                        "qry",
                        studio._kb,
                        studio._arbiter,
                        active_rules0,
                        vp,
                        project_pure_en_to_zh=False,
                        clone_target_profile=prof,
                        phone_spans=[],
                    )

                w_gradC0 = v9c.render_v9_clean_mode("4_v9_tap64_gradC0", c_v9, o_v9, tgt_bap_med, n_utts)
                w_coral = dev.render_audio_coral_vit(base_c, c_v9, o_v9, src_p_fixed, prof, cmod, n_utts)
                w_rr = dev.render_resridge(c_v9, o_v9, rmod, tgt_bap_med, n_utts)

                if abs(rmod["eff_speed"] - 1.0) > 1e-3:
                    studio.synthesize_segment(
                        text,
                        {"seed": text_seed, "clone_profile_id": slot, "speed": rmod["eff_speed"]},
                        english_phone_transform=(lambda c, s: c),
                    )
                    w_rr_spd = dev.render_resridge(studio.control.copy(), studio.options.copy(), rmod, tgt_bap_med, n_utts)
                else:
                    w_rr_spd = w_rr

                by_budget[key] = {
                    "1_v9_base": v9c.score_v9_waveform(clip_v9.samples, tgt_sp, anc_sp, gold_mel24, gold_mel12, real_bz, centers, real_dur, real_f0_med),
                    "2_v9_gradC0": v9c.score_v9_waveform(w_gradC0, tgt_sp, anc_sp, gold_mel24, gold_mel12, real_bz, centers, real_dur, real_f0_med),
                    "3_v9_audio_coral_vit": v9c.score_v9_waveform(w_coral, tgt_sp, anc_sp, gold_mel24, gold_mel12, real_bz, centers, real_dur, real_f0_med),
                    "4_v9_resridge": v9c.score_v9_waveform(w_rr, tgt_sp, anc_sp, gold_mel24, gold_mel12, real_bz, centers, real_dur, real_f0_med),
                    "5_v9_resridge_spd": v9c.score_v9_waveform(w_rr_spd, tgt_sp, anc_sp, gold_mel24, gold_mel12, real_bz, centers, real_dur, real_f0_med),
                    "c0": c0_sc,
                }
                if sid in SAVE_SIDS and n_utts == 12 and seed_idx == 0:
                    for name, wv in (
                        ("1_v9_base", clip_v9.samples),
                        ("2_v9_gradC0", w_gradC0),
                        ("3_v9_audio_coral_vit", w_coral),
                        ("4_v9_resridge", w_rr),
                        ("5_v9_resridge_spd", w_rr_spd),
                    ):
                        to_save[name] = prior._rms_norm(prior.data.active_region(wv), target_dbfs=-20)

            if sid in SAVE_SIDS:
                prior.write_listening_wavs(OUT, f"{sid}_{tgt_sp}", to_save)
            per_tgt[tgt_sp] = by_budget
        eval_rows.append(dict(sentence=sid, text=text, targets=per_tgt))
        print(f"unseen {i + 1}/12 ({sid}) done", flush=True)

    summary = {}
    print("\n=== UNSEEN 12 SENTENCES: CORAL-VITERBI & RESRIDGE BENCHMARK (NO .lab) ===")
    for tgt_sp in prior.READERS:
        summary[tgt_sp] = {}
        print(f"\n[Target: {tgt_sp.upper()}]")
        tgt_rows = [r["targets"][tgt_sp] for r in eval_rows]
        for n_utts, n_seeds in p.BUDGETS:
            seed_sums = [dev.summarize_budget(tgt_rows, f"n{n_utts}_s{k}") for k in range(n_seeds)]
            agg = {
                m: {
                    k: dict(
                        mean=float(np.mean([ss[m][k] for ss in seed_sums])),
                        std=float(np.std([ss[m][k] for ss in seed_sums])),
                    )
                    for k in seed_sums[0][m]
                }
                for m in dev.MODES
            }
            summary[tgt_sp][f"n{n_utts}"] = agg
            print(f"  -- n={n_utts} ({n_seeds} seed(s)) --")
            for m in dev.MODES:
                c = agg[m]
                print(
                    f"    {m:22s} | 6k={c['mel_6k']['mean']:.3f}({c['mel_6k']['std']:.2f}) "
                    f"full={c['mel_full']['mean']:.3f} | gal={c['gallery_dist']['mean']:.3f} "
                    f"ax={c['gallery_axis']['mean']:+.3f} id={100*c['id_correct']['mean']:4.0f}% | "
                    f"dur={c['dur_rel_err']['mean']:.3f} bz={c['buzz_score']['mean']:.3f} "
                    f"eva={c['err_v_air']['mean']:.1f} flux={c['seam_flux_p95']['mean']:.2f}"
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
                for m in ("mel_6k", "gallery_dist", "dur_rel_err", "buzz_score"):
                    v = b[m]
                    lo, hi = v["ci95"]
                    parts.append(f"{m}={v['mean']:+.3f}[{lo:+.3f},{hi:+.3f}]({v['better_lt0']}/12)")
                print(f"    n={n_utts:<3d}: " + " | ".join(parts))

    prior.write_json(OUT / "results.json", dict(rows=eval_rows))
    prior.write_json(OUT / "summary.json", dict(unseen=summary, paired=paired))


if __name__ == "__main__":
    main()
