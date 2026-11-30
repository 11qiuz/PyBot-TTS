"""Pure-DSP V9 anti-buzz ablation on 20 dev texts (no retime, Band-0 0-1kHz untouched, n=3/12, no .lab)."""

from __future__ import annotations

import argparse
import hashlib
import pickle
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone import probe_parallel_v9_etv01 as p
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.samples.english_buzz_20261127.measure import measures

prior = p.prior
unlock = p.unlock
OUT = prior.SAMPLES / "v9_clean_ablation_dev"

MODES = ("1_v9_base", "2_v9_tap64", "3_v9_tap64_mild", "4_v9_tap64_gradC0", "c0")
ALPHA_MILD = np.array([0.0, 0.25, 0.45, 0.65, 0.70, 0.70], dtype=np.float64)
ALPHA_GRADC0 = np.array([0.0, 0.45, 0.65, 0.85, 0.90, 0.90], dtype=np.float64)


def apply_highband_bap_shift(ctrl: LarynxControl, tgt_bap_med: np.ndarray, alpha6_scaled: np.ndarray) -> LarynxControl:
    """Shift-blend high bands (1..5) toward target while leaving Band-0 (0-1 kHz) bit-exact untouched."""
    assert float(alpha6_scaled[0]) == 0.0, f"Band 0 alpha must be 0.0, got {alpha6_scaled[0]}"
    out = ctrl.copy()
    vm = out.voiced
    if vm.any():
        w_hi = np.asarray(alpha6_scaled[1:], dtype=np.float64)[None, :]
        med_cur = np.median(out.bap[vm, 1:], axis=0)
        tgt_frame = np.clip(tgt_bap_med[None, 1:] + (out.bap[vm, 1:] - med_cur[None, :]), 0.005, 0.99)
        out.bap[vm, 1:] = np.clip(w_hi * tgt_frame + (1.0 - w_hi) * out.bap[vm, 1:], 0.005, 0.99)
    assert np.array_equal(out.bap[:, 0], ctrl.bap[:, 0]), "Band-0 BAP was modified unexpectedly"
    return out


def render_v9_clean_mode(mode: str, ctrl: LarynxControl, opts: dict, tgt_bap_med: np.ndarray, n_utts: int) -> np.ndarray:
    c = ctrl.copy()
    w_scale = n_utts / (n_utts + 2.0)
    if mode == "2_v9_tap64":
        pass
    elif mode == "3_v9_tap64_mild":
        c = apply_highband_bap_shift(c, tgt_bap_med, ALPHA_MILD * w_scale)
    elif mode == "4_v9_tap64_gradC0":
        c = apply_highband_bap_shift(c, tgt_bap_med, ALPHA_GRADC0 * w_scale)
    else:
        raise ValueError(f"Unsupported mode {mode!r}")
    o_use = {**opts, "subharm_strength": 0.0}
    return p.ab.synthesize_larynx_v2_tapered(c, pulse_edge_taper=64, **o_use)


def score_v9_waveform(
    wav_raw: np.ndarray,
    target_sp: str,
    other_sp: str,
    gold_mel24,
    gold_mel12,
    real_bz: dict,
    centers,
    real_dur: float,
    real_f0_med: float,
) -> dict:
    sc = p.score_waveform(wav_raw, target_sp, other_sp, gold_mel24, gold_mel12, real_bz, centers, real_dur, real_f0_med)
    sc["err_v_air"] = float(abs(sc["v_air"] - float(real_bz["v_air"])))
    return sc


def summarize_budget(rows, key: str) -> dict:
    metrics = (
        "mel_full",
        "mel_6k",
        "gallery_dist",
        "gallery_axis",
        "id_correct",
        "dur_rel_err",
        "f0_med_err",
        "buzz_score",
        "err_v_air",
        "rho_mid",
        "rho_high",
        "v_air",
        "seam_flux_p95",
    )
    out = {}
    for m in MODES:
        out[m] = {k: float(np.mean([r[key][m][k] for r in rows])) for k in metrics}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    enroll_ids = pickle.loads(unlock.CACHE_PATH.read_bytes())["ids"]
    subsets = p.build_subsets(enroll_ids)
    used_sids = {sid for _, _, sids in subsets for sid in sids}

    dev_rows = prior.load_json(prior.SAMPLES / "audible_bank_transfer/protocol.json")["rows"]
    unseen_ids = {r["sentence"] for r in prior.load_json(prior.SAMPLES / "voicecue_unseen/protocol.json")["rows"]}
    dev_ids = {r["sentence"] for r in dev_rows}
    assert len(enroll_ids) == 199 and len(dev_ids) == 20
    assert not (set(enroll_ids) & dev_ids) and not (set(enroll_ids) & unseen_ids) and not (dev_ids & unseen_ids)

    studio = prior.PhoneCapture()
    studio.ensure_ready()
    banks = {s: prior.AcousticKnowledgeEnStage10.load(prior.MATCHED / f"bank_{s}.npz") for s in prior.READERS}
    by_sid = p.load_or_build_enroll_cache_v01(studio, banks, used_sids)

    bap_models = {}
    v9_slots = {}
    for n_utts, seed_idx, sub_sids in subsets:
        sub_utts = [by_sid[s] for s in sub_sids]
        for tgt_sp in prior.READERS:
            tag = f"v9ca_{tgt_sp}_n{n_utts}_s{seed_idx}"
            tgt_bap_med = np.median(np.stack([u["targets"][tgt_sp]["tgt_bap_med"] for u in sub_utts]), axis=0).astype(np.float64)
            bap_models[tgt_sp, n_utts, seed_idx] = tgt_bap_med
            prof = p.build_v9_profile(sub_utts, tgt_sp, f"v9_{tag}")
            with studio._clone_lock:
                studio._clone_profiles[prof.profile_id] = prof
            v9_slots[tgt_sp, n_utts, seed_idx] = prof.profile_id
            print(f"fit {tag:20s}: tgt_bap_med={np.round(tgt_bap_med, 3).tolist()}", flush=True)

    centers, _, _ = prior.real_centers()
    takes = prior.recordings(dev_rows)

    eval_rows = []
    for i, r in enumerate(dev_rows):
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

            c0_w = unlock.render_c0(real_w, text_seed)
            c0_score = score_v9_waveform(c0_w, tgt_sp, anc_sp, gold_mel24, gold_mel12, real_bz, centers, real_dur, real_f0_med)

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
                    "1_v9_base": score_v9_waveform(clip_v9.samples, tgt_sp, anc_sp, gold_mel24, gold_mel12, real_bz, centers, real_dur, real_f0_med),
                    "c0": c0_score,
                }
                for mname in ("2_v9_tap64", "3_v9_tap64_mild", "4_v9_tap64_gradC0"):
                    wm = render_v9_clean_mode(mname, ctrl, opts, tgt_bap_med, n_utts)
                    cells[mname] = score_v9_waveform(wm, tgt_sp, anc_sp, gold_mel24, gold_mel12, real_bz, centers, real_dur, real_f0_med)
                by_budget[key] = cells
            per_tgt[tgt_sp] = by_budget
        eval_rows.append(dict(sentence=sid, text=text, targets=per_tgt))
        print(f"dev {i + 1}/20 ({sid}) done", flush=True)

    summary = {}
    print("\n=== 20-DEV V9 CLEAN ANTI-BUZZ ABLATION (NO RETIME, BAND-0 UNTOUCHED) ===")
    for tgt_sp in prior.READERS:
        summary[tgt_sp] = {}
        print(f"\n[Target: {tgt_sp.upper()}]")
        tgt_rows = [r["targets"][tgt_sp] for r in eval_rows]
        for n_utts, n_seeds in p.BUDGETS:
            seed_sums = [summarize_budget(tgt_rows, f"n{n_utts}_s{k}") for k in range(n_seeds)]
            agg = {}
            for m in MODES:
                agg[m] = {
                    k: dict(
                        mean=float(np.mean([ss[m][k] for ss in seed_sums])),
                        std=float(np.std([ss[m][k] for ss in seed_sums])),
                    )
                    for k in seed_sums[0][m]
                }
            summary[tgt_sp][f"n{n_utts}"] = agg
            print(f"  -- n={n_utts} ({n_seeds} seed(s)) --")
            for m in MODES:
                c = agg[m]
                print(
                    f"    {m:18s} | 6k={c['mel_6k']['mean']:.3f}({c['mel_6k']['std']:.2f}) "
                    f"full={c['mel_full']['mean']:.3f} | gal_d={c['gallery_dist']['mean']:.3f} "
                    f"ax={c['gallery_axis']['mean']:+.3f} id={100*c['id_correct']['mean']:4.0f}% | "
                    f"bz={c['buzz_score']['mean']:.3f} rm={c['rho_mid']['mean']:.3f} rh={c['rho_high']['mean']:.3f} "
                    f"va={c['v_air']['mean']:.1f}(e={c['err_v_air']['mean']:.1f}) flux={c['seam_flux_p95']['mean']:.2f}"
                )

    # Check dev gates per plan
    for tgt_sp in prior.READERS:
        for n_utts, _ in p.BUDGETS:
            agg = summary[tgt_sp][f"n{n_utts}"]
            base_6k = agg["1_v9_base"]["mel_6k"]["mean"]
            base_eva = agg["1_v9_base"]["err_v_air"]["mean"]
            for m in ("2_v9_tap64", "3_v9_tap64_mild", "4_v9_tap64_gradC0"):
                d6k = agg[m]["mel_6k"]["mean"] - base_6k
                assert d6k <= 0.15, f"{tgt_sp} n={n_utts} {m} mel_6k degraded by {d6k:+.3f} dB"
                if tgt_sp == "rms":
                    assert agg[m]["err_v_air"]["mean"] < base_eva, f"RMS n={n_utts} {m} err_v_air did not decrease"

    protocol = dict(
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        budgets=p.BUDGETS,
        modes=MODES,
        alpha_mild=ALPHA_MILD.tolist(),
        alpha_gradC0=ALPHA_GRADC0.tolist(),
    )
    prior.write_json(OUT / "protocol.json", protocol)
    (OUT / "models.pkl").write_bytes(pickle.dumps(dict(bap_models=bap_models, code_sha256=protocol["code_sha256"]), protocol=4))
    prior.write_json(OUT / "results.json", dict(rows=eval_rows))
    prior.write_json(OUT / "summary.json", dict(dev=summary))


if __name__ == "__main__":
    main()
