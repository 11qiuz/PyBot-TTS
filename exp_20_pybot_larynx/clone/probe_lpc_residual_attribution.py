"""4-cell LPC poles vs non-all-pole residual attribution cross-experiment (20 dev + b0427)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from exp_20_pybot_larynx import N_FFT, SR
from exp_20_pybot_larynx.clone import probe_rms_antibuzz_dsp as ab
from exp_20_pybot_larynx.clone.lsf_ops import env_to_lpc, lpc_to_log_env
from exp_20_pybot_larynx.clone.probe_c0_vowel_controls import assert_matched
from exp_20_pybot_larynx.clone.probe_english_envelope import alignment_features, exchange_envelope, frame_map
from exp_20_pybot_larynx.clone.probe_studio_en_base_floor import measured_controls
from exp_20_pybot_larynx.clone.probe_voicecue_sharpness import _seam_flux_p95
from exp_v15_bznsyp_tts.eval_v15 import _dtw_align_path

prior = ab.prior
OUT = prior.SAMPLES / "lpc_residual_attribution"
MODES = (
    "A_bdl_bdl",
    "B_rms_rms",
    "C_bdl_rms",
    "D_rms_bdl",
    "C06_bdl_rms06",
    "D06_rms_bdl06",
)


def evaluate_sentence(row, takes, centers, *, save_dir: Path | None = None):
    sid = row["sentence"]
    axis = centers["rms"] - centers["bdl"]
    hz = np.fft.rfftfreq(N_FFT, 1.0 / SR)
    w6 = 0.5 * (1.0 - np.cos(np.pi * np.clip((hz - 5500.0) / 1000.0, 0.0, 1.0)))

    real_waves = {
        sp: prior._rms_norm(prior.data.active_region(takes[sp, sid]), target_dbfs=-20)
        for sp in prior.READERS
    }
    real_ctrls = {sp: measured_controls(real_waves[sp]) for sp in prior.READERS}
    gold_mel24 = {sp: prior.mel_frames(real_waves[sp], SR) for sp in prior.READERS}
    gold_mel12 = {sp: prior.mel_frames(resample_poly(real_waves[sp], 1, 2), SR // 2) for sp in prior.READERS}

    report = {}
    for car_sp in prior.READERS:
        oth_sp = "rms" if car_sp == "bdl" else "bdl"
        c_car = real_ctrls[car_sp]
        c_oth = real_ctrls[oth_sp]
        f1, a1 = alignment_features(real_waves[car_sp], c_car)
        f2, _ = alignment_features(real_waves[oth_sp], c_oth)
        p1, p2 = _dtw_align_path(f1, f2)
        fm = frame_map(c_car, c_oth, p1, p2)
        vm = fm.valid & a1 & c_car.voiced & (fm.sample(c_oth.voiced.astype(float)) > 0.5)

        e_car = c_car.log_env[vm]
        e_oth = fm.sample(c_oth.log_env)[vm]
        e_car0 = e_car - e_car.mean(axis=1, keepdims=True)
        e_oth0 = e_oth - e_oth.mean(axis=1, keepdims=True)

        e_bdl0, e_rms0 = (e_car0, e_oth0) if car_sp == "bdl" else (e_oth0, e_car0)
        a_bdl, g_bdl = env_to_lpc(e_bdl0, order=24, n_fft=N_FFT)
        a_rms, g_rms = env_to_lpc(e_rms0, order=24, n_fft=N_FFT)
        lp_bdl0 = lpc_to_log_env(a_bdl, g_bdl, n_fft=N_FFT)
        lp_bdl0 -= lp_bdl0.mean(axis=1, keepdims=True)
        lp_rms0 = lpc_to_log_env(a_rms, g_rms, n_fft=N_FFT)
        lp_rms0 -= lp_rms0.mean(axis=1, keepdims=True)

        res_bdl = e_bdl0 - lp_bdl0
        res_rms = e_rms0 - lp_rms0
        assert float(np.max(np.abs((lp_bdl0 + res_bdl) - e_bdl0))) < 1e-12
        assert float(np.max(np.abs((lp_rms0 + res_rms) - e_rms0))) < 1e-12

        res_rms06 = (1.0 - w6[None, :]) * res_rms + w6[None, :] * res_bdl
        res_bdl06 = (1.0 - w6[None, :]) * res_bdl + w6[None, :] * res_rms

        combos = {
            "A_bdl_bdl": lp_bdl0 + res_bdl,
            "B_rms_rms": lp_rms0 + res_rms,
            "C_bdl_rms": lp_bdl0 + res_rms,
            "D_rms_bdl": lp_rms0 + res_bdl,
            "C06_bdl_rms06": lp_bdl0 + res_rms06,
            "D06_rms_bdl06": lp_rms0 + res_bdl06,
        }

        cells = {}
        tracks = {"recorded": real_waves[car_sp]}
        for mode, env_vm in combos.items():
            shape = c_car.log_env.copy()
            shape[vm] = env_vm
            c_mod = exchange_envelope(c_car, shape, vm)
            assert_matched(c_car, c_mod, vm)
            raw = ab.synthesize_larynx_v2_tapered(
                c_mod,
                glottal_mode="parametric_lf",
                pulse_edge_taper=64,
                subharm_strength=0.0,
                uv_level_boost_db=0.0,
                seed=123,
            )
            wn = prior._rms_norm(prior.data.active_region(raw), target_dbfs=-20)
            tracks[mode] = wn
            wn12 = resample_poly(wn, 1, 2)
            pt = prior.descriptor(wn).ravel()
            cells[mode] = dict(
                mel_bdl=prior.score(gold_mel24["bdl"], wn),
                mel_rms=prior.score(gold_mel24["rms"], wn),
                mel6k_bdl=prior.score(gold_mel12["bdl"], wn12, sr=SR // 2),
                mel6k_rms=prior.score(gold_mel12["rms"], wn12, sr=SR // 2),
                dist_bdl=prior.paired_rms(pt, centers["bdl"]),
                dist_rms=prior.paired_rms(pt, centers["rms"]),
                gallery_axis=float((pt - centers["bdl"]) @ axis / (axis @ axis)),
                seam_flux_p95=_seam_flux_p95(wn, np.ones(len(c_mod.voiced), dtype=bool)),
            )

        report[car_sp] = dict(n_common_voiced=int(vm.sum()), cells=cells)
        if save_dir is not None:
            keep = {k: tracks[k] for k in (*MODES, "recorded")}
            prior.write_listening_wavs(save_dir, f"{sid}_{car_sp}", keep)

    return dict(sentence=sid, text=row["text"], carriers=report)


def summarize(rows):
    metrics = ("mel_bdl", "mel_rms", "mel6k_bdl", "mel6k_rms", "dist_bdl", "dist_rms", "gallery_axis", "seam_flux_p95")
    draws = np.random.default_rng(302907).integers(0, len(rows), size=(10000, len(rows)))
    contrasts = (
        ("pole_D_minus_A", "D_rms_bdl", "A_bdl_bdl"),
        ("pole_B_minus_C", "B_rms_rms", "C_bdl_rms"),
        ("res_C_minus_A", "C_bdl_rms", "A_bdl_bdl"),
        ("res_B_minus_D", "B_rms_rms", "D_rms_bdl"),
        ("res06_C06_minus_A", "C06_bdl_rms06", "A_bdl_bdl"),
        ("res06_B_minus_D06", "B_rms_rms", "D06_rms_bdl06"),
        ("showdown_C_minus_D", "C_bdl_rms", "D_rms_bdl"),
        ("showdown06_C06_minus_D06", "C06_bdl_rms06", "D06_rms_bdl06"),
    )
    out = {}
    for car_sp in prior.READERS:
        ratings = [r["carriers"][car_sp] for r in rows]
        means = {
            m: {k: float(np.mean([x["cells"][m][k] for x in ratings])) for k in metrics}
            for m in MODES
        }
        ci = {}
        for cname, a, b in contrasts:
            ci[cname] = {}
            for k in ("gallery_axis", "mel6k_bdl", "mel6k_rms", "mel_bdl", "mel_rms", "dist_bdl", "dist_rms"):
                diff = np.array([x["cells"][a][k] - x["cells"][b][k] for x in ratings])
                ci[cname][k] = dict(
                    mean=float(diff.mean()),
                    ci95=np.quantile(diff[draws].mean(axis=1), (0.025, 0.975)).tolist(),
                )
        out[car_sp] = dict(means=means, contrasts=ci)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    dev_rows = prior.load_json(prior.SAMPLES / "audible_bank_transfer/protocol.json")["rows"]
    unseen_rows = prior.load_json(prior.SAMPLES / "voicecue_unseen/protocol.json")["rows"]
    b0427_row = next(r for r in unseen_rows if r["sentence"] == "b0427")

    centers, _, _ = prior.real_centers()
    takes = prior.recordings([*dev_rows, b0427_row])

    dev_res = []
    for i, r in enumerate(dev_rows):
        res = evaluate_sentence(r, takes, centers)
        dev_res.append(res)
        print(f"dev {i + 1}/20 ({r['sentence']}) done", flush=True)
    b0427_res = evaluate_sentence(b0427_row, takes, centers, save_dir=OUT)
    print("b0427 listening WAVs saved", flush=True)

    dev_sum = summarize(dev_res)
    print("\n=== 20-DEV 4-CELL LPC vs RESIDUAL ATTRIBUTION ===")
    for car_sp in prior.READERS:
        print(f"[Carrier: {car_sp.upper()}] (gallery_axis: 0=BDL, 1=RMS)")
        for m in MODES:
            c = dev_sum[car_sp]["means"][m]
            print(
                f"  {m:15s} | mel_bdl={c['mel_bdl']:.3f} mel_rms={c['mel_rms']:.3f} | "
                f"6k_bdl={c['mel6k_bdl']:.3f} 6k_rms={c['mel6k_rms']:.3f} | "
                f"d_bdl={c['dist_bdl']:.3f} d_rms={c['dist_rms']:.3f} ax={c['gallery_axis']:+.3f} flux={c['seam_flux_p95']:.2f}"
            )
        print("  -- Paired 95% CIs --")
        for cname, vals in dev_sum[car_sp]["contrasts"].items():
            ax = vals["gallery_axis"]
            m6b = vals["mel6k_bdl"]
            m6r = vals["mel6k_rms"]
            print(
                f"    {cname:25s}: d_ax={ax['mean']:+.3f}[{ax['ci95'][0]:+.3f},{ax['ci95'][1]:+.3f}] | "
                f"d_6k_bdl={m6b['mean']:+.3f}[{m6b['ci95'][0]:+.3f},{m6b['ci95'][1]:+.3f}] | "
                f"d_6k_rms={m6r['mean']:+.3f}[{m6r['ci95'][0]:+.3f},{m6r['ci95'][1]:+.3f}]"
            )

    print("\n=== b0427 DIAGNOSTIC ===")
    for car_sp in prior.READERS:
        print(f"[Carrier: {car_sp.upper()}]")
        for m in MODES:
            c = b0427_res["carriers"][car_sp]["cells"][m]
            print(
                f"  {m:15s} | mel_bdl={c['mel_bdl']:.3f} mel_rms={c['mel_rms']:.3f} | "
                f"6k_bdl={c['mel6k_bdl']:.3f} 6k_rms={c['mel6k_rms']:.3f} | ax={c['gallery_axis']:+.3f} flux={c['seam_flux_p95']:.2f}"
            )

    prior.write_json(OUT / "results.json", dict(dev=dev_res, b0427=b0427_res))
    prior.write_json(OUT / "summary.json", dict(dev=dev_sum))


if __name__ == "__main__":
    main()
