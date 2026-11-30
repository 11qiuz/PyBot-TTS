"""Orthogonal causal decomposition of oracle minus baseline voiced log_env on the VOICE-CUE carrier."""

from __future__ import annotations

import numpy as np
from scipy.fft import dct, idct
from scipy.ndimage import distance_transform_edt

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone import probe_voicecue_sharpness as sharp
from exp_20_pybot_larynx.clone.probe_bank01_oracle import measured_region
from exp_20_pybot_larynx.clone.probe_c0_vowel_controls import assert_matched
from exp_20_pybot_larynx.clone.probe_english_envelope import exchange_envelope
from exp_20_pybot_larynx.clone.probe_timbre_coupling_cross import aligned_carriers
from exp_20_pybot_larynx.clone.probe_timbre_coupling_native import mel_contour

prior = sharp.prior
OUT = prior.SAMPLES / "voicecue_oracle_ablation"

SPLITS = (
    ("cep24", "fine25plus"),
    ("cep80", "highq81"),
    ("tokmean", "tokmot"),
    ("low1500", "high1500"),
)
MODES = ("base", "cep24", "fine25plus", "cep80", "highq81", "tokmean", "tokmot", "low1500", "high1500", "full")


def _recombine_check(base, full, edit_a, edit_b, mask, opts=None, full_wav=None):
    combined = exchange_envelope(base, edit_a.log_env + (edit_b.log_env - base.log_env), mask)
    assert_matched(base, combined, mask)
    ctrl_err = float(np.max(np.abs(combined.log_env - full.log_env)))
    assert ctrl_err < 1e-10, f"Control recombination error {ctrl_err}"
    wave_err = None
    if opts is not None and full_wav is not None:
        wav_c = prior.synthesize_larynx_v2(combined, **opts)
        wave_err = float(np.max(np.abs(wav_c - full_wav)))
        assert wave_err < 1e-7, f"Waveform recombination error {wave_err}"
    return ctrl_err, wave_err


def _rms_residual_after_gain(wave: np.ndarray, ref_path) -> float:
    old = prior.data.read_wav_24k(ref_path).astype(float)
    x = wave.astype(float)
    assert len(old) == len(x), f"Length mismatch {len(x)} vs {len(old)}"
    gain = (x @ old) / (x @ x)
    res = float(np.sqrt(np.mean((old - gain * x) ** 2)))
    assert res < 1e-4, f"Archived mismatch {res} vs {ref_path}"
    return res


def decompose_bdl(base, measured_bdl, spans, mask, opts=None, check_wave: bool = False):
    diff = measured_bdl.log_env - base.log_env
    diff -= diff.mean(axis=1, keepdims=True)
    dist = distance_transform_edt(np.pad(mask, 1))[1:-1]
    taper = 0.5 - 0.5 * np.cos(np.pi * np.minimum(dist / 3.0, 1.0))

    full_ref = measured_region(base, measured_bdl, mask)
    full = exchange_envelope(base, base.log_env + taper[:, None] * diff, mask)
    assert_matched(base, full, mask)
    assert float(np.max(np.abs(full.log_env - full_ref.log_env))) < 1e-10

    full_wav = prior.synthesize_larynx_v2(full, **opts) if (check_wave and opts is not None) else None

    # 1. DCT splits: cep24 vs fine25plus, cep80 vs highq81
    cep = dct(diff, norm="ortho", axis=1)
    cep[:, 0] = 0.0

    def from_dct_range(lo, hi):
        c = np.zeros_like(cep)
        c[:, lo:hi] = cep[:, lo:hi]
        return idct(c, norm="ortho", axis=1)

    p_cep24 = from_dct_range(1, 25)
    p_fine25 = from_dct_range(25, cep.shape[1])
    assert float(np.max(np.abs((p_cep24 + p_fine25) - diff))) < 1e-10

    p_cep80 = from_dct_range(1, 81)
    p_highq81 = from_dct_range(81, cep.shape[1])
    assert float(np.max(np.abs((p_cep80 + p_highq81) - diff))) < 1e-10

    # 2. Token mean vs within-token motion (exact weighted LS per span)
    p_tokmean = np.zeros_like(diff)
    for sp in spans:
        ix = np.flatnonzero(mask[sp.start : sp.end]) + sp.start
        if ix.size:
            p_tokmean[ix] = np.average(diff[ix], axis=0, weights=taper[ix] ** 2)
    p_tokmot = diff - p_tokmean

    # 3. Low (<1500 Hz) vs High (>=1500 Hz) with smooth 1350-1650 Hz raised-cosine crossover
    freqs = np.linspace(0.0, SR / 2.0, diff.shape[1])
    w_low = np.where(
        freqs <= 1350.0,
        1.0,
        np.where(freqs >= 1650.0, 0.0, 0.5 * (1.0 + np.cos(np.pi * (freqs - 1350.0) / 300.0))),
    )
    w_high = 1.0 - w_low
    p_low = diff * w_low[None, :]
    p_high = diff * w_high[None, :]
    assert float(np.max(np.abs((p_low + p_high) - diff))) < 1e-12

    parts = {
        "cep24": p_cep24,
        "fine25plus": p_fine25,
        "cep80": p_cep80,
        "highq81": p_highq81,
        "tokmean": p_tokmean,
        "tokmot": p_tokmot,
        "low1500": p_low,
        "high1500": p_high,
    }
    variants = {"base": base, "full": full}
    for name, part in parts.items():
        ed = exchange_envelope(base, base.log_env + taper[:, None] * part, mask)
        assert_matched(base, ed, mask)
        variants[name] = ed

    checks = {}
    for a, b in SPLITS:
        c_err, w_err = _recombine_check(base, full, variants[a], variants[b], mask, opts, full_wav)
        checks[f"{a}_plus_{b}"] = dict(control_max=c_err, wave_max=w_err)

    return variants, checks


def _half_metrics(wav, bdl_ora_wav, rms_ora_wav, ctrl, mask, cut_frame):
    m1 = mask.copy()
    m1[cut_frame:] = False
    m2 = mask.copy()
    m2[:cut_frame] = False

    s_wav = mel_contour(wav, ctrl, np.ones_like(mask))
    s_ora = mel_contour(bdl_ora_wav, ctrl, np.ones_like(mask))

    cb = sharp.measured_controls(bdl_ora_wav)
    cr = sharp.measured_controls(rms_ora_wav)
    cx = sharp.measured_controls(wav)
    n = min(len(cb.voiced), len(cr.voiced), len(cx.voiced), len(mask))
    freqs = np.linspace(0.0, SR / 2.0, cb.log_env.shape[1])
    m8 = freqs <= 8000.0

    def ax_slice(sl_mask):
        v = cx.voiced[:n] & cb.voiced[:n] & cr.voiced[:n] & sl_mask[:n]
        X = (cx.log_env[:n][v] * sharp.DB)
        B = (cb.log_env[:n][v] * sharp.DB)
        R = (cr.log_env[:n][v] * sharp.DB)
        X = (X - X.mean(1, keepdims=True))[:, m8]
        B = (B - B.mean(1, keepdims=True))[:, m8]
        R = (R - R.mean(1, keepdims=True))[:, m8]
        D = R - B
        return float(np.sum((X - B) * D) / (np.sum(D ** 2) + 1e-12))

    return dict(
        to_oracle_h1=prior.paired_rms(s_wav[m1], s_ora[m1]),
        to_oracle_h2=prior.paired_rms(s_wav[m2], s_ora[m2]),
        ax_tot_h1=ax_slice(m1),
        ax_tot_h2=ax_slice(m2),
    )


def run_sentence(studio, banks, calibration, row, takes, *, save: bool = False):
    sid = row["sentence"]
    perf, opts, clip, spans, controls = sharp.setup_fast(studio, banks, calibration, row)
    plan_phones = sharp._span_meta(row["text"], spans)
    natural = {
        sp: prior._rms_norm(prior.data.active_region(takes[sp, sid]), target_dbfs=-20)
        for sp in prior.READERS
    }
    measured, common, _ = aligned_carriers(clip, perf, natural)
    phones = np.zeros(len(perf.voiced), dtype=bool)
    for s in spans:
        phones[s.start : s.end] = True
    voiced = phones & perf.voiced
    mask = voiced & common

    variants, checks = decompose_bdl(controls["bdl"], measured["bdl"], spans, mask, opts=opts, check_wave=(sid == "b0303"))
    rms_oracle_ctrl = measured_region(controls["rms"], measured["rms"], mask)

    sounds = {k: prior.synthesize_larynx_v2(c, **opts) for k, c in variants.items()}
    rms_oracle_wav = prior.synthesize_larynx_v2(rms_oracle_ctrl, **opts)

    if sid == "b0303":
        checks["archived_b0303_shape_parts"] = {
            "tokmean": _rms_residual_after_gain(sounds["tokmean"], prior.SAMPLES / "voicecue_shape_parts/b0303_bdl_mean.wav"),
            "tokmot": _rms_residual_after_gain(sounds["tokmot"], prior.SAMPLES / "voicecue_shape_parts/b0303_bdl_motion.wav"),
            "full_parts": _rms_residual_after_gain(sounds["full"], prior.SAMPLES / "voicecue_shape_parts/b0303_bdl_full.wav"),
            "full_bank01": _rms_residual_after_gain(sounds["full"], prior.SAMPLES / "bank01_oracle/b0303_bdl_all_voiced.wav"),
        }

    gold_mel = prior.mel_frames(natural["bdl"], SR)
    shapes = {k: mel_contour(w, controls["bdl"], mask) for k, w in sounds.items()}

    sol_end = None
    if sid == "b0303":
        sol_end = max(sp.end for p, sp in zip(plan_phones, spans) if p["word"].lower() == "solicitors")

    cells = {}
    for k, wav in sounds.items():
        spec = sharp._spectral_metrics(wav, sounds["full"], rms_oracle_wav, "bdl")
        row_cell = dict(
            to_oracle=prior.paired_rms(shapes[k], shapes["full"]),
            take_mel=prior.score(gold_mel, prior._rms_norm(prior.data.active_region(wav), target_dbfs=-20)),
            seam_flux_p95=sharp._seam_flux_p95(wav, voiced),
            **spec,
        )
        if sol_end is not None:
            row_cell.update(_half_metrics(wav, sounds["full"], rms_oracle_wav, controls["bdl"], mask, sol_end))
        cells[k] = row_cell

    if save:
        prior.write_listening_wavs(OUT, f"{sid}_bdl", sounds)

    return dict(sentence=sid, text=row["text"], checks=checks, cells=cells)


def summarize(rows):
    keys = (
        "to_oracle",
        "take_mel",
        "ax_tot",
        "ax_mn",
        "ax_dyn",
        "dyn_std",
        "std38_6k",
        "dct9_25",
        "dct25_65",
        "seam_flux_p95",
    )
    out = {}
    for m in MODES:
        out[m] = {k: float(np.mean([r["cells"][m][k] for r in rows])) for k in keys}
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    studio = prior.PhoneCapture()
    banks = {s: prior.AcousticKnowledgeEnStage10.load(prior.MATCHED / f"bank_{s}.npz") for s in prior.READERS}
    calibration = sharp.load_or_build_calibration(studio, banks)

    dev_rows = prior.load_json(prior.SAMPLES / "audible_bank_transfer/protocol.json")["rows"]
    _, first, _ = prior.splits()
    anchor = next(r for r in first if r["sentence"] == "b0303")
    unseen_ids = {r["sentence"] for r in prior.load_json(prior.SAMPLES / "voicecue_unseen/protocol.json")["rows"]}
    assert not ({r["sentence"] for r in [anchor, *dev_rows]} & unseen_ids)

    takes = prior.recordings([anchor, *dev_rows])
    anchor_res = run_sentence(studio, banks, calibration, anchor, takes, save=True)
    print("b0303 checks:", anchor_res["checks"], flush=True)

    dev_res = []
    for i, r in enumerate(dev_rows):
        res = run_sentence(studio, banks, calibration, r, takes, save=(r["sentence"] == "b0368"))
        dev_res.append(res)
        print(f"dev {i + 1}/20 ({r['sentence']}) done", flush=True)

    dev_sum = summarize(dev_res)

    print("\n=== ANCHOR b0303 BDL (VOICE-CUE-04) ===")
    print(
        f"  {'mode':12s} | {'to_ora':6s} {'tk_mel':6s} | {'ax_tot':6s} {'ax_mn':6s} {'ax_dyn':6s} | "
        f"{'h1_ora':6s} {'h2_ora':6s} {'h1_ax':6s} {'h2_ax':6s} | {'dyn_s':5s} {'s38_6':5s} {'d9_25':5s} {'d25_65':6s} {'flux95':6s}"
    )
    for m in MODES:
        c = anchor_res["cells"][m]
        print(
            f"  {m:12s} | {c['to_oracle']:6.3f} {c['take_mel']:6.3f} | "
            f"{c['ax_tot']:+6.3f} {c['ax_mn']:+6.3f} {c['ax_dyn']:+6.3f} | "
            f"{c['to_oracle_h1']:6.3f} {c['to_oracle_h2']:6.3f} {c['ax_tot_h1']:+6.3f} {c['ax_tot_h2']:+6.3f} | "
            f"{c['dyn_std']:5.2f} {c['std38_6k']:5.2f} {c['dct9_25']:5.2f} {c['dct25_65']:6.2f} {c['seam_flux_p95']:6.2f}"
        )

    print("\n=== DEV 20 SENTENCES BDL (ORACLE ABLATION) ===")
    print(
        f"  {'mode':12s} | {'to_ora':6s} {'tk_mel':6s} | {'ax_tot':6s} {'ax_mn':6s} {'ax_dyn':6s} | "
        f"{'dyn_s':5s} {'s38_6':5s} {'d9_25':5s} {'d25_65':6s} {'flux95':6s}"
    )
    for m in MODES:
        c = dev_sum[m]
        print(
            f"  {m:12s} | {c['to_oracle']:6.3f} {c['take_mel']:6.3f} | "
            f"{c['ax_tot']:+6.3f} {c['ax_mn']:+6.3f} {c['ax_dyn']:+6.3f} | "
            f"{c['dyn_std']:5.2f} {c['std38_6k']:5.2f} {c['dct9_25']:5.2f} {c['dct25_65']:6.2f} {c['seam_flux_p95']:6.2f}"
        )

    prior.write_json(OUT / "results.json", dict(anchor=anchor_res, rows=dev_res))
    prior.write_json(OUT / "summary.json", dict(anchor=anchor_res["cells"], dev=dev_sum))


if __name__ == "__main__":
    main()
