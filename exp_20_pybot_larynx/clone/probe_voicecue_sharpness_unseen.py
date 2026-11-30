"""Confirm the locked sharpness predictors on the 12 frozen unseen matched texts."""

from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

import numpy as np

from exp_20_pybot_larynx.clone import probe_voicecue_sharpness as sharp
from exp_20_pybot_larynx.clone.probe_arctic_label_bank import LabeledBank

prior = sharp.prior
DEV_DIR = sharp.OUT
OUT = prior.SAMPLES / "voicecue_sharp_unseen"
LOCKED_PRIMARY = "gv_75_75"
LOCKED_SECONDARY = "combo_50_50"
MODES = (
    "base",
    "state48",
    "context199",
    "other_context199",
    "gv_75_75",
    "other_gv_75_75",
    "combo_50_50",
    "other_combo_50_50",
    "oracle",
)


def paired_bootstrap(rows, vowel_list):
    draws = np.random.default_rng(302903).integers(0, len(rows), size=(10000, len(rows)))
    metrics = ("to_oracle", "take_mel", "ax_tot", "ax_dyn", "dyn_std", "std38_6k", "dct9_25", "seam_flux_p95")
    pairs = (
        ("context199", "base"),
        ("context199", "state48"),
        ("gv_75_75", "base"),
        ("gv_75_75", "state48"),
        ("combo_50_50", "base"),
        ("combo_50_50", "state48"),
        ("context199", "other_context199"),
        ("gv_75_75", "other_gv_75_75"),
        ("combo_50_50", "other_combo_50_50"),
    )
    out = {}
    for sp in prior.READERS:
        ratings = [r["speakers"][sp] for r in rows]
        sp_out = {}
        for a, b in pairs:
            key = f"{a}_minus_{b}"
            sp_out[key] = {}
            for m in metrics:
                diff = np.array([x["cells"][a][m] - x["cells"][b][m] for x in ratings])
                sp_out[key][m] = dict(
                    mean=float(diff.mean()),
                    lower=int((diff < 0).sum()),
                    ci95=np.quantile(diff[draws].mean(axis=1), (0.025, 0.975)).tolist(),
                )
        out[sp] = sp_out
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bundle_path = DEV_DIR / "sharp_models_199.pkl"
    bundle = pickle.loads(bundle_path.read_bytes())
    sharp_sha = hashlib.sha256(Path(sharp.__file__).read_bytes()).hexdigest()
    assert bundle["code_sha256"] == sharp_sha, "sharp_models_199.pkl does not match probe_voicecue_sharpness.py"

    unseen_proto = prior.load_json(prior.SAMPLES / "voicecue_unseen/protocol.json")
    unseen_rows = unseen_proto["rows"]
    vowel_list = unseen_proto["vowel_list"]
    dev_rows = prior.load_json(prior.SAMPLES / "audible_bank_transfer/protocol.json")["rows"]
    _, first, _ = prior.splits()
    anchor = next(r for r in first if r["sentence"] == "b0303")

    enroll_ids = set(unseen_proto["train"])
    matched_ids = {r["id"] for r in prior.load_json(prior.MATCHED / "training.json")["selected"]}
    unseen_ids = {r["sentence"] for r in unseen_rows}
    dev_ids = {r["sentence"] for r in dev_rows}
    assert len(unseen_ids) == 12
    assert not (unseen_ids & (enroll_ids | matched_ids | dev_ids | {"b0303"}))

    protocol = dict(
        primary=LOCKED_PRIMARY,
        secondary=LOCKED_SECONDARY,
        modes=list(MODES),
        design=(
            "Locked strictly from the 20-sentence dev benchmark (samples/voicecue_sharp_dev/summary.json) "
            "before loading unseen audio. Primary: gv_75_75 (199-utt context199 + 5-fold OOF speaker "
            "sharpness & dynamic GV restoration at beta_sharp=0.75, beta_gv=0.75). Secondary: combo_50_50 "
            "(199-utt context199 + Viterbi-chained all-voiced LabeledBank detail at alpha=0.50 + OOF "
            "gv_sharp at beta_sharp=0.50, beta_gv=0.50). Both carry full swap-speaker controls on the "
            "exact VOICE-CUE BDL carrier."
        ),
        sentences=unseen_rows,
        anchor=anchor,
        sharp_py_sha256=sharp_sha,
        models_199_sha256=hashlib.sha256(bundle_path.read_bytes()).hexdigest(),
        dev_summary_sha256=hashlib.sha256((DEV_DIR / "summary.json").read_bytes()).hexdigest(),
    )
    prior.write_json(OUT / "protocol.json", protocol)

    studio = prior.PhoneCapture()
    banks = {s: prior.AcousticKnowledgeEnStage10.load(prior.MATCHED / f"bank_{s}.npz") for s in prior.READERS}
    calibration = sharp.load_or_build_calibration(studio, banks)
    models199 = bundle["models199"]
    gv_stats = bundle["gv_stats"]
    label_banks = {s: LabeledBank.load(sharp.BANK_PATH / f"test_{s}_bank.npz") for s in prior.READERS}
    state48_npz = prior.SAMPLES / "voicecue_unseen/voiced_48_models.npz"

    def make_variants(ctrl, sp_spans, plan_phones, sp):
        other_sp = "rms" if sp == "bdl" else "bdl"
        voiced, rel_lf0, rel_lv, base_cep, span_records = sharp._extract_utt_features_from_ctrl(
            ctrl, sp_spans, plan_phones
        )
        d_ctx, m_ctx = sharp._predict_cep_delta(base_cep, voiced, rel_lf0, rel_lv, span_records, sp, models199)
        d_oth, m_oth = sharp._predict_cep_delta(base_cep, voiced, rel_lf0, rel_lv, span_records, other_sp, models199)
        return {
            "base": ctrl,
            "state48": sharp.predict_state48(ctrl, sp_spans, sp, state48_npz)[0],
            "context199": sharp.apply_cep_delta(ctrl, d_ctx, m_ctx),
            "other_context199": sharp.apply_cep_delta(ctrl, d_oth, m_oth),
            "gv_75_75": sharp.predict_gv_sharp(
                ctrl, sp_spans, plan_phones, sp, models199, gv_stats, 0.75, 0.75
            )[0],
            "other_gv_75_75": sharp.predict_gv_sharp(
                ctrl, sp_spans, plan_phones, other_sp, models199, gv_stats, 0.75, 0.75
            )[0],
            "combo_50_50": sharp.predict_exemplar_voiced(
                ctrl, sp_spans, plan_phones, sp, models199, label_banks[sp], alpha=0.50,
                gv_stats=gv_stats, beta_sharp=0.50, beta_gv=0.50,
            )[0],
            "other_combo_50_50": sharp.predict_exemplar_voiced(
                ctrl, sp_spans, plan_phones, other_sp, models199, label_banks[other_sp], alpha=0.50,
                gv_stats=gv_stats, beta_sharp=0.50, beta_gv=0.50,
            )[0],
        }

    centers, _, _ = prior.real_centers()
    takes = prior.recordings([anchor, *unseen_rows])
    save_modes = ("base", "state48", "gv_75_75", "combo_50_50", "oracle")

    anchor_res = sharp.evaluate_sentence(
        studio, banks, calibration, anchor, takes, centers, make_variants,
        save_dir=DEV_DIR, save_modes=save_modes,
    )
    print("anchor b0303 WAVs saved & scored", flush=True)

    rows = []
    for i, r in enumerate(unseen_rows):
        res = sharp.evaluate_sentence(
            studio, banks, calibration, r, takes, centers, make_variants,
            save_dir=(OUT if i == 0 else None),
            save_modes=(save_modes if i == 0 else ()),
        )
        rows.append(res)
        print(f"unseen {i + 1}/12 ({r['sentence']}) done", flush=True)

    summary = sharp.summarize_rows(rows, vowel_list)
    paired = paired_bootstrap(rows, vowel_list)
    anchor_sum = sharp.summarize_rows([anchor_res], vowel_list)

    sharp.print_summary_table("UNSEEN 12 SENTENCES", summary, list(MODES))
    for sp in prior.READERS:
        print(f"\n[Swap-speaker win counts (out of 12) - {sp.upper()}]")
        for m in ("other_context199", "other_gv_75_75", "other_combo_50_50"):
            wins = {k: v for k, v in summary[sp][m].items() if k.startswith("own_better_than_")}
            print(f"  {m:18s}:", wins)

    prior.write_json(OUT / "results.json", dict(anchor=anchor_res, rows=rows))
    prior.write_json(OUT / "summary.json", dict(unseen=summary, paired=paired, anchor=anchor_sum))


if __name__ == "__main__":
    main()
