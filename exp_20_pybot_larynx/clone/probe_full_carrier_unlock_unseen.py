"""Confirm the locked full-carrier unlock (clock + bap50) on the 12 frozen unseen texts."""

from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

import numpy as np

from exp_20_pybot_larynx.clone import probe_full_carrier_unlock as dev
from exp_20_pybot_larynx.clone.probe_arctic_label_bank import LabeledBank

prior = dev.prior
sharp = dev.sharp
DEV_DIR = dev.OUT
OUT = prior.SAMPLES / "full_carrier_unlock_unseen"
SAVE_SIDS = frozenset({"b0427", "b0438"})
SAVE_MODES = ("prod_base", "full_unlock", "c0", "recorded")


def paired_bootstrap(rows):
    draws = np.random.default_rng(302905).integers(0, len(rows), size=(10000, len(rows)))
    metrics = ("take_mel", "dur_rel_err", "lv_std_err", "f0_med_err", "gallery_dist", "seam_flux_p95", "rho_high")
    pairs = (
        ("full_unlock", "prod_base"),
        ("full_unlock", "other_full_unlock"),
        ("full_unlock", "other_same_clock"),
        ("full_unlock", "c0"),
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


def print_paired(paired):
    metrics = ("take_mel", "dur_rel_err", "f0_med_err", "gallery_dist", "rho_high")
    print("\n=== UNSEEN PAIRED BOOTSTRAP 95% CIs (n=12, 10,000 draws) ===")
    for sp in prior.READERS:
        print(f"[{sp.upper()}]")
        for key, vals in paired[sp].items():
            parts = []
            for m in metrics:
                v = vals[m]
                lo, hi = v["ci95"]
                parts.append(f"{m}={v['mean']:+.3f}[{lo:+.3f},{hi:+.3f}]({v['lower']}/12)")
            print(f"  {key:34s}: " + " | ".join(parts))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bundle_path = DEV_DIR / "unlock_models_199.pkl"
    bundle = pickle.loads(bundle_path.read_bytes())
    unlock_sha = hashlib.sha256(Path(dev.__file__).read_bytes()).hexdigest()
    assert bundle["code_sha256"] == unlock_sha, "unlock_models_199.pkl does not match probe_full_carrier_unlock.py"

    unseen_proto = prior.load_json(prior.SAMPLES / "voicecue_unseen/protocol.json")
    unseen_rows = unseen_proto["rows"]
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
        recipe="clock + bap50",
        modes=["prod_base", "full_unlock", "other_same_clock", "other_full_unlock", "c0"],
        design=(
            "Locked strictly from the 20-sentence dev benchmark (samples/full_carrier_unlock_dev/summary.json) "
            "before loading unseen audio. Applies 199-utt enrollment speaking-rate + LabeledBank phone/pause "
            "retime (_apply_clock) and alpha=0.50 LabeledBank voiced/frame bap blend (_apply_bap) on top of "
            "production synthesize_arctic_phone.py."
        ),
        sentences=unseen_rows,
        anchor=anchor,
        unlock_py_sha256=unlock_sha,
        models_199_sha256=hashlib.sha256(bundle_path.read_bytes()).hexdigest(),
        dev_summary_sha256=hashlib.sha256((DEV_DIR / "summary.json").read_bytes()).hexdigest(),
    )
    prior.write_json(OUT / "protocol.json", protocol)

    studio = prior.PhoneCapture()
    centers, _, _ = prior.real_centers()
    label_banks = {s: LabeledBank.load(sharp.BANK_PATH / f"test_{s}_bank.npz") for s in prior.READERS}
    takes = prior.recordings([anchor, *unseen_rows])

    anchor_res = dev.evaluate_sentence(
        studio, anchor, takes, centers, bundle, label_banks, include_ladder=False
    )
    rows = []
    for i, r in enumerate(unseen_rows):
        sid = r["sentence"]
        res = dev.evaluate_sentence(
            studio,
            r,
            takes,
            centers,
            bundle,
            label_banks,
            include_ladder=False,
            save_dir=(OUT if sid in SAVE_SIDS else None),
            save_modes=(SAVE_MODES if sid in SAVE_SIDS else ()),
        )
        rows.append(res)
        print(f"unseen {i + 1}/12 ({sid}) done", flush=True)

    unseen_sum = dev.summarize_rows(rows)
    anchor_sum = dev.summarize_rows([anchor_res])
    paired = paired_bootstrap(rows)

    dev.print_summary("UNSEEN 12 SENTENCES", unseen_sum)
    for sp in prior.READERS:
        wins_full = {k: v for k, v in unseen_sum[sp]["other_full_unlock"].items() if k.startswith("own_better_than_")}
        wins_same = {k: v for k, v in unseen_sum[sp]["other_same_clock"].items() if k.startswith("own_better_than_")}
        print(f"  {sp.upper()} swap other_full_unlock wins (out of 12):", wins_full)
        print(f"  {sp.upper()} swap other_same_clock  wins (out of 12):", wins_same)
    print_paired(paired)

    prior.write_json(OUT / "results.json", dict(anchor=anchor_res, rows=rows))
    prior.write_json(OUT / "summary.json", dict(unseen=unseen_sum, paired=paired, anchor=anchor_sum))


if __name__ == "__main__":
    main()
