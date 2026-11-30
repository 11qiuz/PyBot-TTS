"""Confirm the locked pure-DSP anti-buzz recipe on the 12 frozen unseen texts."""

from __future__ import annotations

import hashlib
import pickle
from pathlib import Path

import numpy as np

from exp_20_pybot_larynx.clone import probe_rms_antibuzz_dsp as dev
from exp_20_pybot_larynx.clone.probe_arctic_label_bank import LabeledBank

prior = dev.prior
unlock = dev.unlock
DEV_DIR = dev.OUT
OUT = prior.SAMPLES / "rms_antibuzz_unseen"
SAVE_SIDS = frozenset({"b0427", "b0438"})


def paired_bootstrap(rows, same_mode: str, clock_mode: str):
    draws = np.random.default_rng(302906).integers(0, len(rows), size=(10000, len(rows)))
    metrics = (
        "take_mel",
        "dur_rel_err",
        "gallery_dist",
        "rho_lo",
        "rho_mid",
        "rho_high",
        "v_air",
        "err_rho_mid",
        "err_rho_high",
        "err_v_air",
    )
    pairs = (
        (same_mode, "prod_base", "same_minus_base"),
        (clock_mode, "prod_base", "clock_minus_base"),
        (clock_mode, "c0", "clock_minus_c0"),
    )
    out = {}
    for sp in prior.READERS:
        ratings = [r["speakers"][sp] for r in rows]
        sp_out = {}
        for a, b, label in pairs:
            sp_out[label] = {}
            for m in metrics:
                diff = np.array([x["cells"][a][m] - x["cells"][b][m] for x in ratings])
                sp_out[label][m] = dict(
                    mean=float(diff.mean()),
                    lower=int((diff < 0).sum()),
                    ci95=np.quantile(diff[draws].mean(axis=1), (0.025, 0.975)).tolist(),
                )
        out[sp] = sp_out
    return out


def print_paired(paired):
    metrics = ("take_mel", "gallery_dist", "err_rho_mid", "err_rho_high", "err_v_air", "v_air")
    print("\n=== UNSEEN PAIRED BOOTSTRAP 95% CIs (n=12, 10,000 draws) ===")
    for sp in prior.READERS:
        print(f"[{sp.upper()}]")
        for key, vals in paired[sp].items():
            parts = []
            for m in metrics:
                v = vals[m]
                lo, hi = v["ci95"]
                parts.append(f"{m}={v['mean']:+.3f}[{lo:+.3f},{hi:+.3f}]({v['lower']}/12)")
            print(f"  {key:18s}: " + " | ".join(parts))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    locked = prior.load_json(DEV_DIR / "locked.json")
    dev_sha = hashlib.sha256(Path(dev.__file__).read_bytes()).hexdigest()
    assert locked["code_sha256"] == dev_sha, "locked.json does not match probe_rms_antibuzz_dsp.py"

    same_mode = locked["locked_same_clock"]
    clock_mode = locked["locked_with_clock"]
    modes = ("prod_base", same_mode, clock_mode, "c0")
    save_modes = ("prod_base", same_mode, clock_mode, "c0", "recorded")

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
        locked_same_clock=same_mode,
        locked_with_clock=clock_mode,
        modes=list(modes),
        design=(
            "Locked strictly on 20 dev texts (samples/rms_antibuzz_dev/locked.json) before loading unseen audio. "
            "Tests band-selective BAP (b0<=0.18, b1..b5 alpha=0.85 LabeledBank) + glottal AM / pulse-OLA click "
            "remediation with and without 199-utt speaking-rate clock unlock."
        ),
        sentences=unseen_rows,
        anchor=anchor,
        dev_py_sha256=dev_sha,
        locked_sha256=hashlib.sha256((DEV_DIR / "locked.json").read_bytes()).hexdigest(),
    )
    prior.write_json(OUT / "protocol.json", protocol)

    bundle = pickle.loads((unlock.OUT / "unlock_models_199.pkl").read_bytes())
    studio = prior.PhoneCapture()
    centers, _, _ = prior.real_centers()
    label_banks = {s: LabeledBank.load(unlock.sharp.BANK_PATH / f"test_{s}_bank.npz") for s in prior.READERS}
    takes = prior.recordings([anchor, *unseen_rows])

    anchor_res = dev.evaluate_sentence(studio, anchor, takes, centers, bundle, label_banks, modes)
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
            modes,
            save_dir=(OUT if sid in SAVE_SIDS else None),
            save_modes=(save_modes if sid in SAVE_SIDS else ()),
        )
        rows.append(res)
        print(f"unseen {i + 1}/12 ({sid}) done", flush=True)

    unseen_sum = dev.summarize_rows(rows)
    anchor_sum = dev.summarize_rows([anchor_res])
    paired = paired_bootstrap(rows, same_mode, clock_mode)

    dev.print_summary("UNSEEN 12 SENTENCES", unseen_sum, modes)
    print_paired(paired)

    prior.write_json(OUT / "results.json", dict(anchor=anchor_res, rows=rows))
    prior.write_json(OUT / "summary.json", dict(unseen=unseen_sum, paired=paired, anchor=anchor_sum))


if __name__ == "__main__":
    main()
