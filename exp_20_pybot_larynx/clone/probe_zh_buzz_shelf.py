"""Fit one voiced high-shelf gain on development recordings; confirm on untouched texts.

The two original listening sentences are repeated as demonstrations only.
"""

from __future__ import annotations
import json
import numpy as np
from scipy.signal import firwin, fftconvolve
from scipy.ndimage import gaussian_filter1d
from exp_20_pybot_larynx import SR, HOP
from exp_20_pybot_larynx.acoustics.knowledge import get_splits, load_v15_index_cached
from exp_20_pybot_larynx.clone import probe_zh_buzz_followup as prev
from exp_20_pybot_larynx.clone.probe_c0_vowel_controls import write_listening_wavs
from exp_20_pybot_larynx.clone.synthesize_native_zh import NativeMandarinRenderer
from exp_v5_eval.metrics import compute_spectral_distances
from pybot_webui import engine

OUT = prev.OUT / "high_shelf"
HP = firwin(161, 2650, pass_zero=False, fs=SR)


def high_shelf(wav, voiced, gain_db):
    """Linear-phase high shelf, gated by the original generated voicing mask."""
    gate = np.repeat(voiced.astype(float), HOP)
    gate = np.pad(gate, (0, max(0, len(wav) - len(gate))), mode="edge")[: len(wav)]
    gate = gaussian_filter1d(gate, SR * 0.008)
    return wav + (10 ** (gain_db / 20) - 1) * gate * fftconvolve(wav, HP, mode="same")


def one(studio, frozen, uid, meta, gain, keep):
    dry, ctrl, kw = prev.calibration.capture(studio, uid, meta["text"])
    corrected = prev.calibration.change_controls(
        ctrl, prev.calibration.correction(ctrl, frozen._source), *frozen._source_gains
    )
    current = prev.eq.apply_calibration(
        engine.normalize_audio(prev.synthesize_larynx_v2(corrected, **kw)),
        frozen._eq,
        "local",
        frozen._eq_gain,
    )
    candidate = high_shelf(current, ctrl.voiced, gain)
    ref = prev.eq._rms_norm(
        prev.eq._active_slice(
            prev.eq.read_bznsyp_wav_24k(
                prev.EXP_DIR.parent / "legacy" / meta["wav_path"]
            ),
            None,
            None,
        ),
        target_dbfs=-20,
    )
    c0 = prev.synthesize_larynx_v2(
        prev.measured_controls(ref),
        **{**kw, "subharm_strength": 0.0, "uv_level_boost_db": 0.0},
    )
    waves = {
        k: prev.eq._rms_norm(prev.eq._active_slice(w, None, None), target_dbfs=-20)
        for k, w in dict(studio=dry, current=current, shelf=candidate).items()
    }
    waves["real"] = ref
    waves["c0"] = prev.eq._rms_norm(c0, target_dbfs=-20)
    scores = {}
    for name, w in waves.items():
        scores[name] = prev.periodicity(w)
        scores[name]["mel_lsd_db"] = compute_spectral_distances(ref, w, sr=SR)[
            "mel_lsd_db"
        ]
    if keep:
        write_listening_wavs(OUT, uid, waves)
    return dict(uid=uid, text=meta["text"], observed=scores)


def summary(rows):
    means = prev.summarize(rows)
    for name in means:
        err = [
            r["observed"][name]["high_low_db"] - r["observed"]["real"]["high_low_db"]
            for r in rows
        ]
        means[name]["energy_bias_db"] = float(np.mean(err))
        means[name]["energy_mae_db"] = float(np.abs(err).mean())
    return means


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lock = json.loads((prev.OUT / "dev_lock.json").read_text("utf8"))
    _, _, all_held = get_splits()
    confirm = [uid for uid in all_held if uid not in set(lock["test_ids"])]
    assert len(confirm) == 10 and set(confirm).isdisjoint(lock["test_ids"])
    dev = lock["dev_rows"]
    errors = np.array(
        [
            r["observed"]["real"]["high_low_db"]
            - r["observed"]["current"]["high_low_db"]
            for r in dev
        ]
    )
    gain = float(np.clip(np.median(errors), -6, 6))
    protocol = dict(
        dev=lock["dev_ids"],
        gain_db=gain,
        confirm=confirm,
        demonstrations=all_held[:2],
        discovery=lock["test_ids"],
        method="Median over 12 development texts of real minus current voiced high/low dB; clamp to +/-6 dB. Multiply >~3.3 kHz by that fixed gain gated by generated voicing. Original ten discovery texts excluded from confirm; first two repeats only for audition.",
    )
    (OUT / "dev_lock.json").write_text(json.dumps(protocol, indent=2), "utf8")
    studio = engine.LarynxStudioEngine()
    studio.ensure_ready()
    frozen = NativeMandarinRenderer()
    corpus = load_v15_index_cached()["held_utt_metas"]
    result = dict(protocol)
    for name, ids in (("demonstrations", all_held[:2]), ("confirm", confirm)):
        rows = [
            one(studio, frozen, u, corpus[u], gain, name == "demonstrations" or i < 2)
            for i, u in enumerate(ids)
        ]
        result[name + "_rows"] = rows
        result[name + "_summary"] = summary(rows)
        (OUT / "results.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False), "utf8"
        )
        print(
            name,
            gain,
            {
                k: (round(v["energy_mae_db"], 3), round(v["mel_lsd_db"], 3))
                for k, v in summary(rows).items()
            },
            flush=True,
        )


if __name__ == "__main__":
    main()
