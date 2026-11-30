"""How does restoring measured spectral detail affect the previous English text release?

Diagnostic only. All interventions after the unmodified text render use the target take.
Run from the repository root as a module.
"""

import json

import numpy as np

from exp_20_pybot_larynx import EXP_DIR, SR
from exp_20_pybot_larynx.clone import bilingual_id_common as data
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames, score
from exp_20_pybot_larynx.clone.probe_english_envelope import (
    alignment_features,
    exchange_envelope,
    frame_map,
    log_level,
)
from exp_20_pybot_larynx.clone.probe_studio_en_base_floor import measured_controls
from exp_20_pybot_larynx.clone.synthesize_arctic_phone import synthesize
from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice, _rms_norm
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env, log_env_to_cep
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from exp_20_pybot_larynx.samples.english_buzz_20261127.measure import measures
from exp_v15_bznsyp_tts.eval_v15 import _dtw_align_path
from pybot_webui import engine

SAMPLES = EXP_DIR / "samples"
OUT = SAMPLES / "buzz_oracle_ladder"
PREVIOUS = ("a0258", "b0016")
DETAIL = (0, 0.25, 0.5, 0.75, 1.0)


class Capture(engine.LarynxStudioEngine):
    def synthesize_segment(self, *args, **kwargs):
        self.clip = super().synthesize_segment(*args, **kwargs)
        return self.clip

    def _render_larynx_v2(self, control, **kwargs):
        self.control, self.options = control.copy(), kwargs
        self.raw = super()._render_larynx_v2(control, **kwargs)
        return self.raw.copy()


def one(studio, speaker, sid, text, path):
    encoded = synthesize(text, speaker, studio=studio)
    base, options, raw = studio.control, studio.options, studio.raw
    # Same waveform and clock as the production render, including the English onset policy.
    clip_dbfs = studio.clip.params["target_dbfs"]
    normalized = engine.normalize_audio(raw, target_dbfs=clip_dbfs)
    assert encoded == engine.encode_wav_bytes(normalized)
    trimmed = _active_slice(normalized, None, None)
    start = (trimmed.ctypes.data - normalized.ctypes.data) // normalized.itemsize
    cut = slice(start, start + len(trimmed))
    real = _rms_norm(data.active_region(data.read_wav_24k(path)), target_dbfs=-20)
    truth = measured_controls(real)
    predicted, active = alignment_features(normalized, base)
    observed, _ = alignment_features(real, truth)
    dest, src = _dtw_align_path(predicted, observed)
    mapping = frame_map(base, truth, dest, src)
    valid = mapping.valid & active
    target_env = mapping.sample(truth.log_env)
    change = target_env - base.log_env
    broad = cep_to_log_env(log_env_to_cep(change, n_cep=24), n_bins=change.shape[1])
    fine = change - broad
    gold_mel = mel_frames(real, SR)

    def metrics(wav):
        m = measures(wav)
        return dict(mel=score(gold_mel, wav), rho=m["rho_high"], level=m["v_high"])

    reference = metrics(real)
    rows = {}
    for name, coarse_gain, detail_gain, use_bap in [
        ("current", 0.0, 0.0, False),
        *[(f"fine_{int(100 * f)}", 0.0, f, False) for f in DETAIL[1:]],
        ("broad_only", 1.0, 0.0, False),
        *[(f"broad_fine_{int(100 * f)}", 1.0, f, False) for f in DETAIL[1:-1]],
        ("all_shape", 1.0, 1.0, False),
        ("bap_only", 0.0, 0.0, True),
        ("all_shape_bap", 1.0, 1.0, True),
    ]:
        if coarse_gain or detail_gain:
            wanted = base.log_env + coarse_gain * broad + detail_gain * fine
            ctrl = exchange_envelope(base, wanted, valid)
            assert np.allclose(
                log_level(ctrl.log_env), log_level(base.log_env), atol=1e-12
            )
        else:
            ctrl = base.copy()
        if use_bap:
            ctrl.bap[valid] = mapping.sample(truth.bap)[valid]
        assert np.array_equal(ctrl.f0_hz, base.f0_hz)
        wave = (
            normalized
            if name == "current"
            else engine.normalize_audio(
                synthesize_larynx_v2(ctrl, **options), target_dbfs=clip_dbfs
            )
        )
        wav = _rms_norm(wave[cut], target_dbfs=-20)
        rows[name] = metrics(wav)
        if sid in PREVIOUS and name in (
            "current",
            "fine_50",
            "fine_100",
            "broad_only",
            "all_shape",
            "bap_only",
        ):
            (OUT / f"{speaker}_{sid}_{name}.wav").write_bytes(
                engine.encode_wav_bytes(wav)
            )
    return dict(
        speaker=speaker,
        sid=sid,
        text=text,
        fraction_active_supported=valid.sum() / active.sum(),
        real=reference,
        conditions=rows,
    )


def main():
    items = data.by_key(data.load_manifest())
    previous = [(k, items["bdl", k]["text"]) for k in PREVIOUS]
    fresh = json.loads(
        (SAMPLES / "arctic_fresh_texts/frozen_texts.json").read_text("utf8")
    )["rows"][:6]
    tests = previous + [(row["sentence"], row["text"]) for row in fresh]
    OUT.mkdir(exist_ok=True)
    studio = Capture()
    rows = []
    for sid, text in tests:
        for sp in ("bdl", "rms"):
            path = (
                data.REPO / items[sp, sid]["path"]
                if sid in PREVIOUS
                else SAMPLES / "arctic_fresh_texts" / "recordings" / f"{sp}_{sid}.wav"
            )
            rows.append(one(studio, sp, sid, text, path))
        print(sid, flush=True)
    summary = {}
    for name in rows[0]["conditions"]:
        x = [r["conditions"][name] for r in rows]
        summary[name] = dict(
            mel=float(np.mean([q["mel"] for q in x])),
            rho=float(np.mean([q["rho"] for q in x])),
            rho_error=float(
                np.mean([abs(q["rho"] - r["real"]["rho"]) for q, r in zip(x, rows)])
            ),
            high_level_error=float(
                np.mean([abs(q["level"] - r["real"]["level"]) for q, r in zip(x, rows)])
            ),
        )
    interaction = []
    for sid, _ in tests:
        per_sp = []
        for r in rows:
            if r["sid"] == sid:
                m = {k: v["mel"] for k, v in r["conditions"].items()}
                per_sp.append(
                    (m["broad_only"] - m["all_shape"]) - (m["current"] - m["fine_100"])
                )
        interaction.append(np.mean(per_sp))
    draws = np.random.default_rng(20261129).choice(
        interaction, (10000, len(interaction)), replace=True
    )
    out = dict(
        paired_extra_fine_gain_db=dict(
            mean=float(np.mean(interaction)),
            texts_positive=int(np.sum(np.array(interaction) > 0)),
            bootstrap95=np.quantile(draws.mean(1), [0.025, 0.975]).tolist(),
        ),
        method="Fixed production text F0, excitation settings, seed, framing, crop and envelope power. "
        "DCT modes 0..23 are coarse. Restore increasing fractions of the remainder of the own aligned "
        "measured envelope. BAP branches change six measured noise bands only on the same active valid frames. "
        "Oracle makes use of target recordings. Low-band pitch-estimated high-band correlation is a proxy; "
        "no threshold for audible buzz is known here.",
        rows=rows,
        summary=summary,
    )
    (OUT / "results.json").write_text(
        json.dumps(out, indent=2, allow_nan=False), encoding="utf8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
