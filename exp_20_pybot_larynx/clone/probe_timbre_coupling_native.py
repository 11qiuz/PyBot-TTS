"""Exchange the English training-bank filter shape inside the released BDL/RMS route.

Run from the repository root with python -m exp_20_pybot_larynx.clone.probe_timbre_coupling_native.
The output profiles, lookup tables and regression weights stay fitted to the original route.
"""
import json
from unittest.mock import patch

import numpy as np

from exp_20_pybot_larynx import EXP_DIR, SR
from exp_20_pybot_larynx.clone import bilingual_id_common as data
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import output_shape, write_json
from exp_20_pybot_larynx.clone.probe_buzz_oracle_ladder import Capture
from exp_20_pybot_larynx.clone.probe_english_envelope import exchange_envelope, log_level
from exp_20_pybot_larynx.clone.probe_sparkle_cross_text_identity import descriptor
from exp_20_pybot_larynx.clone.render_bilingual_id import render_c0
from exp_20_pybot_larynx.clone.synthesize_arctic_phone import synthesize
from exp_20_pybot_larynx.clone.verify_clone_melcd import _rms_norm
from exp_20_pybot_larynx.crossling import en_stage10_renderer as english
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from pybot_webui import engine


SAMPLES = EXP_DIR / "samples"
OUT = SAMPLES / "timbre_coupling_native"
DB = 20.0 / np.log(10.0)
READERS = ("bdl", "rms")


def lock_shape(carrier, donor):
    assert donor.log_env.shape == carrier.log_env.shape
    result = exchange_envelope(carrier, donor.log_env, np.ones(len(carrier.voiced), bool))
    assert np.allclose(log_level(carrier.log_env), log_level(result.log_env), atol=1e-12, rtol=0)
    for key in ("voiced", "f0_hz", "bap", "rd", "glottal_tilt_db_per_oct", "jitter_frac", "shimmer_frac"):
        assert np.array_equal(getattr(carrier, key), getattr(result, key)), key
    return result


def real_centers():
    items = data.by_key(data.load_manifest())
    ids = data.load_split()["test_indices"]
    centers = {}
    for sp in READERS:
        refs = [data.active_region(data.read_wav_24k(data.REPO / items[sp, sid]["path"])) for sid in ids]
        centers[sp] = np.mean([descriptor(w).ravel() for w in refs], axis=0)
    return centers, set(ids), {items["bdl", sid]["text"].strip().lower() for sid in ids}


def axis_position(wav, centers):
    axis = centers["rms"] - centers["bdl"]
    point = descriptor(wav).ravel() - centers["bdl"]
    return float(point @ axis / (axis @ axis))


def mel_contour(wav, ctrl, mask):
    env = output_shape(wav, len(ctrl.voiced))[mask, :30]
    return DB * (env - env.mean(axis=1, keepdims=True))


def paired_rms(a, b):
    return float(np.mean((a-b)**2)**0.5)


def measure(studio, sf, row, centers, save):
    sid, line = row["sentence"], row["text"]
    builder = english.build_en_stage10_control
    cells = {}
    for bank in ("lj", "sf"):
        for reader in READERS:
            calls = []

            def swap(plans, pitch, voiced, knowledge, **settings):
                original, diag = builder(plans, pitch, voiced, knowledge, **settings)
                if bank == "sf":
                    alternate, _ = builder(plans, pitch, voiced, sf, **settings)
                    original = lock_shape(original, alternate)
                calls.append(tuple((p["ipa"], p["start_fr"], p["end_fr"]) for p in plans if not p.get("is_pause")))
                return original, diag

            with patch.object(english, "build_en_stage10_control", swap):
                encoded = synthesize(line, reader, studio=studio)
            assert calls, (sid, bank, reader, "Bank intervention was not reached")
            ctrl, opts = studio.control.copy(), studio.options.copy()
            replay = engine.normalize_audio(synthesize_larynx_v2(ctrl, **opts), target_dbfs=studio.clip.params["target_dbfs"])
            assert encoded == engine.encode_wav_bytes(replay)
            cells[bank, reader] = (ctrl, opts, tuple(calls))
    assert len({c[2] for c in cells.values()}) == 1, {k: [p[:2] for p in c[2]] for k,c in cells.items()}
    positions = {}
    factors = {}
    for carrier_reader in READERS:
        carrier, opts, _ = cells["lj", carrier_reader]
        mask = carrier.voiced & (log_level(carrier.log_env).ravel() > log_level(carrier.log_env).max() - 30/DB)
        assert mask.sum() >= 8
        mel = {}
        p = {}
        if save and carrier_reader == "bdl":
            rendered_carrier = synthesize_larynx_v2(carrier, **opts)
            active = data.active_region(rendered_carrier)
            start = (active.ctypes.data - rendered_carrier.ctypes.data) // rendered_carrier.itemsize
            assert np.shares_memory(active, rendered_carrier)
            example_crop = slice(start, start + len(active))
        for (bank, reader), (control, _, _) in cells.items():
            wave = synthesize_larynx_v2(lock_shape(carrier, control), **opts)
            assert len(wave) == carrier.n_samples
            mel[bank, reader] = mel_contour(wave, carrier, mask)
            p[f"{bank}_{reader}"] = axis_position(wave, centers)
            if save and carrier_reader == "bdl":
                out = _rms_norm(wave[example_crop], target_dbfs=-21)
                (OUT / f"{sid}_carrier-bdl_{bank}_{reader}.wav").write_bytes(engine.encode_wav_bytes(out))
        positions[carrier_reader] = p
        change = {f"bank_{sp}": paired_rms(mel["lj", sp], mel["sf", sp]) for sp in READERS}
        change.update({f"target_{bank}": paired_rms(mel[bank, "bdl"], mel[bank, "rms"]) for bank in ("lj","sf")})
        change.update({f"axis_{bank}": p[f"{bank}_rms"]-p[f"{bank}_bdl"] for bank in ("lj","sf")})
        factors[carrier_reader] = change
    references = {}
    for reader in READERS:
        original = data.active_region(data.read_wav_24k(SAMPLES / "arctic_fresh_texts/recordings" / f"{reader}_{sid}.wav"))
        references[reader] = axis_position(original, centers)
        references[f"c0_{reader}"] = axis_position(render_c0(original, seed=818), centers)
        if save:
            original = _rms_norm(original, target_dbfs=-21)
            (OUT / f"{sid}_real_{reader}.wav").write_bytes(engine.encode_wav_bytes(original))
    stats = {k: float(np.mean([s[k] for s in factors.values()])) for k in factors["bdl"]}
    stats["axis_real"] = references["rms"] - references["bdl"]
    stats["axis_c0"] = references["c0_rms"] - references["c0_bdl"]
    return dict(sentence=sid, text=line, by_carrier=factors, positions=positions, references=references, stats=stats)


def summarize(output):
    draws = np.random.default_rng(20261129).integers(len(output), size=(10000, len(output)))
    metrics = {field: np.array([r["stats"][field] for r in output]) for field in output[0]["stats"]}
    metrics["axis_lj_minus_sf"] = metrics["axis_lj"] - metrics["axis_sf"]
    summary = {}
    for field, values in metrics.items():
        summary[field] = dict(mean=values.mean(), positive_texts=int((values > 0).sum()),
                              ci95=np.quantile(values[draws].mean(axis=1), [.025,.975]).tolist())
    return summary


def main():
    OUT.mkdir(exist_ok=True)
    centers, gallery_ids, gallery_texts = real_centers()
    rows = json.loads((SAMPLES/"arctic_fresh_texts/frozen_texts.json").read_text("utf8"))["rows"]
    assert len(rows) == 20 and all(r["sentence"] not in gallery_ids and r["text"].strip().lower() not in gallery_texts for r in rows)
    sf = english._get_sf_stage12_knowledge()
    assert sf is not None
    studio = Capture()
    studio.ensure_ready()
    output = []
    for j, row in enumerate(rows):
        result = measure(studio, sf, row, centers, save=j == 0)
        output.append(result)
        print(row["sentence"], result["stats"], flush=True)
    summary = summarize(output)
    write_json(OUT/"results.json", dict(
        protocol="All 20 pre-existing frozen texts, 40 other real texts per reader for the identity axis. Default production BDL/RMS route. Insert alternate bank at build_en_stage10_control only, pass identical phone plans/pitch and keep original level and nonfilter controls. Same fitted target profiles/weights for both. At final vocoder transplant each output filter shape onto a common carrier, repeat with both production LJ carriers and average within text. Equal weight per text. Report mean frame/bin RMS from fixed active voiced output frames, first 30 shared 40-band log-mel filters centered each frame. Axis uses voiced-waveform cepstral quartiles from independent reference texts. The LJ and SF banks differ in training speaker, material and coverage; original target corrections expect LJ-derived inputs. SF includes sparse backstop tokens. This is sensitivity to that knowledge-bank intervention, not a pure speaker effect.",
        example=rows[0]["sentence"], summary=summary, rows=output,
    ))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
