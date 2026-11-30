"""Predict voiced filter corrections from enrollment on the exact VOICE-CUE-01 carrier."""

from collections import defaultdict

import numpy as np
from scipy.fft import dct, idct
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from scipy.spatial.distance import pdist, cdist

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone import probe_audible_bank_residual as prior
from exp_20_pybot_larynx.clone.probe_arctic_label_bank import category
from exp_20_pybot_larynx.clone.probe_bank01_oracle import measured_region
from exp_20_pybot_larynx.clone.probe_c0_vowel_controls import assert_matched
from exp_20_pybot_larynx.clone.probe_english_envelope import exchange_envelope
from exp_20_pybot_larynx.clone.probe_timbre_coupling_contrast import coeff, vowel_vectors
from exp_20_pybot_larynx.clone.probe_timbre_coupling_cross import aligned_carriers
from exp_20_pybot_larynx.clone.probe_timbre_coupling_native import mel_contour

OUT = prior.SAMPLES / "voicecue_voiced_prediction"
TRANSFER = prior.SAMPLES / "audible_bank_transfer"
N_COEFF = 64


def setup(studio, banks, calibration, row):
    canon, _, controls = prior.capture_banks(studio, row, banks)
    perf, opts, clip, spans = canon["bdl"]
    controls = {sp: prior.lock_shape(perf, prior.correct(
        controls["rms", sp], spans, calibration, "rms", sp, "new", "bdl"
    )) for sp in prior.READERS}
    return perf, opts, clip, spans, controls


def phone_states(ctrl, spans):
    cep = dct(ctrl.log_env, norm="ortho", axis=1)[:, 1:17]
    for s in spans:
        t = np.arange(s.start, s.end)
        selected = t[ctrl.voiced[t]]
        if not len(selected):
            continue
        left = np.maximum(s.start, selected-2)
        right = np.minimum(s.end-1, selected+2)
        phase = (selected-s.start+0.5) / len(t)
        features = np.column_stack((cep[selected], cep[right, :6]-cep[left, :6], phase))
        yield category(s.phone), selected, features


def learn(studio, banks, calibration, rows, items):
    groups = defaultdict(list)
    for row in rows:
        sid = row["sentence"]
        perf, _, clip, spans, controls = setup(studio, banks, calibration, row)
        waves = {s: prior._rms_norm(prior.data.active_region(prior.data.read_wav_24k(
            prior.data.REPO / items[s, sid]["path"])), target_dbfs=-20) for s in prior.READERS}
        measured, common, _ = aligned_carriers(clip, perf, waves)
        for sp, ctrl in controls.items():
            residual = dct(measured[sp].log_env - ctrl.log_env, axis=1, norm="ortho")[:, 1:N_COEFF+1]
            for phone, t, x in phone_states(ctrl, spans):
                ok = common[t]
                if ok.sum() >= 3:
                    groups[sp, phone].append((sid, x[ok], residual[t[ok]]))
        print("enrollment", sid, flush=True)
    models = {}
    for key, chunks in groups.items():
        n = len({sid for sid, _, _ in chunks})
        if n < 4:
            continue
        x = np.concatenate([x for _, x, _ in chunks])
        y = np.concatenate([y for _, _, y in chunks])
        # Each eligible token has unit weight, independent of its duration.
        w = np.concatenate([np.full(len(x), 1/(len(chunks)*len(x))) for _, x, _ in chunks])
        offset = w @ x
        scale = np.maximum(.2, np.sqrt(w @ ((x-offset)**2)))
        z = np.clip((x-offset) / scale, -3, 3)
        z_mean = w @ z
        z -= z_mean
        mean = w @ y
        ridge = np.linalg.solve((z.T*w) @ z + .8*np.eye(z.shape[1]), (z.T*w) @ (y-mean))
        models[key] = (offset, scale, z_mean, mean, ridge, n/(n+4))
    return models


def predict(ctrl, spans, speaker, models):
    edits = {m: np.zeros((len(ctrl.voiced), N_COEFF)) for m in ("mean", "state")}
    mask = np.zeros(len(ctrl.voiced), bool)
    for phone, t, x in phone_states(ctrl, spans):
        fit = models.get((speaker, phone))
        if fit is None:
            continue
        offset, scale, z_mean, mean, ridge, shrink = fit
        z = np.clip((x-offset)/scale, -3, 3) - z_mean
        edits["mean"][t] = shrink*mean
        edits["state"][t] = shrink*(mean + z @ ridge)
        mask[t] = True
    edge = distance_transform_edt(np.pad(mask, 1))[1:-1]
    taper = .5 - .5*np.cos(np.pi * np.minimum(edge/3, 1))
    outputs = {"base": ctrl}
    for mode, c in edits.items():
        wide = np.zeros_like(ctrl.log_env)
        wide[:, 1:N_COEFF+1] = gaussian_filter1d(c, 1.0, axis=0, mode="nearest")
        delta = np.clip(idct(wide, norm="ortho", axis=1), -12*np.log(10)/20, 12*np.log(10)/20)
        outputs[mode] = exchange_envelope(ctrl, ctrl.log_env + delta*taper[:, None], mask)
        assert_matched(ctrl, outputs[mode], mask)
    return outputs, mask


def trial(studio, banks, calibration, models, row, takes, centers, save, *, swap_personal_tables=False):
    sid = row["sentence"]
    perf, opts, clip, spans, controls = setup(studio, banks, calibration, row)
    # Complete predictions before reading either reference for this sentence.
    predictions = {sp: predict(ctrl, spans, sp, models) for sp, ctrl in controls.items()}
    if swap_personal_tables:
        for sp, other in zip(prior.READERS, reversed(prior.READERS), strict=True):
            alternate, _ = predict(controls[sp], spans, other, models)
            predictions[sp][0].update({f"other_{k}": alternate[k] for k in ("mean", "state")})
    natural = {sp: prior._rms_norm(prior.data.active_region(takes[sp, sid]), target_dbfs=-20)
               for sp in prior.READERS}
    measured, common, _ = aligned_carriers(clip, perf, natural)
    phones = np.zeros(len(perf.voiced), bool)
    for s in spans:
        phones[s.start:s.end] = True
    voiced = phones & perf.voiced
    mask = voiced & common
    report = {}
    for sp, ctrl in controls.items():
        outputs, edited = predictions[sp]
        outputs["oracle"] = measured_region(ctrl, measured[sp], mask)
        sounds = {k: prior.synthesize_larynx_v2(c, **opts) for k, c in outputs.items()}
        shapes = {k: mel_contour(w, ctrl, mask) for k, w in sounds.items()}
        gold_mel = prior.mel_frames(natural[sp], SR)
        cells = {}
        for k, wav in sounds.items():
            extracted = coeff(prior.output_shape(wav, len(perf.voiced)))
            cells[k] = dict(
                to_oracle=prior.paired_rms(shapes[k], shapes["oracle"]),
                take_mel=prior.score(gold_mel, prior._rms_norm(prior.data.active_region(wav), target_dbfs=-20)),
                gallery=prior.paired_rms(prior.descriptor(wav).ravel(), centers[sp]),
                vowels={p:v.tolist() for p,v in vowel_vectors(spans, voiced, extracted).items()})
        report[sp] = dict(all_voiced=int(voiced.sum()), edited=int(edited.sum()),
                          eligible=int(mask.sum()), cells=cells)
        if save:
            prior.write_listening_wavs(OUT, f"{sid}_{sp}", {k:v for k,v in sounds.items()
                                                           if not k.startswith("other_")})
    print("test", sid, flush=True)
    return dict(sentence=sid, speakers=report)


def summarize(rows):
    gallery = prior.load_json(prior.SAMPLES / "timbre_coupling_contrast/distribution_vectors.json")["gallery"]
    draws = np.random.default_rng(3073).integers(len(rows), size=(5000, len(rows)))
    metrics = {}
    for i, sp in enumerate(prior.READERS):
        by_text = [row["speakers"][sp] for row in rows]
        metrics[sp] = {}
        for mode in by_text[0]["cells"]:
            summary = {}
            for key in ("to_oracle", "take_mel", "gallery"):
                values = np.array([r["cells"][mode][key] for r in by_text])
                base = np.array([r["cells"]["base"][key] for r in by_text])
                change = values - base
                summary[key] = dict(mean=float(values.mean()), closer=int((change<0).sum()),
                    paired_delta_ci95=np.quantile(change[draws].mean(1), [.025,.975]).tolist())
            distribution = {}
            for phone, refs in gallery.items():
                own = np.array(list(refs.values()))[:, i]
                points = [r["cells"][mode]["vowels"][phone] for r in by_text if phone in r["cells"][mode]["vowels"]]
                if min(len(points),len(own)) >= 4:
                    scale = pdist(own).mean()
                    spread = pdist(points).mean()
                    distance = (2*cdist(points,own).mean()-spread-scale)/scale
                    distribution[phone] = dict(spread=float(spread/scale), energy=float(distance))
            summary["by_vowel"] = distribution
            summary["vowel_means"] = {k: float(np.mean([v[k] for v in distribution.values()]))
                                      for k in ("spread","energy")} if distribution else {}
            metrics[sp][mode] = summary
    return metrics


def main():
    OUT.mkdir(exist_ok=True)
    items = prior.data.by_key(prior.data.load_manifest())
    source_ids = [r["id"] for r in prior.load_json(prior.MATCHED/"training.json")["selected"]]
    ids = [source_ids[i] for i in np.linspace(0,len(source_ids)-1,48).round().astype(int)]
    training = [dict(sentence=i,text=items["bdl",i]["text"]) for i in ids]
    test = prior.load_json(TRANSFER/"protocol.json")["rows"]
    calibration_rows, old, _ = prior.splits()
    anchor = next(r for r in old if r["sentence"]=="b0303")
    tests = [anchor,*test]
    centers, gallery, _ = prior.real_centers()
    assert not (set(source_ids)|gallery) & {r["sentence"] for r in tests}
    prior.write_json(OUT/"protocol.json",dict(training=ids,evaluation=test,anchor=anchor,
        design="48 equally spaced matched enrollment utterances. Two per-speaker per-phone predictors of the same-time measured filter residual: constant, or ridge conditioned on predicted cepstra 1-16, local differences 1-6 and phone phase. Equal token weight; at least four enrollment texts; fixed ridge 0.8, standardized clip 3, n/(n+4) shrinkage, output cepstra 1-64, 12dB clip, 5ms smoothing and 15ms fade. No tuning on this existing evaluation suite. The pitch, voicing, timing, energy and excitation of BANK-01 are fixed."))
    studio = prior.PhoneCapture()
    banks = {s: prior.AcousticKnowledgeEnStage10.load(prior.MATCHED/f"bank_{s}.npz") for s in prior.READERS}
    calibration = prior.fit(studio,banks,calibration_rows)
    models = learn(studio, banks, calibration, training, items)
    takes = prior.recordings(tests)
    rows = [trial(studio,banks,calibration,models,r,takes,centers,r["sentence"] in {"b0303","b0368","b0374"})
            for r in tests]
    prior.write_json(OUT/"results.json",dict(anchor=rows[0],rows=rows[1:]))
    prior.write_json(OUT/"summary.json",summarize(rows[1:]))


if __name__ == "__main__":
    main()
