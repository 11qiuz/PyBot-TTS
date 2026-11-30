"""Decompose the measured VOICE-CUE-01 shape correction into token mean and motion."""

from itertools import groupby

import numpy as np
from scipy.ndimage import distance_transform_edt

from exp_20_pybot_larynx import HOP, SR
from exp_20_pybot_larynx.clone import probe_bank01_oracle as oracle
from exp_20_pybot_larynx.clone.synthesize_arctic_phone import synthesize
from exp_20_pybot_larynx.crossling.en_frontend_v2 import plan_en_v2

prior = oracle.prior
OUT = prior.SAMPLES / "voicecue_shape_parts"
NAMES = ("base", "mean", "motion", "full")


def decompose(base, measured, spans, valid):
    # A uniform gain in log magnitude cancels under the existing frame power lock.
    difference = measured.log_env - base.log_env
    difference -= difference.mean(axis=1, keepdims=True)
    distances = distance_transform_edt(np.pad(valid, 1))[1:-1]
    taper = .5 - .5 * np.cos(np.pi * np.minimum(distances / 3, 1))
    mean = np.zeros_like(difference)
    for sp in spans:
        ix = np.flatnonzero(valid[sp.start:sp.end]) + sp.start
        if ix.size:
            # Least squares with respect to the actual tapered intervention.
            mean[ix] = np.average(difference[ix], axis=0, weights=taper[ix] ** 2)
    motion = difference - mean
    edits = {}
    for name, part in (("mean", mean), ("motion", motion)):
        edit = oracle.exchange_envelope(base, base.log_env + taper[:, None] * part, valid)
        oracle.assert_matched(base, edit, valid)
        edits[name] = edit
    full = oracle.measured_region(base, measured, valid)
    combined = oracle.exchange_envelope(
        base, edits["mean"].log_env + (edits["motion"].log_env - base.log_env), valid
    )
    err = float(np.max(abs(combined.log_env - full.log_env)))
    assert err < 1e-10, err
    oracle.assert_matched(base, combined, valid)
    return {"base": base, **edits, "full": full}, combined, err


def local_regions(text, spans, mask):
    phones = plan_en_v2(text)["phones"]
    assert [p["ipa"] for p in phones] == [s.phone for s in spans]
    groups = []
    for _, batch in groupby(zip(phones, spans), key=lambda it: it[0]["word_idx"]):
        pairs = list(batch)
        groups.append((pairs[0][0]["word"], pairs[0][1].start, pairs[-1][1].end))
    middle = (groups[0][1] + groups[-1][2]) / 2
    boundary = min(range(1,len(groups)), key=lambda i: abs(groups[i][1] - middle))
    selections = {"first": groups[:boundary], "last": groups[boundary:]}
    indices = [i for i, (word, _, _) in enumerate(groups) if word.lower() == "look"]
    if indices and indices[0] + 1 < len(groups) and groups[indices[0]+1][0].lower() == "after":
        selections["look_after"] = groups[indices[0]:indices[0]+2]
    regions = {"all": mask}
    bounds = {}
    for key, words in selections.items():
        lo, hi = words[0][1], words[-1][2]
        keep = np.zeros_like(mask)
        keep[lo:hi] = True
        regions[key] = mask & keep
        bounds[key] = dict(text=" ".join(x[0] for x in words), frames=[int(lo), int(hi)],
                           seconds=[lo*HOP/SR, hi*HOP/SR])
    return regions, bounds


def reproduce(wave, sid, speaker, archived):
    old = prior.data.read_wav_24k(oracle.OUT / f"{sid}_{speaker}_{archived}.wav").astype(float)
    x = wave.astype(float)
    assert len(old) == len(x)
    residual = float(np.sqrt(np.mean((old - (x @ old) / (x @ x) * x) ** 2)))
    assert residual < 1 / 32768
    return residual


def run(studio, banks, calibration, row, takes):
    sid = row["sentence"]
    anchor = sid in ("b0303", "b0368")
    canonical, _, controls = prior.capture_banks(studio, row, banks)
    perf, options, clip, spans = canonical["bdl"]
    gold = {s: prior._rms_norm(prior.data.active_region(takes[s,sid]), target_dbfs=-20) for s in prior.READERS}
    measured, common, active = oracle.aligned_carriers(clip, perf, gold)
    voiced = np.zeros_like(common)
    for span in spans:
        voiced[span.start:span.end] = perf.voiced[span.start:span.end]
    eligible = voiced & common
    regions, ranges = local_regions(row["text"], spans, eligible) if anchor else ({"all": eligible}, {})
    coverage = {k: int(v.sum()) for k, v in regions.items()}
    metrics, checks = {}, {}
    for target in prior.READERS:
        corrected = prior.correct(controls["rms",target], spans, calibration, "rms", target, "new", "bdl")
        base = prior.lock_shape(perf, corrected)
        variants, combined, ctrl_error = decompose(base, measured[target], spans, eligible)
        waves = {k: prior.synthesize_larynx_v2(v, **options) for k, v in variants.items()}
        joined = prior.synthesize_larynx_v2(combined, **options)
        wave_error = float(np.max(abs(joined - waves["full"])))
        assert wave_error < 1e-7, wave_error
        checks[target] = dict(combined_control_max=ctrl_error, combined_wave_max=wave_error)
        if anchor:
            checks[target]["old_wav_rms_error_after_gain"] = {
                k: reproduce(waves[k], sid, target, archive)
                for k, archive in (("base","candidate"), ("full","all_voiced"))
            }
            prior.write_listening_wavs(OUT, f"{sid}_{target}", waves)
        gold_mel = prior.mel_frames(gold[target], SR)
        full_shape = oracle.mel_contour(waves["full"], perf, np.ones_like(eligible))
        metrics[target] = {}
        for k, wave in waves.items():
            shape = oracle.mel_contour(wave, perf, np.ones_like(eligible))
            metrics[target][k] = {
                "mel_to_recording": prior.score(gold_mel, prior._rms_norm(prior.data.active_region(wave), target_dbfs=-20)),
                "shape_to_full": {region: prior.paired_rms(shape[sel], full_shape[sel])
                                  for region, sel in regions.items() if sel.any()},
            }
    return dict(**row, matched_frames=coverage, possible_active_voiced=int((voiced&active).sum()),
                ranges=ranges, checks=checks, scores=metrics)


def summarize(rows):
    out = {}
    for target in prior.READERS:
        scores = {}
        for name in NAMES:
            v = [r["scores"][target][name] for r in rows]
            scores[name] = dict(mel_to_recording=float(np.mean([c["mel_to_recording"] for c in v])),
                                shape_to_full=float(np.mean([c["shape_to_full"]["all"] for c in v])))
        out[target] = scores
    return out


def heldout_summary(rows):
    heldout = [r for r in rows if r["sentence"] not in ("b0303","b0368")]
    assert len(heldout) == 19
    draw = np.random.default_rng(12307).integers(len(heldout), size=(5000, len(heldout)))
    paired = {}
    for target in prior.READERS:
        d = np.array([
            r["scores"][target]["mean"]["mel_to_recording"] - r["scores"][target]["motion"]["mel_to_recording"]
            for r in heldout
        ])
        paired[target] = dict(mean_minus_motion_db=float(d.mean()), mean_closer_texts=int((d<0).sum()),
                              ci95=np.quantile(d[draw].mean(axis=1), [.025,.975]).tolist())
    return dict(other_texts=len(heldout), by_target=summarize(heldout), paired_original_take=paired)


def anchor_regions(items, takes):
    studio = prior.PhoneCapture()
    report = {}
    for item in items:
        sid = item["sentence"]
        synthesize(item["text"], "bdl", studio=studio)
        ctrl, spans = studio.control, studio.spans
        rec = {s: prior._rms_norm(prior.data.active_region(takes[s,sid]), target_dbfs=-20) for s in prior.READERS}
        _, common, active = oracle.aligned_carriers(studio.clip, ctrl, rec)
        voice = np.zeros_like(active)
        for sp in spans:
            voice[sp.start:sp.end] = ctrl.voiced[sp.start:sp.end]
        valid, words = local_regions(item["text"], spans, voice & common)
        possible, _ = local_regions(item["text"], spans, voice & active)
        counts = {k: dict(matched=int(v.sum()), active_voiced=int(possible[k].sum())) for k,v in valid.items()}
        # Fixed, level-independent high/low band energy ratio on identical aligned voiced frames.
        colors = {}
        hz = np.fft.rfftfreq(2048, 1/SR)
        for target in prior.READERS:
            colors[target] = {}
            for tag in ("candidate", "all_voiced"):
                wav = prior.data.read_wav_24k(oracle.OUT / f"{sid}_{target}_{tag}.wav")
                frames = np.lib.stride_tricks.sliding_window_view(np.pad(wav, (300,600)), 600)[::HOP][:len(voice)]
                power = abs(np.fft.rfft(np.hamming(600)*(frames-frames.mean(1,keepdims=True)), 2048))**2
                high = power[:, (hz>=2000)&(hz<6000)].sum(1)
                low = power[:, (hz>=300)&(hz<2000)].sum(1)
                colors[target][tag] = {k: float(10*np.log10(high[v].sum()/low[v].sum()))
                                       for k,v in valid.items() if v.any()}
        report[sid] = dict(ranges=words, frames=counts, high_2_to_6k_vs_low_300_to_2k_db=colors)
    prior.write_json(OUT / "anchor_regions.json", report)


def main(calibration=None):
    OUT.mkdir(exist_ok=True)
    banks = {s: prior.AcousticKnowledgeEnStage10.load(prior.MATCHED / f"bank_{s}.npz") for s in prior.READERS}
    studio = prior.PhoneCapture()
    train, first, _ = prior.splits()
    rows = [next(x for x in first if x["sentence"] == "b0303"), *prior.load_json(oracle.TRANSFER / "protocol.json")["rows"]]
    assert len({r["sentence"] for r in rows}) == 21
    protocol = dict(rows=rows, train_ids=[r["sentence"] for r in train],
        method="Split each occurrence's measured-minus-predicted log spectral shape on its common voiced frames into a token-constant offset and zero-mean motion, with squared original taper weights. Remove the irrelevant frame log-gain before this split. Both interventions use the archived all-voiced frame mask, taper, frame power, pitch, duration and excitation. Their normalized log-filter edits recombine into the archived full voiced intervention. All edits use this utterance's recording. Original-take error uses separate whole-utterance Mel DTW per output; same-clock RMS error uses 30 mean-centered Mel bands on identical eligible frames.",
        regions="Within anchor sentences the closest word start to the speech-span midpoint separates halves. 'look after' is measured separately if present. This is an engineering convention; the listener supplied no timestamps.",
        aggregate="The 19 texts in the earlier transfer list other than b0368 are disjoint from the two listener-selected texts and report acoustics only. They were used by earlier project tests. Text-first averaging.")
    prior.write_json(OUT / "protocol.json", protocol)
    if calibration is None:
        calibration = prior.fit(studio, banks, train)
    takes = prior.recordings(rows)
    anchor_regions([r for r in rows if r["sentence"] in ("b0303","b0368")], takes)
    results = []
    for row in rows:
        results.append(run(studio, banks, calibration, row, takes))
        prior.write_json(OUT / "rows.json", results)
        print("parts", row["sentence"], flush=True)
    prior.write_json(OUT / "summary.json", heldout_summary(results))


if __name__ == "__main__":
    main()
