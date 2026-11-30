"""Transfer continuous voiced phone-pair trajectories from other enrollment texts."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone import probe_audible_bank_residual as base
from exp_20_pybot_larynx.clone.probe_arctic_label_bank import category, interp_rows, read_lab
from exp_20_pybot_larynx.clone.probe_bank01_oracle import measured_region
from exp_20_pybot_larynx.clone.probe_c0_vowel_controls import assert_matched
from exp_20_pybot_larynx.clone.probe_english_envelope import exchange_envelope
from exp_20_pybot_larynx.clone.probe_studio_en_base_floor import measured_controls
from exp_20_pybot_larynx.clone.probe_timbre_coupling_cross import aligned_carriers
from exp_20_pybot_larynx.clone.probe_timbre_coupling_native import mel_contour


OUT = base.SAMPLES / "voicecue_joined"
TRANSFER = base.SAMPLES / "audible_bank_transfer"
MODES = ("joined0", "joined1", "split0", "split1")
PHASE = np.linspace(0.0, 1.0, 13)
DB = 20 / np.log(10)


@dataclass
class Sample:
    sentence: str
    position: int
    neighbors: tuple
    lengths: np.ndarray
    halves: tuple


def transitions(labels, voiced):
    for i, (left, right) in enumerate(zip(labels, labels[1:])):
        a, lo, cut = left
        b, start, hi = right
        first, last = (lo + cut) // 2, (start + hi) // 2
        if cut != start or min(cut - first, last - cut) < 4 or last > len(voiced):
            continue
        if not np.all(voiced[cut - 2:cut + 2]):
            continue
        if min(voiced[first:cut].mean(), voiced[cut:last].mean()) < .8:
            continue
        before = labels[i - 1][0] if i > 0 and labels[i - 1][2] == lo else "#"
        after = labels[i + 2][0] if i + 2 < len(labels) and labels[i + 2][1] == hi else "#"
        yield i, (a, b), (before, after), np.array([cut - lo, hi - start]), (first, cut, last)


def enroll(ids):
    manifest = base.data.by_key(base.data.load_manifest())
    banks = {s: defaultdict(list) for s in base.READERS}
    for n, sid in enumerate(ids):
        for speaker in base.READERS:
            wave = base.data.read_wav_24k(base.data.REPO / manifest[speaker, sid]["path"])
            labels = read_lab(speaker, sid, len(wave))
            ctrl = measured_controls(wave)
            for i, pair, context, lengths, (a, b, c) in transitions(labels, ctrl.voiced):
                halves = []
                for start, end in ((a, b), (b, c)):
                    frames = np.flatnonzero(ctrl.voiced[start:end]) + start
                    samples = np.interp(start + PHASE * (end-start-1), frames, np.arange(len(frames)))
                    env = interp_rows(ctrl.log_env[frames], samples)
                    halves.append((env - env.mean(1, keepdims=True)).astype(np.float32))
                banks[speaker][pair].append(Sample(sid, i, context, lengths, tuple(halves)))
        if n % 25 == 0:
            print("enrolled", n + 1, "/", len(ids), flush=True)
    return banks


def neighbors(tokens, context, lengths):
    def rank(sample):
        outer_mismatch = sum(a != b for a, b in zip(sample.neighbors, context))
        duration_cost = np.abs(np.log(sample.lengths / lengths)).sum()
        return 0.75 * outer_mismatch + duration_cost, sample.sentence, sample.position

    ranked = sorted(tokens, key=rank)
    if ranked:
        first = ranked[0]
        for other in ranked[1:]:
            if other.sentence != first.sentence:
                return first, other
    return None


def plan_edits(labels, voiced, banks):
    eligible = []
    edits = []
    for i, pair, context, lengths, bounds in transitions(labels, voiced):
        eligible.append(bounds)
        choices = {s: neighbors(banks[s].get(pair, []), context, lengths) for s in base.READERS}
        if all(choices.values()):
            edits.append((i, pair, bounds, choices))
    return eligible, edits


def variant_shapes(control, edits, speaker):
    shapes = {mode: control.log_env.copy() for mode in MODES}
    mask = np.zeros(len(control.voiced), bool)
    centers = []
    for _, _, (a, b, c), choices in edits:
        donors = choices[speaker]
        from_left = [interp_rows(s.halves[0], np.linspace(0, len(PHASE)-1, b-a)) for s in donors]
        from_right = [interp_rows(s.halves[1], np.linspace(0, len(PHASE)-1, c-b)) for s in donors]
        voiced = control.voiced[a:c]
        # Fade over three frames at every edited component's exterior, including voicing holes.
        distance = np.zeros(c-a, dtype=float)
        idx = np.flatnonzero(voiced)
        for run in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1):
            distance[run] = np.minimum(np.arange(1, len(run)+1), np.arange(len(run), 0, -1))
        weight = .5 - .5 * np.cos(np.pi * np.minimum(distance / 3, 1))
        carrier = control.log_env[a:c]
        carrier = carrier - carrier.mean(1, keepdims=True)
        for mode, (i, j) in zip(MODES, ((0, 0), (1, 1), (0, 1), (1, 0)), strict=True):
            raw = np.concatenate((from_left[i], from_right[j]))
            target = gaussian_filter1d(raw, sigma=1.0, axis=0, mode="nearest", truncate=2.0)
            shapes[mode][a:c] += weight[:, None] * (target - carrier)
        assert not mask[a:c].any()
        mask[a:c] = voiced
        centers.append(b)
    if mask.any():
        paired_sum = shapes["joined0"][mask] + shapes["joined1"][mask]
        crossed_sum = shapes["split0"][mask] + shapes["split1"][mask]
        assert np.allclose(paired_sum, crossed_sum, atol=1e-9, rtol=0)
    return shapes, mask, centers


def predict(studio, banks, calibration, material, item, save):
    canonical, _, controls = base.capture_banks(studio, item, banks)
    perf, opts, clip, spans = canonical["bdl"]
    labels = [(category(sp.phone), sp.start, sp.end) for sp in spans]
    eligible, edits = plan_edits(labels, perf.voiced, material)
    audio, bases = {}, {}
    for speaker in base.READERS:
        corrected = base.correct(controls["rms", speaker], spans, calibration, "rms", speaker, "new", "bdl")
        ctrl = base.lock_shape(perf, corrected)
        bases[speaker] = ctrl
        audio[speaker] = {"base": base.synthesize_larynx_v2(ctrl, **opts)}
        shapes, mask, centers = variant_shapes(ctrl, edits, speaker)
        for mode, shape in shapes.items():
            new = exchange_envelope(ctrl, shape, mask)
            assert_matched(ctrl, new, mask)
            audio[speaker][mode] = base.synthesize_larynx_v2(new, **opts)
        if save:
            base.write_listening_wavs(OUT, f"{item['sentence']}_{speaker}", audio[speaker])
    phones = np.zeros(len(perf.voiced), bool)
    for _, lo, hi in labels:
        phones[lo:hi] = True
    metadata = dict(eligible_pairs=len(eligible), covered_pairs=len(edits), covered_voiced=int(mask.sum()),
                    voiced_frames=int((perf.voiced & phones).sum()),
                    eligible_voiced=int(sum(perf.voiced[a:c].sum() for a, _, c in eligible)),
                    boundaries=[dict(at=b, pair=pair, donors={s:[(t.sentence,t.position) for t in choices[s]]
                                    for s in base.READERS}) for _, pair, (_,b,_), choices in edits])
    return dict(audio=audio, controls=bases, perf=perf, opts=opts, clip=clip, spans=spans,
                mask=mask, centers=centers, phones=phones, metadata=metadata)


def evaluate(item, prediction, takes, centers):
    perf, clip, spans, opts = (prediction[k] for k in ("perf", "clip", "spans", "opts"))
    sid = item["sentence"]
    natural = {s: base._rms_norm(base.data.active_region(takes[s,sid]), target_dbfs=-20) for s in base.READERS}
    aligned, common, _ = aligned_carriers(clip, perf, natural)
    voiced = prediction["phones"] & perf.voiced
    replaced = prediction["mask"] & common
    full = np.ones_like(voiced)
    edges = np.zeros(len(full) - 1, bool)
    for b in prediction["centers"]:
        edges[max(b-3, 0):min(b+2,len(edges))] = True
    cells = {}
    for s in base.READERS:
        ctrl = prediction["controls"][s]
        same = measured_region(ctrl, aligned[s], voiced & common)
        oracle = base.synthesize_larynx_v2(same, **opts)
        measured = mel_contour(oracle, ctrl, full)
        target = base.mel_frames(natural[s], SR)
        cells[s] = {}
        for mode, wav in prediction["audio"][s].items():
            mel = mel_contour(wav, ctrl, full)
            change = np.sqrt(np.mean(np.diff(mel, axis=0)**2, axis=1))
            vec = base.vowel_vectors(spans, voiced, base.coeff(base.output_shape(wav, len(voiced))))
            cells[s][mode] = dict(
                take_mel=base.score(target, base._rms_norm(base.data.active_region(wav), target_dbfs=-20)),
                gallery_rms=base.paired_rms(base.descriptor(wav).ravel(), centers[s]),
                covered_oracle_db=base.paired_rms(mel[replaced], measured[replaced]) if replaced.any() else None,
                edge_p95_db=float(np.quantile(change[edges], .95)) if edges.any() else None,
                vowels={p:x.tolist() for p,x in vec.items()})
        cells[s]["same_take_control"] = dict(take_mel=base.score(target, base._rms_norm(base.data.active_region(oracle), target_dbfs=-20)))
    return dict(**item, **prediction["metadata"], covered_scorable=int(replaced.sum()), cells=cells)


def main(studio=None, banks=None, calibration=None):
    OUT.mkdir(exist_ok=True)
    ids = [r["id"] for r in base.load_json(base.MATCHED/"training.json")["selected"]]
    items = base.load_json(TRANSFER/"protocol.json")["rows"]
    old = next(r for r in base.splits()[1] if r["sentence"] == "b0303")
    assert len(ids) == 199 and len(items) == 20 and not set(ids) & {r["sentence"] for r in [old,*items]}
    manifest = base.data.by_key(base.data.load_manifest())
    train_texts = {"".join(c for c in manifest["bdl", sid]["text"].casefold() if c.isalnum()) for sid in ids}
    test_texts = {"".join(c for c in r["text"].casefold() if c.isalnum()) for r in [old,*items]}
    assert len(test_texts) == 21 and train_texts.isdisjoint(test_texts)
    save = {old["sentence"], items[0]["sentence"], items[1]["sentence"]}
    base.write_json(OUT/"protocol.json", dict(
        enrollment=ids, test=items, extra=old, audio_ids=sorted(save),
        rules="Same word-independent adjacent phone labels, no gap, at least four frames per half and 80% voiced per half, "
        "four voiced center frames. Source stores 13-point time-normalized power-independent spectral envelope per half, "
        "using measured voiced frames only. Rank by 0.75 per outer neighbor mismatch plus sum of absolute log duration ratios. "
        "Select two best samples in different enrollment texts for both speakers or use baseline. Compare two complete exemplars "
        "to the same two exemplars with second halves crossed. Halfway from one phone midpoint to the next, a full-envelope "
        "replacement with one-frame Gaussian smoothing (two-frame radius) and raised cosine over three outer frames. "
        "Original BANK-01 common BDL carrier, RMS bank, BDL anchor. All predicted waves rendered before opening test recordings; "
        "b0303 separate, b0368 is a test member. Statistics paired by text, keeping both balanced repeats together."))
    material = enroll(ids)
    if studio is None:
        studio = base.PhoneCapture()
        banks = {s:base.AcousticKnowledgeEnStage10.load(base.MATCHED/f"bank_{s}.npz") for s in base.READERS}
        calibration = base.fit(studio, banks, base.splits()[0])
    predictions = {}
    for item in [old,*items]:
        sid = item["sentence"]
        predictions[sid] = predict(studio, banks, calibration, material, item, sid in save)
        print("predicted", sid, flush=True)
    centers, gallery, _ = base.real_centers()
    assert not gallery & set(predictions)
    holds = base.recordings([old,*items])
    rows = []
    for item in [old,*items]:
        rows.append(evaluate(item, predictions.pop(item["sentence"]), holds, centers))
        print("scored", item["sentence"], flush=True)
    base.write_json(OUT/"trajectory_metrics.json", dict(rows=rows))


if __name__ == "__main__":
    main()
