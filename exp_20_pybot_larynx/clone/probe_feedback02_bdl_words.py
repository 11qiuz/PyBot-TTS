"""Audit the actual BUZZ-FOLLOWUP-02 BDL sources at word resolution."""
from __future__ import annotations

import hashlib
import json
from itertools import groupby

import numpy as np
from scipy.signal import butter, correlate, correlation_lags, sosfiltfilt

from exp_20_pybot_larynx import EXP_DIR, HOP, SR
from exp_20_pybot_larynx.clone import bilingual_id_common as data
from exp_20_pybot_larynx.clone.probe_buzz_oracle_ladder import Capture
from exp_20_pybot_larynx.clone.synthesize_arctic_phone import synthesize
from exp_20_pybot_larynx.crossling.en_frontend_v2 import plan_en_v2
from exp_v15_bznsyp_tts.eval_v15 import _dtw_align_path
from exp_v15_bznsyp_tts.index_bznsyp_v15 import _fast_mfcc_and_f0_24k

OUT = EXP_DIR / "samples" / "feedback02_bdl"
PAGE = OUT.parent / "buzz_followup_listen"


class SpanCapture(Capture):
    def synthesize_segment(self, *args, english_phone_transform, **kwargs):
        def record(control, spans):
            self.spans = list(spans)
            return english_phone_transform(control, spans)

        return super().synthesize_segment(*args, english_phone_transform=record, **kwargs)


def yin_pitch(wav):
    """First CMND minimum below 0.18; retain strongly periodic, energetic frames."""
    sig = sosfiltfilt(butter(3, [45, 2200], fs=SR, btype="bandpass", output="sos"), wav)
    width, maxlag, minlag = 720, 400, 69
    win = width + maxlag
    blocks = np.lib.stride_tricks.sliding_window_view(np.pad(sig, (win // 2, win // 2)), win)[::HOP]
    blocks = blocks[: (len(wav) + HOP - 1) // HOP]
    tracks = np.full(len(blocks), np.nan)
    level = np.sqrt(np.mean(blocks ** 2, axis=1))
    # Center both lagged windows on either side of the requested frame.
    sq = np.ones((len(blocks), maxlag + 1))
    for lag in range(1, maxlag + 1):
        offset = (maxlag - lag) // 2
        delta = blocks[:, offset : offset + width] - blocks[:, offset + lag : offset + lag + width]
        sq[:, lag] = np.mean(delta ** 2, axis=1)
    cmnd = sq[:, 1:] * np.arange(1, maxlag + 1) / np.maximum(1e-16, np.cumsum(sq[:, 1:], axis=1))
    cmnd = np.column_stack((np.ones(len(blocks)), cmnd))
    for i, row in enumerate(cmnd):
        if level[i] < level.max() * .04:
            continue
        dips = np.flatnonzero((row[1:-1] < row[:-2]) & (row[1:-1] <= row[2:])) + 1
        dips = dips[(dips >= minlag) & (row[dips] < .18)]
        if len(dips):
            t = dips[0]
            delta = .5 * (row[t - 1] - row[t + 1]) / max(1e-12, row[t - 1] - 2 * row[t] + row[t + 1])
            tracks[i] = SR / (t + np.clip(delta, -.5, .5))
    return tracks


def describe(track):
    valid = np.asarray(track)[np.isfinite(track)]
    if not len(valid):
        return dict(n=0)
    lo, mid, hi = np.percentile(valid, [10, 50, 90])
    return dict(n=len(valid), p10_hz=round(lo, 2), median_hz=round(mid, 2), p90_hz=round(hi, 2),
                span_st=round(12 * np.log2(hi / lo), 3))


def alignment(fx, energy_weight):
    cep = fx["mfcc16"][:, 1:13]
    energy = fx["p_db"] - np.percentile(fx["p_db"], 90)
    active = energy > -30
    cep = (cep - np.median(cep[active], axis=0)) / np.maximum(1, np.std(cep[active], axis=0))
    env = np.clip(energy / 12, -4, .5) * energy_weight
    return np.column_stack((np.clip(cep, -4, 4), env, -env))


def compare_pitch(a, b):
    common = np.isfinite(a) & np.isfinite(b)
    error = np.abs(12 * np.log2(a[common] / b[common]))
    return dict(common_frames=int(common.sum()), median_abs_st=round(float(np.median(error)), 3),
                p90_abs_st=round(float(np.percentile(error, 90)), 3),
                octave_like_frames=int(((error > 10) & (error < 14)).sum()),
                fraction_within_one_st=round(float(np.mean(error < 1)), 3))


def word_stats(fx, track, a, b):
    a, b = int(a), int(b)
    p = track[a:b]
    keep = p[np.isfinite(p)]
    parts = np.array_split(keep, 3) if len(keep) >= 6 else []
    salient = [round(float(np.median(v)), 1) for v in parts]
    power = np.mean(10 ** (fx["p_db"][a:b] / 10))
    return dict(start_ms=5*a, end_ms=5*b, duration_ms=5*(b-a),
                rms_relative_to_utterance_p90_db=round(10*np.log10(power)-np.percentile(fx["p_db"], 90), 2),
                pitch=describe(p), voiced_thirds_median_hz=salient,
                end_minus_start_st=round(12*np.log2(salient[-1]/salient[0]), 2) if parts else None)


def main():
    trial = json.loads((PAGE / "manifest.json").read_text("utf8"))["trials"][0]
    key = json.loads((PAGE / "blind-key.json").read_text("utf8"))["trials"][0]
    assert key["sentence"] == trial["sentence"] == "a0258"
    paths = {letter: PAGE / trial["versions"][v["condition"]] for letter, v in key["versions"].items()}
    paths["real"] = PAGE / trial["reference"]
    for name, path in paths.items():
        sha = key["reference_sha256"] if name == "real" else key["versions"][name]["source_sha256"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
    waves = {name: data.read_wav_24k(path) for name, path in paths.items()}
    assert all(len(waves[n]) == key["frames"] for n in "ABC")
    page_pitch = {name: yin_pitch(wav) for name, wav in waves.items()}
    page_summary = {name: describe(v) for name, v in page_pitch.items()}
    abc = {n + "_vs_B": compare_pitch(page_pitch[n], page_pitch["B"]) for n in "AC"}

    capture = SpanCapture()
    synthesize(trial["text"], "bdl", studio=capture)
    base = capture.clip.samples
    previous = waves["B"]
    offset = int(correlation_lags(len(base), len(previous))[np.argmax(correlate(base, previous, method="fft"))])
    agreement = float(np.corrcoef(base[offset:offset+len(previous)], previous)[0, 1])
    assert offset >= 0 and agreement > .99999
    phones = plan_en_v2(trial["text"])["phones"]
    assert [q["ipa"] for q in phones] == [s.phone for s in capture.spans]
    words = []
    for word, group in groupby(zip(phones, capture.spans), key=lambda pair: pair[0]["word_idx"]):
        tokens = list(group)
        words.append((tokens[0][0]["word"], tokens[0][1].start, tokens[-1][1].end))
    real = waves["real"]
    fx, fy = (_fast_mfcc_and_f0_24k(w) for w in (base, real))
    base_pitch = yin_pitch(base)
    real_pitch = page_pitch["real"]
    base_control = np.where(capture.control.voiced, capture.control.f0_hz, np.nan)
    real_acf = np.where(fy["voiced"], fy["f0_hz"], np.nan)
    comparisons = {"base_YIN_vs_synthesis_controls": compare_pitch(base_pitch, base_control),
                   "real_YIN_vs_project_NACF": compare_pitch(real_pitch, real_acf)}
    paths = []
    for weight in (1., .6, 1.4):
        dst, src = _dtw_align_path(alignment(fx, weight), alignment(fy, weight))
        path = np.bincount(dst, weights=src, minlength=len(base_pitch)) / np.maximum(1, np.bincount(dst, minlength=len(base_pitch)))
        paths.append(np.r_[path, len(real_pitch)])
    rows = []
    for word, a, b in words:
        bounds = [(int(round(p[a])), int(round(p[b]))) for p in paths]
        x, y = bounds[0]
        rows.append(dict(word=word, synthesized=word_stats(fx, base_pitch, a, b),
                         real_estimated=word_stats(fy, real_pitch, x, y),
                         boundary_sensitivity_ms=[5*max(abs(v[i]-bounds[0][i]) for v in bounds) for i in (0, 1)]))
    result = dict(sentence=trial["text"], source="original 02 sources SHA256 verified against blind-key.json",
                  versions={k: v["condition"] for k, v in key["versions"].items()},
                  page_samples={k:len(w) for k,w in waves.items()}, page_yin=page_summary,
                  published_B_crop_in_render_samples=offset, published_B_waveform_correlation=agreement,
                  comparison_on_jointly_periodic_frames=abc, tracker_rechecks=comparisons, words=rows,
                  scope="YIN range 60-348 Hz; summarize strongly periodic frames only. Word clock is exact for the synthesis plan. "
                        "Real word edges are spectral/energy DTW approximations without a pitch feature. Sensitivity is the change "
                        "from rescaling relative energy (0.6x/1.4x) and is not a confidence interval. "
                        "Voiced thirds divide valid frames in chronological order and ignore voicing gaps.")
    OUT.mkdir(exist_ok=True)
    (OUT / "word_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
    print(json.dumps([page_summary, abc, comparisons], ensure_ascii=False), flush=True)
    for r in rows:
        print(r["word"], [(r[c]["duration_ms"], r[c]["voiced_thirds_median_hz"], r[c]["rms_relative_to_utterance_p90_db"]) for c in ("synthesized","real_estimated")], r["boundary_sensitivity_ms"])


if __name__ == "__main__":
    main()
