"""BDL pitch isolation after BUZZ-FOLLOWUP-02. Run as a module from repository root."""
from __future__ import annotations

import argparse
from dataclasses import fields
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import correlate

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone import bilingual_id_common as data
from exp_20_pybot_larynx.clone.probe_arctic_label_bank import LabelClockMismatch, category, read_lab
from exp_20_pybot_larynx.clone.probe_buzz_oracle_ladder import Capture
from exp_20_pybot_larynx.clone.probe_english_envelope import alignment_features, frame_map
from exp_20_pybot_larynx.clone.probe_studio_en_base_floor import measured_controls
from exp_20_pybot_larynx.clone.synthesize_arctic_phone import synthesize
from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice, _rms_norm
from exp_20_pybot_larynx.crossling.en_frontend_v2 import plan_en_v2
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from exp_v15_bznsyp_tts.eval_v15 import _dtw_align_path
from exp_v15_bznsyp_tts.index_bznsyp_v15 import _fast_mfcc_and_f0_24k
from pybot_webui import engine

OUT = data.OUT.parent / "feedback02_bdl"
ANCHOR = "a0258"


def dump(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf8")


class TextCapture(Capture):
    def synthesize_segment(self, *args, **kwargs):
        action = kwargs["english_phone_transform"]

        def remember(ctrl, spans):
            self.spans = list(spans)
            fitted = action(ctrl, spans)
            assert len(fitted.voiced) == len(ctrl.voiced)
            return fitted

        kwargs["english_phone_transform"] = remember
        return super().synthesize_segment(*args, **kwargs)


def semitones(hz):
    return 12 * np.log2(np.maximum(hz, 1) / 120)


def plan_rows(text, observed, length):
    """Row features available from text and phone boundaries alone, on either clock."""
    plan = plan_en_v2(text)
    phones = plan["phones"]
    pairs = SequenceMatcher(None, [category(p["ipa"]) for p in phones],
                            [category(row[0]) for row in observed], autojunk=False)
    matched = [(i + k, j + k) for i, j, n in pairs.get_matching_blocks() for k in range(n)]
    x = np.zeros((length, 20), dtype=float)
    used = np.zeros(length, dtype=bool)
    n_words = len(plan["words"])
    for i, j in matched:
        p = phones[i]
        _, lo, hi = observed[j]
        hi = min(hi, length)
        if hi <= lo:
            continue
        word = p["word_idx"]
        pos = word / max(n_words - 1, 1)
        left = word == 0
        right = word == n_words - 1
        accent = float(p["stress"] == 1 and not p["is_func"])
        func = float(p["is_func"])
        vowel = float(p["is_vowel"])
        phase = (np.arange(hi - lo) + 0.5) / (hi - lo)
        wphase = (p["phone_in_word_idx"] + phase) / p["word_n_phones"]
        t = (np.arange(lo, hi) + 0.5 - observed[0][1]) / max(1, observed[-1][2] - observed[0][1])
        vals = [1, t, t**2, pos, pos**2, left, right, func, vowel, accent,
                wphase, wphase**2, wphase * left, wphase * right, func * wphase,
                accent * (phase - 0.5), accent * np.sin(np.pi * phase),
                right * bool(plan["is_question"]), accent * pos, right * vowel]
        x[lo:hi] = np.column_stack(np.broadcast_arrays(*vals))
        used[lo:hi] = True
    return x, used


def blake_key(s):
    return hashlib.sha256(("feedback02-bdl-pitch-v1/" + s).encode()).hexdigest()


def protocol():
    split = data.load_split()
    register = sorted(split["enroll_indices"], key=blake_key)
    test = sorted(set(split["test_indices"]) - {ANCHOR, "b0016"}, key=blake_key)
    return dict(fit=register[:80], dev=register[80:86], heldout=test[:12], anchor=ANCHOR,
                mix_grid=[0.0, 0.35, 0.65, 1.0], primary="mean per-sentence aligned F0 RMSE semitones",
                detail="Fit on labelled enrollment phone frames. Choose mix on 6 reserved enrollment texts. Heldout uses 12 distinct old test prompts, excluding both listening anchors.")


def fit(rows, lookup):
    xx, xy = np.zeros((20, 20)), np.zeros(20)
    records = []
    for sid in rows:
        item = lookup["bdl", sid]
        wav = data.read_wav_24k(data.REPO / item["path"])
        try:
            spans = read_lab("bdl", sid, len(wav))
        except LabelClockMismatch:
            records.append(dict(id=sid, used=False))
            continue
        f = _fast_mfcc_and_f0_24k(wav)
        x, mask = plan_rows(item["text"], spans, len(f["voiced"]))
        mask &= f["voiced"] & (f["f0_hz"] > 65) & (f["f0_hz"] < 220)
        mask &= f["p_db"] > np.percentile(f["p_db"], 90) - 25
        if mask.sum() < 20:
            records.append(dict(id=sid, used=False))
            continue
        x = x[mask]
        y = semitones(f["f0_hz"][mask])
        # Give every sentence equal weight and limit influence of isolated octave errors.
        y = np.clip(y, np.median(y) - 6, np.median(y) + 6)
        xx += (x.T @ x) / len(x)
        xy += x.T @ y / len(x)
        records.append(dict(id=sid, used=True, frames=len(y)))
    return np.linalg.solve(xx + np.diag([0.001] + [0.07] * 19), xy), records


def predicted_pitch(base, text, spans, weights):
    x, matched = plan_rows(text, spans, len(base.voiced))
    good = base.voiced & matched
    if not np.any(good):
        return base.f0_hz.copy()
    # Interpolate phone-edge gaps then smooth on a 15 ms time scale.
    index = np.arange(len(good))
    fitted = gaussian_filter1d(np.interp(index, index[good], (x @ weights)[good]), 3)
    fitted = np.clip(fitted, -8, 8)
    return np.where(base.voiced, 120 * 2 ** (fitted / 12), base.f0_hz)


def mix_pitch(base, predicted, mix):
    ctrl = base.copy()
    v = base.voiced
    ctrl.f0_hz[v] = base.f0_hz[v] * (predicted[v] / base.f0_hz[v]) ** mix
    return ctrl


def assert_pitch_only(base, ctrl):
    for f in fields(base):
        if f.name != "f0_hz":
            assert np.array_equal(getattr(base, f.name), getattr(ctrl, f.name)), f.name
    assert np.array_equal(ctrl.f0_hz[~base.voiced], base.f0_hz[~base.voiced])


def reference(item):
    return _rms_norm(data.active_region(data.read_wav_24k(data.REPO / item["path"])), target_dbfs=-20)


def run_line(studio, item, weights, mixes, export=False):
    encoded = synthesize(item["text"], "bdl", studio=studio)
    ctrl, options = studio.control, studio.options
    base_wave = engine.normalize_audio(studio.raw, target_dbfs=studio.clip.params["target_dbfs"])
    assert engine.encode_wav_bytes(base_wave) == encoded
    proposed = predicted_pitch(ctrl, item["text"], studio.spans, weights) if weights is not None else None
    variants = {"current": ctrl}
    for mix in mixes:
        variants[f"mix_{mix:g}"] = mix_pitch(ctrl, proposed, mix)
    # Targets are opened only after all text-derived controls have been formed.
    real = reference(item)
    nat = measured_controls(real)
    h0, active0 = alignment_features(base_wave, ctrl)
    h1, _ = alignment_features(real, nat)
    d, s = _dtw_align_path(h0, h1)
    mapping = frame_map(ctrl, nat, d, s)
    truth = nat.f0_hz.copy()
    v = np.flatnonzero(nat.voiced)
    truth[v] = median_filter(truth[v], size=3, mode="nearest")
    target = 2 ** mapping.sample(np.log2(np.maximum(truth, 1)))
    valid = mapping.valid & active0 & ctrl.voiced & (target > 65) & (target < 220)
    oracle = ctrl.copy()
    oracle.f0_hz[valid] = target[valid]
    variants["reference_pitch"] = oracle
    trimmed = _active_slice(base_wave, None, None)
    start = (trimmed.ctypes.data - base_wave.ctypes.data) // base_wave.itemsize
    cut = slice(start, start + len(trimmed))
    if export and item["sentence"] == ANCHOR:
        old = data.read_wav_24k(OUT.parent / "buzz_detail_followup/bdl_a0258_current.wav")
        offset = int(np.argmax(correlate(base_wave, old, mode="valid", method="fft")))
        cut = slice(offset, offset + len(old))
        assert np.corrcoef(base_wave[cut], old)[0, 1] > 0.999999
    rows = {}
    for name, c in variants.items():
        assert_pitch_only(ctrl, c)
        pred, gold = semitones(c.f0_hz[valid]), semitones(target[valid])
        err = pred - gold
        rows[name] = dict(rmse_st=float(np.mean(err**2)**0.5),
                          centered_rmse_st=float(np.std(err)),
                          corr=float(np.corrcoef(pred, gold)[0, 1]),
                          range_st=float(np.ptp(np.percentile(pred, [10, 90]))))
        if export:
            wav = base_wave if name == "current" else engine.normalize_audio(
                synthesize_larynx_v2(c, **options), target_dbfs=studio.clip.params["target_dbfs"])
            name = "text_pitch" if name.startswith("mix_") else name
            (OUT / f"bdl_{item['sentence']}_{name}.wav").write_bytes(
                engine.encode_wav_bytes(_rms_norm(wav[cut], target_dbfs=-20)))
    if export:
        (OUT / f"bdl_{item['sentence']}_real.wav").write_bytes(engine.encode_wav_bytes(real))
    return dict(sid=item["sentence"], text=item["text"], matched_voiced_frames=int(valid.sum()),
                active_voiced_frames=int((active0 & ctrl.voiced).sum()), conditions=rows)


def render_new(text, output):
    """Read the fitted lock and supplied English text. No test reference is opened."""
    lock = json.loads((OUT / "locked.json").read_text(encoding="utf8"))
    st = TextCapture()
    synthesize(text, "bdl", studio=st)
    pitch = predicted_pitch(st.control, text, st.spans, np.array(lock["weights"]))
    ctrl = mix_pitch(st.control, pitch, lock["mix"])
    assert_pitch_only(st.control, ctrl)
    wav = engine.normalize_audio(synthesize_larynx_v2(ctrl, **st.options), target_dbfs=st.clip.params["target_dbfs"])
    output.write_bytes(engine.encode_wav_bytes(wav))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.text is not None:
        if args.output is None:
            parser.error("--text needs --output")
        return render_new(args.text, args.output)
    OUT.mkdir(exist_ok=True)
    p = protocol()
    dump("protocol.json", p)
    idx = data.by_key(data.load_manifest())
    studio = TextCapture()
    anchor = idx["bdl", ANCHOR]
    dump("anchor_baseline.json", run_line(studio, anchor, None, [], True))
    weights, fitted = fit(p["fit"], idx)
    print("enrollment fit", sum(q["used"] for q in fitted), flush=True)
    dev = [run_line(studio, idx["bdl", sid], weights, p["mix_grid"]) for sid in p["dev"]]
    def average(group, key, metric="rmse_st"):
        return float(np.mean([row["conditions"][key][metric] for row in group]))
    mix = min(p["mix_grid"], key=lambda k: average(dev, f"mix_{k:g}"))
    dump("locked.json", dict(mix=mix, weights=weights.tolist(), fit=fitted, dev=dev))
    print("locked", mix, flush=True)
    a = run_line(studio, anchor, weights, [mix], True)
    dump("anchor.json", a)
    tests = []
    key = f"mix_{mix:g}"
    for sid in p["heldout"]:
        tests.append(run_line(studio, idx["bdl", sid], weights, [mix]))
        print("test", sid, flush=True)
    summary = {k: {m: average(tests, k, m) for m in tests[0]["conditions"][k]}
               for k in ("current", key)}
    summary["improved_rmse"] = sum(r["conditions"][key]["rmse_st"] < r["conditions"]["current"]["rmse_st"]
                                   for r in tests)
    dump("heldout.json", dict(rows=tests, summary=summary))
    print(summary, flush=True)


if __name__ == "__main__":
    main()
