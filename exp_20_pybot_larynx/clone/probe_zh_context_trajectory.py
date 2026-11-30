"""Text-conditioned context retrieval from the original Mandarin training controls."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import pickle
from unittest.mock import patch

import numpy as np

from exp_20_pybot_larynx import EXP_DIR, SR
from exp_20_pybot_larynx.acoustics.build_stage5_knowledge import DEFAULT_S5_CACHE_PATH
from exp_20_pybot_larynx.acoustics.knowledge import get_splits, load_v15_index_cached
from exp_20_pybot_larynx.acoustics.knowledge_stage7 import build_stage7_control
from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice, _rms_norm
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env
from exp_v15_bznsyp_tts.index_bznsyp_v15 import read_bznsyp_wav_24k
from exp_v5_eval.metrics import compute_spectral_distances
from pybot_webui import crossling, engine

OUTPUT = EXP_DIR / "samples" / "zh_context_trajectory"


def sample_curve(values, size):
    """Resample phase-bin centers at frame centers, extending the endpoint values."""
    positions = np.clip((np.arange(size) + .5) * len(values) / size - .5, 0, len(values) - 1)
    left = positions.astype(int)
    frac = positions - left
    if values.ndim == 2:
        frac = frac[:, None]
    return values[left] * (1 - frac) + values[np.minimum(left + 1, len(values) - 1)] * frac


@dataclass(frozen=True)
class Mode:
    neighbors: int
    source: str
    reshape_clock: bool = False
    full_resolution: bool = False
    spectral_power: float = 0.


MODES = {
    "shape16": Mode(16, "envelope"),
    "source16": Mode(16, "excitation"),
    "joint16": Mode(16, "all"),
    "joint64": Mode(64, "all"),
    "joint4": Mode(4, "all"),
    "joint16clock": Mode(16, "all", True),
    "amplitude16": Mode(16, "envelope", spectral_power=.7),
    "power16": Mode(16, "envelope", spectral_power=1.5),
    "full8": Mode(8, "envelope", full_resolution=True),
    "full8amp": Mode(8, "envelope", full_resolution=True, spectral_power=.7),
    "full8joint": Mode(8, "all", full_resolution=True, spectral_power=.7),
}


class TrainingTrajectories:
    def __init__(self, cache_path=DEFAULT_S5_CACHE_PATH):
        with Path(cache_path).open("rb") as stream:
            self.bank = pickle.load(stream)
        b = self.bank
        records = b["utt_prosody_records"]
        train, dev, held = get_splits()
        assert set(records) == set(train)
        self.texts = {r["text"] for r in records.values()}
        self.train_ids = set(train)
        self.vocabulary = {}
        self.by_final = defaultdict(list)
        self.by_onset = defaultdict(list)
        labels, features, pitch, lengths, onset_index = [], [], [], [], []
        onset_count = 0
        self.log_reference = float(np.median(b["utt_log_refs"]))
        self.utt_reference = dict(zip(records, b["utt_log_refs"], strict=True))
        self.token_keys = []
        self.index = load_v15_index_cached()
        for uid, record in records.items():
            syllables = record["syls"]
            available = [n for n in range(self.index["train_utt_metas"][uid]["n_syllables"])
                         if (uid,n) in self.index["by_utt_syl"]]
            assert len(available) == len(syllables)
            for i, syl in enumerate(syllables):
                _, char, o, f, t, dur, on_ms, _, _, f3, _, pos, brk, _ = syl
                row = len(labels)
                self.token_keys.append((uid, available[i]))
                self.by_final[f].append(row)
                if o and on_ms:
                    self.by_onset[o].append(row)
                    onset_index.append(onset_count)
                    onset_count += 1
                else:
                    onset_index.append(-1)
                prev = syllables[i - 1] if i and pos != 0 else None
                nxt = syllables[i + 1] if i + 1 < len(syllables) and syl[-1] < 25 else None
                fields = [char, o, f, t, brk, int(prev is None), int(nxt is None),
                          prev[3] if prev else "", nxt[2] if nxt else "", nxt[3] if nxt else "",
                          prev[4] if prev else 0, nxt[4] if nxt else 0]
                labels.append([self.encode(v) for v in fields])
                features.append([np.log(max(5, dur)), np.log(max(5, on_ms))])
                pitch.append(np.log(record["utt_f0_med"]) + np.asarray(f3) * np.log(2) / 12)
                lengths.append([dur, on_ms])
        self.labels = np.asarray(labels, dtype=np.int32)
        self.features = np.asarray(features, dtype=np.float32)
        self.pitch = np.asarray(pitch, dtype=np.float32)
        self.lengths = np.asarray(lengths, dtype=np.float32)
        self.onset_index = np.asarray(onset_index)
        self.by_final = {k: np.asarray(ix) for k, ix in self.by_final.items()}
        self.by_onset = {k: np.asarray(ix) for k, ix in self.by_onset.items()}
        assert len(labels) == len(b["fi_cep"]) and onset_count == len(b["on_cep"])
        assert np.array_equal(self.lengths[:, 0], b["fi_dur"])
        assert np.array_equal(self.lengths[self.onset_index >= 0, 1], b["on_dur"])
        assert not self.train_ids.intersection(dev + held)

    @lru_cache(maxsize=1000)
    def real_token(self, row):
        uid, i = self.token_keys[row]
        assert uid in self.train_ids
        index = self.index
        tok = index["tokens"][index["by_utt_syl"][uid,i]]
        assert self.labels[row,0] == self.vocabulary[tok.hanzi]
        cache = OUTPUT / "training_controls" / f"{uid}_{i}.npz"
        if cache.is_file():
            with np.load(cache) as d:
                return d["env"].astype(np.float32), d["voiced"]
        wav = read_bznsyp_wav_24k(EXP_DIR.parent / "legacy" / index["train_utt_metas"][uid]["wav_path"])
        pad = 14
        start = max(0,tok.start_fr - pad)
        src = wav[start*120:(tok.end_fr+pad)*120]
        env, _, voiced, _ = analyze_true_harmonic_env(src, bap_scale=1.)
        a = tok.start_fr - start
        b = min(len(env), tok.end_fr - start)
        assert b > a
        offset = self.utt_reference[uid] - self.log_reference
        env, voiced = (env[a:b] - offset).astype(np.float16), voiced[a:b]
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, env=env, voiced=voiced)
        return env.astype(np.float32), voiced

    def encode(self, label):
        return self.vocabulary.setdefault(label, len(self.vocabulary))

    def query(self, spans, i, ctrl):
        s = spans[i]
        prev = spans[i-1] if i and s.start_fr - spans[i-1].end_fr < 3 else None
        nxt = spans[i+1] if i+1 < len(spans) and spans[i+1].start_fr - s.end_fr < 3 else None
        fields = [s.hanzi, s.onset, s.final, s.tone, s.prosodic_break, int(prev is None), int(nxt is None),
                  prev.final if prev else "", nxt.onset if nxt else "", nxt.final if nxt else "",
                  prev.tone if prev else 0, nxt.tone if nxt else 0]
        on = (s.split_fr - s.start_fr) * 5
        dur = (s.end_fr - s.start_fr) * 5
        region = ctrl.f0_hz[s.split_fr:s.end_fr]
        vi = np.flatnonzero(region > 40)
        f3 = np.interp(np.asarray([.2, .5, .8]) * max(1,len(region)-1), vi, np.log(region[vi])) if len(vi) else None
        return np.asarray([self.vocabulary.get(v, -1) for v in fields]), np.log(np.maximum(5, [dur, on])), f3

    def neighbors(self, pool, query, n, onset):
        fields, duration, pitch = query
        weights = np.asarray([.55, 1.7, 1.7, .65, .30, .62, .9, .32, .32, .15, .1, .1])
        distances = (self.labels[pool] != fields) @ weights
        distances += np.abs(self.features[pool, 0] - duration[0]) * .7
        if onset:
            distances += np.abs(self.features[pool, 1] - duration[1]) * .8
        if pitch is not None:
            distances += np.mean(np.abs(self.pitch[pool] - pitch), axis=1) * 2.5
        n = min(n, len(pool))
        sel = np.argpartition(distances, n - 1)[:n]
        weights = np.exp(-(distances[sel] - distances[sel].min()) * 1.5)
        return pool[sel], weights / weights.sum()

    def envelope(self, kind, rows, ids, weights, size, voicing, mode):
        if mode.full_resolution:
            spectra, voices = [], []
            for row in rows:
                env, voiced = self.real_token(int(row))
                boundary = min(len(env)-1, int(round(self.lengths[row,1] / 5)))
                side = slice(None, max(1,boundary)) if kind == "on" else slice(boundary,None)
                spectra.append(sample_curve(env[side], size))
                voices.append(sample_curve(voiced[side].astype(float), size))
            same = np.abs(np.stack(voices) - voicing[None,:])
            w = weights[:,None] * np.exp(-2.5 * same)
            w = (w / w.sum(axis=0))[:,:,None]
            spectra = np.stack(spectra)
        else:
            curves = self.bank[kind + "_cep"][ids].astype(np.float32)
            spectra = np.stack([cep_to_log_env(sample_curve(c, size)) for c in curves]) + self.log_reference
            w = weights[:,None,None]
        # Mix shape and level separately, avoiding domination by a louder neighbor.
        levels = .5 * np.log(np.mean(np.exp(2*spectra),axis=-1, keepdims=True))
        shape = spectra - levels
        power = mode.spectral_power
        average = np.log(np.sum(w * np.exp(power*shape), axis=0)) / power if power else (w*shape).sum(axis=0)
        average -= .5 * np.log(np.mean(np.exp(2*average), axis=-1,keepdims=True))
        return average + np.sum(w*levels,axis=0)

    def apply(self, ctx, original, mode):
        out = original.copy()
        for i, syl in enumerate(ctx.syllables):
            query = self.query(ctx.syllables, i, original)
            start, split, end = syl.start_fr, syl.split_fr, syl.end_fr
            pool = self.by_final.get(syl.final)
            if pool is None or end <= start:
                continue
            neighbors, w = self.neighbors(pool, query, mode.neighbors, False)
            pred_pitch = w @ self.pitch[neighbors]
            if mode.reshape_clock and syl.onset and end - start > 2:
                ratio = w @ (self.lengths[neighbors, 1] / self.lengths[neighbors, 0])
                split = start + int(np.clip(round((end - start) * ratio), 1, end-start-1))
            regions = [("fi", split, end, neighbors, neighbors, w)]
            if split > start and syl.onset in self.by_onset:
                on, ow = self.neighbors(self.by_onset[syl.onset], query, mode.neighbors, True)
                regions.append(("on", start, split, on, self.onset_index[on], ow))
            for kind, a, b, rows, ids, weights in regions:
                if b <= a:
                    continue
                def curve(feature):
                    data = self.bank[kind + "_" + feature][ids].astype(np.float32)
                    return sample_curve(np.tensordot(weights, data, axes=1), b-a)
                if mode.source != "excitation":
                    if mode.full_resolution or mode.spectral_power:
                        out.log_env[a:b] = self.envelope(kind, rows, ids, weights, b-a, original.voiced[a:b], mode)
                    else:
                        out.log_env[a:b] = cep_to_log_env(curve("cep")) + self.log_reference
                if mode.source != "envelope":
                    voiced = curve("vp") >= .48
                    f0 = np.interp(np.linspace(0., 1., b-a), [.2, .5, .8], pred_pitch)
                    if kind == "on":
                        f0.fill(pred_pitch[0])
                    out.f0_hz[a:b] = np.where(voiced, np.exp(f0), 0.)
                    out.voiced[a:b] = voiced
                    out.bap[a:b] = np.clip(curve("bap"), .003, .998)
        return out


def evaluate(mode_names, ids, metas, bank, studio, save_wav=False):
    rows = []
    for n, uid in enumerate(ids):
        item = metas[uid]
        assert uid not in bank.train_ids and item["text"] not in bank.texts
        generated = {"studio": studio.synthesize_segment(item["text"], clip_id=uid).samples}
        for name in mode_names:
            def replace(ctx, f0_hz, voiced, knowledge, **kwargs):
                base, meta = build_stage7_control(ctx, f0_hz, voiced, knowledge, **kwargs)
                return bank.apply(ctx, base, MODES[name]), meta
            with patch.object(crossling, "build_stage7_control", replace):
                generated[name] = studio.synthesize_segment(item["text"], clip_id=uid).samples
        # Reference is read after all candidate waveforms have been synthesized.
        ref = _rms_norm(_active_slice(read_bznsyp_wav_24k(EXP_DIR.parent / "legacy" / item["wav_path"]), None, None))
        scores = {}
        for name, wav in generated.items():
            wav = _rms_norm(_active_slice(wav, None, None))
            scores[name] = compute_spectral_distances(ref, wav, sr=SR)["mel_lsd_db"]
            if n == 0 and save_wav:
                (OUTPUT / f"{uid}_{name}.wav").write_bytes(engine.encode_wav_bytes(wav))
        rows.append({"id":uid, "scores_db":scores})
        print(uid, {k: round(v,3) for k,v in scores.items()}, flush=True)
    return rows


def means(rows):
    return {k: float(np.mean([r["scores_db"][k] for r in rows])) for k in rows[0]["scores_db"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["dev","held"], default="dev")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--count", type=int, default=12)
    args = parser.parse_args()
    OUTPUT.mkdir(exist_ok=True, parents=True)
    bank = TrainingTrajectories()
    train, dev, held = get_splits()
    index = load_v15_index_cached()
    studio = engine.LarynxStudioEngine()
    studio.ensure_ready()
    if args.split == "dev":
        ids = [dev[i] for i in np.rint(np.linspace(0,len(dev)-1,args.count)).astype(int)]
        rows = evaluate(args.modes, ids, index["train_utt_metas"], bank, studio)
        score = means(rows)
        best = min(args.modes, key=score.get)
        report = dict(train=len(train), ids=ids, rows=rows, means=score, best=best)
        name = "development.json"
    else:
        dev_report = json.loads((OUTPUT / "development.json").read_text("utf8"))
        best = dev_report["best"]
        rows = evaluate([best], held, index["held_utt_metas"], bank, studio, save_wav=True)
        report = dict(selected_on_dev=best, rows=rows, means=means(rows))
        name = "heldout.json"
    (OUTPUT / name).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(report["means"], flush=True)


if __name__ == "__main__":
    main()
