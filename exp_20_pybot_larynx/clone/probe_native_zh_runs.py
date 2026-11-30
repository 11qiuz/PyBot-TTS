"""Select continuous training-phone trajectories for the native Mandarin voice.

The bank contains only BZNSYP TRAIN items. Reconstruct the selected vocal-tract
and source controls with the existing larynx; never copy audio into the output.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from functools import lru_cache
from unittest.mock import patch

import numpy as np

from exp_20_pybot_larynx import EXP_DIR, HOP, SR
from exp_20_pybot_larynx.acoustics.knowledge import get_splits, load_v15_index_cached, normalize_of
from exp_20_pybot_larynx.clone.probe_english_envelope import log_level
from exp_20_pybot_larynx.clone.verify_clone_melcd import _active_slice, _rms_norm
from exp_20_pybot_larynx.larynx.synth import LarynxControl, retime
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env
from exp_v15_bznsyp_tts.index_bznsyp_v15 import read_bznsyp_wav_24k
from exp_v5_eval.metrics import compute_spectral_distances
from pybot_webui import engine


OUT = EXP_DIR / "samples" / "native_zh_runs"


class TrainingRuns:
    def __init__(self):
        index = load_v15_index_cached()
        train, _, _ = get_splits()
        self.meta = {s: index["train_utt_metas"][s] for s in train}
        self.texts = {r["text"] for r in self.meta.values()}
        self.tokens = [t for t in index["tokens"] if t.uid in self.meta]
        self.at = {(t.uid, t.syl_idx): i for i, t in enumerate(self.tokens)}
        self.keys = [normalize_of(t.onset, t.final) for t in self.tokens]
        self.pools = defaultdict(list)
        for i, key in enumerate(self.keys):
            self.pools[key].append(i)
        self.groups = {}
        self.join_counts = []

    def group(self, key):
        if key not in self.groups:
            pool = np.array(self.pools[key], dtype=int)
            unit = [self.tokens[i] for i in pool]
            context = {}
            for d in (-2, -1, 1, 2):
                adjacent = [self.at.get((t.uid, t.syl_idx + d)) for t in unit]
                context[d] = np.array(["/".join(self.keys[j]) if j is not None else "#" for j in adjacent])
            self.groups[key] = (pool, unit, context)
        return self.groups[key]

    def candidates(self, syls, i, ctrl):
        s = syls[i]
        key = normalize_of(s.onset, s.final)
        pool, unit, context = self.group(key)
        if not len(pool):
            return np.array([-1]), np.array([0.])
        dur = 5 * (s.end_fr - s.start_fr)
        seg = ctrl.f0_hz[s.split_fr:s.end_fr]
        pitch = np.median(seg[seg > 50]) if (seg > 50).any() else 245.
        cost = np.array([
            .75 * abs(np.log(max(5., t.dur_ms) / max(5., dur)))
            + .8 * (t.tone != s.tone) + .48 * (t.hanzi != s.hanzi)
            + .35 * ((t.prosodic_break >= 2) != (s.prosodic_break >= 2))
            + .1 * abs(t.f0_mid_st + 12 * np.log2(self.meta[t.uid]["utt_f0_med_hz"] / pitch))
            for t in unit
        ])
        for offset, labels in context.items():
            j = i + offset
            expected = "/".join(normalize_of(syls[j].onset, syls[j].final)) if 0 <= j < len(syls) else "#"
            cost += (labels != expected) * (1.9 if abs(offset) == 1 else .65)
        keep = np.argsort(cost, kind="stable")[:36]
        return pool[keep], cost[keep]

    def choose(self, syls, ctrl, join):
        choices = [self.candidates(syls, i, ctrl) for i in range(len(syls))]
        chosen = [ids[np.argmin(cost)] for ids, cost in choices]
        if join and choices:
            prev_cost = choices[0][1]
            back = []
            for i in range(1, len(choices)):
                left, right = choices[i-1][0], choices[i][0]
                jumps = np.zeros((len(left), len(right)))
                if left[0] >= 0 and right[0] >= 0 and syls[i].start_fr - syls[i-1].end_fr < 3:
                    end = np.array([self.tokens[k].edge_end_mfcc16[1:13] for k in left], dtype=float)
                    start = np.array([self.tokens[k].edge_start_mfcc16[1:13] for k in right], dtype=float)
                    jumps = .28 * np.sqrt(np.mean((end[:, None] - start) ** 2, axis=2))
                    nxt = [self.at.get((self.tokens[k].uid, self.tokens[k].syl_idx+1), -2) for k in left]
                    jumps[np.array(nxt)[:, None] == right] = -3.5
                path_cost = prev_cost[:, None] + jumps
                link = np.argmin(path_cost, axis=0)
                back.append(link)
                prev_cost = path_cost[link, np.arange(len(right))] + choices[i][1]
            pos = int(np.argmin(prev_cost))
            for i in reversed(range(len(choices))):
                chosen[i] = choices[i][0][pos]
                if i:
                    pos = back[i-1][pos]
        return chosen

    @lru_cache(maxsize=256)
    def segment(self, k):
        token = self.tokens[k]
        path = EXP_DIR.parent / "legacy" / self.meta[token.uid]["wav_path"]
        wav = read_bznsyp_wav_24k(path)
        # Keep enough analysis context at the two cuts. Every cut is on the global hop lattice.
        left = max(0, token.start_fr - 24)
        right = min((len(wav) + HOP - 1) // HOP, token.end_fr + 24)
        env, pitch, voiced, bap = analyze_true_harmonic_env(wav[left*HOP:right*HOP], bap_scale=1.)
        a, b = token.start_fr-left, min(len(voiced), token.end_fr-left)
        return LarynxControl(pitch[a:b], voiced[a:b], env[a:b], bap[a:b], n_samples=(b-a)*HOP)

    def apply(self, ctx, base, choice):
        blend = .5 if choice == "mixed" else 1.
        ids = self.choose(ctx.syllables, base, join=choice != "independent")
        candidate = base.copy()
        used = np.zeros(len(base.voiced), dtype=bool)
        adjacent = 0
        for i, (s, k) in enumerate(zip(ctx.syllables, ids)):
            if k < 0 or s.end_fr <= s.start_fr:
                continue
            token = self.tokens[k]
            donor = self.segment(int(k))
            n = s.end_fr - s.start_fr
            if n == 0 or not len(donor.voiced):
                continue
            moved = retime(donor, np.linspace(0., len(donor.voiced)-1, n), n*HOP)
            sl = slice(s.start_fr, s.end_fr)
            for field in ("log_env", "f0_hz", "bap", "voiced"):
                getattr(candidate, field)[sl] = getattr(moved, field)
            used[sl] = True
            if i and ids[i-1] >= 0:
                prev = self.tokens[ids[i-1]]
                adjacent += prev.uid == token.uid and prev.syl_idx + 1 == token.syl_idx
        self.join_counts.append((adjacent, max(0, len(ids)-1)))
        overlap = used & candidate.voiced & base.voiced
        if not overlap.any():
            return base
        gain = np.median(log_level(base.log_env[overlap]) - log_level(candidate.log_env[overlap]))
        candidate.log_env[used] += gain
        if choice in ("shape", "mixed"):
            candidate.log_env[used] = (1-blend)*base.log_env[used] + blend*candidate.log_env[used]
            candidate.log_env[used] += log_level(base.log_env[used]) - log_level(candidate.log_env[used])
            candidate.f0_hz[:] = base.f0_hz
            candidate.voiced[:] = base.voiced
            candidate.bap[:] = base.bap
        return candidate


def run(split):
    OUT.mkdir(exist_ok=True, parents=True)
    bank = TrainingRuns()
    index = load_v15_index_cached()
    _, dev, held = get_splits()
    if split == "dev":
        ids = np.array(dev)[np.linspace(0, len(dev)-1, 15).round().astype(int)].tolist()
        modes = ["independent", "joint", "shape", "mixed"]
        metas = index["train_utt_metas"]
    else:
        ids = held
        selected = json.loads((OUT / "dev.json").read_text("utf8"))["selected"]
        if selected == "studio":
            raise ValueError("Development favored Studio. Keep the held-out set untouched.")
        modes = [selected]
        metas = index["held_utt_metas"]
    studio = engine.LarynxStudioEngine()
    studio.ensure_ready()
    rows = []
    for uid in ids:
        m = metas[uid]
        assert uid not in bank.meta and m["text"] not in bank.texts
        waves = {"studio": studio.synthesize_segment(m["text"], clip_id=uid).samples}
        for mode in modes:
            previous = studio._arbiter.apply

            def forecast(ctx, ctrl, rules):
                ctrl, trace = previous(ctx, ctrl, rules)
                return bank.apply(ctx, ctrl, mode), trace

            with patch.object(studio._arbiter, "apply", forecast):
                waves[mode] = studio.synthesize_segment(m["text"], clip_id=uid).samples
        ref = _rms_norm(_active_slice(read_bznsyp_wav_24k(EXP_DIR.parent / "legacy" / m["wav_path"]), None, None))
        scores = {k: compute_spectral_distances(ref, _rms_norm(_active_slice(x, None, None)), sr=SR)["mel_lsd_db"]
                  for k, x in waves.items()}
        rows.append(dict(id=uid, scores=scores))
        print(uid, {k: round(v, 3) for k, v in scores.items()}, flush=True)
    means = {k: float(np.mean([r["scores"][k] for r in rows])) for k in rows[0]["scores"]}
    result = dict(split=split, rows=rows, means=means, selected=min(means, key=means.get),
                  training_sentences=len(bank.meta), neighbor_joins=np.sum(bank.join_counts,axis=0).tolist())
    (OUT / f"{split}.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(means, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=["dev", "held"])
    run(parser.parse_args().split)
