"""Interpolate measured English phone trajectories selected by lexical and phonetic context."""
from __future__ import annotations

from collections import defaultdict
from functools import lru_cache
import pickle

import numpy as np
from scipy.ndimage import gaussian_filter1d

from exp_20_pybot_larynx import EXP_DIR
from exp_20_pybot_larynx.crossling.en_frontend_v2 import plan_en_v2
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env
from exp_20_pybot_larynx.clone.probe_english_envelope import log_level


TRAIN = EXP_DIR / "crossling_data" / "en_stage10_train_tokens.pkl"


@lru_cache(1)
def groups():
    with TRAIN.open("rb") as fh:
        data = pickle.load(fh)
    train = set(data["train_ids"])
    assert train.isdisjoint(data["heldout_ids"]) and all(not uid.startswith("LJ050-") for uid in train)
    by_phone = defaultdict(list)
    for utt in data["utterances"]:
        assert utt["id"] in train
        seq = utt["phones"]
        for i,t in enumerate(seq):
            if t["quarantine_reason"] in ("near_silent", "voiced_contradiction"):
                continue
            neighbors = tuple(seq[i+j]["ipa"] if 0 <= i+j < len(seq) else "SIL" for j in (-2,-1,1,2))
            by_phone[t["ipa"]].append((t, neighbors))
    out = {}
    for ipa, entries in by_phone.items():
        tokens, neighbors = zip(*entries)
        c = {k: np.asarray([t[k] for t in tokens]) for k in
             ("utt_id", "word", "phone_in_word_idx", "is_word_final", "stress", "allophone", "is_phrase_final", "purity_ok",
              "dur_ms", "f0_med_st", "f0_st_5", "f0_has_voiced", "prev_cls", "next_cls",
              "cep_5", "vp_5", "bap_5")}
        c["stress"] = np.array([-1 if s is None else s for s in c["stress"]])
        c["neighbors"] = np.asarray(neighbors)
        out[ipa] = c
    return out


def context_control(text, base, plans, *, k=6, keep_fine=.25, mix_source=.6, keep_level=.25,
                    predict_source=False, exclude_uid=None):
    bank = groups()
    details = plan_en_v2(text)["phones"]
    spoken = [p for p in plans if not p.get("is_pause")]
    assert len(spoken) == len(details) and all(a["ipa"] == b["ipa"] for a,b in zip(spoken, details))
    out = base.copy()
    if not base.voiced.any():
        return out
    ref = np.median(log_level(base.log_env)[base.voiced])
    desired_levels = np.full(len(base.voiced), np.nan)
    present = np.zeros(len(base.voiced), dtype=bool)
    voiced_f0 = np.flatnonzero(base.voiced & (base.f0_hz > 45.))
    pitch_line = np.interp(np.arange(len(base.voiced)), voiced_f0, base.f0_hz[voiced_f0])
    for i,(p,ph) in enumerate(zip(spoken, details)):
        a, b = p["start_fr"], p["end_fr"]
        if b <= a or ph["ipa"] not in bank:
            continue
        c = bank[ph["ipa"]]
        nei = [details[i+j]["ipa"] if 0<=i+j<len(details) else "SIL" for j in (-2,-1,1,2)]
        distance = ((c["neighbors"] != np.asarray(nei)) * [1., 2.8, 2.8, 1.]).sum(axis=1)
        distance += 1.8*(c["word"] != ph["word"]) + .5*(c["phone_in_word_idx"] != ph["phone_in_word_idx"])
        distance += .6*(c["allophone"] != p["phone"]) + .75*(c["is_word_final"] != ph["is_word_final"])
        distance += .6*(c["is_phrase_final"] != ph["is_phrase_final"]) + .6*(c["stress"] != (-1 if ph["stress"] is None else ph["stress"]))
        distance += 1.7*(~c["purity_ok"]) + .95*np.abs(np.log(c["dur_ms"] / (5*(b-a))))
        if exclude_uid is not None:
            distance[c["utt_id"] == exclude_uid] = np.inf
        count = min(k, np.isfinite(distance).sum())
        if not count:
            continue
        ix = np.argpartition(distance, count-1)[:count]
        w = np.exp(-(distance[ix]-distance[ix].min())/.8)
        w /= w.sum()
        encoded = np.einsum("i,ijk->jk", w, c["cep_5"][ix])
        source = np.einsum("i,ijk->jk", w, c["bap_5"][ix])
        pos = np.clip((np.arange(b-a)+.5)/(b-a)*5-.5, 0, 4)
        lo, hi = pos.astype(int), np.ceil(pos).astype(int)
        f = pos[:, None] - lo[:, None]
        env = cep_to_log_env(encoded[lo]*(1-f)+encoded[hi]*f)
        env = (1-keep_fine)*env + keep_fine*base.log_env[a:b]
        desired_levels[a:b] = log_level(env)[:, 0]
        present[a:b] = True
        out.log_env[a:b] = env
        out.bap[a:b] = (1-mix_source)*base.bap[a:b] + mix_source*np.clip(2*(source[lo]*(1-f)+source[hi]*f), .003, .998)
        if predict_source:
            probability = w @ c["vp_5"][ix]
            is_voiced = (probability[lo]*(1-f[:, 0])+probability[hi]*f[:, 0]) >= .50
            out.voiced[a:b] = is_voiced
            st = w @ c["f0_st_5"][ix]
            estimated = 202.26 * 2**((st[lo]*(1-f[:, 0])+st[hi]*f[:, 0])/12)
            pitch = np.sqrt(estimated * pitch_line[a:b])
            out.f0_hz[a:b] = np.where(is_voiced, pitch, 0.)
    if not np.any(present & base.voiced):
        return base.copy()
    delta = ref - np.median(desired_levels[present & base.voiced])
    goal = (1-keep_level)*(desired_levels[present, None]+delta) + keep_level*log_level(base.log_env[present])
    out.log_env[present] += goal - log_level(out.log_env[present])
    # Small acoustic transitions across adjacent template boundaries, retaining pause frames.
    filtered = gaussian_filter1d(out.log_env, sigma=.7, axis=0)
    out.log_env[present] = filtered[present]
    return out


def calibrated_context_control(text, base, plans, calibration):
    """Apply the selected native LJSpeech trajectory rule to text-generated controls."""
    correction = calibration.correct(base, plans, strength=1., level_strength=.7)
    candidate = context_control(text, base, plans, k=24, keep_fine=.15, mix_source=.8, keep_level=.1)
    candidate.log_env += .75*(correction.log_env - base.log_env)
    return candidate


def fitted_context_control(text, base, plans, calibration, *, strength, level_strength):
    template = context_control(text, base, plans, k=24, keep_fine=.15, mix_source=.8, keep_level=.1)
    return calibration.correct(template, plans, strength=strength, level_strength=level_strength)
