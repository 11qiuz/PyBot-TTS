"""Calibrate native English filter envelopes with paired *training* speech spectra."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.clone.probe_english_envelope import log_level
from exp_20_pybot_larynx.crossling.en_stage10_renderer import (
    _predict_en_prosody_stage10_or_fallback, build_stage10_en_control,
)
from exp_20_pybot_larynx.crossling.knowledge_en_stage10 import get_en_stage10_knowledge
from exp_20_pybot_larynx.larynx.synth import LarynxControl, log_env_to_cep
from exp_v5_eval.metrics import _mel_filterbank
from pybot_webui.presets import VoiceParams


MEL_BANDS = 40
NFFT = 2048
FILTERS = _mel_filterbank(SR, NFFT, MEL_BANDS)
CENTERS_HZ = FILTERS.argmax(axis=1) * SR / NFFT


def native_input(text, seed):
    bank = get_en_stage10_knowledge()
    ctrl, _ = build_stage10_en_control(text, bank.speaker_f0_med_hz, VoiceParams(seed=seed),
                                       en_kb=bank, project_to_zh_speaker=False, clone_target_profile=None)
    plans, pitch, _, _, _ = _predict_en_prosody_stage10_or_fallback(
        text, base_f0_hz=bank.speaker_f0_med_hz, speed=1., pause_scale=1., range_sc=1.,
        clause_pos=(0., 1.), is_clause_final=True, is_question=None, focus_spans=None, seed=seed)
    assert len(pitch) == len(ctrl.voiced)
    return ctrl, plans


def predictors(ctrl, plans):
    cep = log_env_to_cep(ctrl.log_env, n_cep=25)[:, 1:] / 8
    n = len(cep)
    ix = np.arange(n)
    prev = cep[np.maximum(ix - 5, 0), :12]
    after = cep[np.minimum(ix + 5, n - 1), :12]
    level = log_level(ctrl.log_env)[:, 0]
    phase = np.zeros(n)
    duration = np.zeros(n)
    stress = np.zeros(n)
    word_pos = np.zeros(n)
    phones = np.full(n, "sil", dtype="U12")
    for span in plans:
        a, b = span["start_fr"], span["end_fr"]
        phones[a:b] = span["phone"]
        phase[a:b] = ((np.arange(b - a) + .5) / max(1, b-a) - .5) * 2
        duration[a:b] = np.log(max(1, b-a)/15.)
        stress[a:b] = int(span.get("stress") or 0)
        word_pos[a:b] = int(span.get("word_pos", 0))
    x = np.column_stack([cep, prev, after, phase, phase**2, duration, stress, word_pos,
                         ctrl.voiced.astype(float), np.log(np.maximum(ctrl.f0_hz, 55.) / 185.),
                         level - np.percentile(level, 85), ctrl.bap[:, :3]])
    return x.astype(np.float32), phones


@dataclass
class Calibration:
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    phone_names: np.ndarray
    phone_weights: np.ndarray

    def save(self, path: Path):
        np.savez_compressed(path, **vars(self))

    @classmethod
    def load(cls, path: Path):
        with np.load(path, allow_pickle=False) as archive:
            return cls(**{k: archive[k] for k in archive.files})

    @staticmethod
    def design(x, mean, scale):
        normalized = np.clip((x - mean) / scale, -5., 5.)
        return np.column_stack([np.ones(len(x)), normalized])

    @classmethod
    def fit(cls, x, phones, target):
        mean, scale = x.mean(axis=0), np.maximum(x.std(axis=0), .03)
        features = cls.design(x, mean, scale)
        def solve(design, response, penalty):
            penalty_matrix = penalty * np.eye(design.shape[1])
            penalty_matrix[0, 0] *= .05
            return np.linalg.solve(design.T @ design + penalty_matrix, design.T @ response)
        weights = solve(features, target, 60.)
        residual = target - features @ weights
        names = np.unique(phones)
        phone_weights = []
        for phone in names:
            match = phones == phone
            phone_weights.append(solve(features[match], residual[match], 400.))
        return cls(mean, scale, weights, names, np.stack(phone_weights))

    def correct(self, ctrl: LarynxControl, plans, *, strength=1., level_strength=.0):
        x, phones = predictors(ctrl, plans)
        design = self.design(x, self.mean, self.scale)
        delta = design @ self.weights
        for phone, weights in zip(self.phone_names, self.phone_weights):
            keep = phones == phone
            delta[keep] += design[keep] @ weights
        shape = gaussian_filter1d(delta[:, :MEL_BANDS], .8, axis=0)
        shape = np.clip(shape, -15., 15.) * np.log(10.)/20.
        hz = np.linspace(0, SR/2, ctrl.log_env.shape[1])
        rhs = np.interp(hz, CENTERS_HZ, np.arange(MEL_BANDS))
        lo, hi = np.floor(rhs).astype(int), np.ceil(rhs).astype(int)
        w = rhs - lo
        env = ctrl.log_env + strength * (shape[:, lo]*(1.-w) + shape[:, hi]*w)
        gain = np.clip(delta[:, -1:], -12., 12.) * np.log(10.)/20.
        env += log_level(ctrl.log_env) - log_level(env) + level_strength * gain
        result = ctrl.copy()
        active = phones != "sil"
        result.log_env[active] = env[active]
        return result
