"""Model and synthesize context-conditioned English vowel trajectories with DSP."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.linalg import solve
from scipy.sparse import csr_matrix
from scipy.special import logsumexp

from exp_20_pybot_larynx.clone.probe_english_envelope import log_level
from exp_20_pybot_larynx.crossling.en_frontend_v2 import plan_en_v2
from exp_20_pybot_larynx.crossling.en_stage10_renderer import build_stage10_en_control
from exp_20_pybot_larynx.crossling.knowledge_en_stage10 import get_en_stage10_knowledge
from exp_20_pybot_larynx.larynx.synth import cep_to_log_env, retime
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from pybot_webui.presets import VoiceParams

from .m14_probe import _time_map
from .m15_lj_data import (
    CEP, DB_PER_NEPER, GROUPS, N_CEP_MOTION, N_FEATURES, control_observations,
    expand_curve, vowel_contexts,
)

MODES = ("baseline", "mean", "independent", "joint")
N_STATES = 6
SHAPE_STRENGTH = .75
F0_STRENGTH = .75
LEVEL_STRENGTH = .75
DURATION_STRENGTH = .75


def design(vowels, features):
    index = {key: i for i, key in enumerate(features)}
    rows, columns = [], []
    for i, v in enumerate(vowels):
        have = [index[k] for k in v.features if k in index]
        columns.extend(have)
        rows.extend([i] * len(have))
    return csr_matrix((np.ones(len(rows)), (rows, columns)), shape=(len(vowels), len(features)))


@dataclass
class Model:
    feature_keys: np.ndarray
    regression: np.ndarray
    scale: np.ndarray
    centers: np.ndarray
    precision: np.ndarray
    log_normalizer: np.ndarray
    context_keys: np.ndarray
    context_prior: np.ndarray
    prior: np.ndarray
    transition: np.ndarray

    @classmethod
    def fit(cls, measured, vowels, edges):
        counts = Counter(k for v in vowels for k in v.features)
        keys = np.asarray(sorted(k for k, n in counts.items() if n >= 12))
        x = design(vowels, keys)
        gram = (x.T @ x).toarray()
        penalty = np.full(len(keys), 24.)
        penalty[np.flatnonzero(keys == "intercept")] = .01
        gram.flat[:: len(gram) + 1] += penalty
        beta = solve(gram, x.T @ measured, assume_a="pos")

        error = measured - x @ beta
        scale = np.maximum(error.std(axis=0), .05)
        standardized = np.clip(error / scale, -5., 5.)
        weight = np.concatenate([np.full(g.stop - g.start, (g.stop - g.start) ** -.5) for g in GROUPS])
        weighted = standardized * weight
        centers, state = kmeans2(weighted, N_STATES, minit="++", iter=35, seed=2026, missing="raise")
        order = np.argsort(centers[:, 0])
        centers = centers[order] / weight
        state = np.argsort(order)[state]
        prior = (np.bincount(state, minlength=N_STATES) + 1.).astype(float)
        prior /= prior.sum()

        precision = np.zeros((N_STATES, N_FEATURES, N_FEATURES))
        log_normalizer = np.empty((N_STATES, len(GROUPS)))
        for i, group in enumerate(GROUPS):
            pooled = standardized[:, group]
            common_cov = np.atleast_2d(np.cov(pooled, rowvar=False))
            dim = group.stop - group.start
            for k in range(N_STATES):
                delta = pooled[state == k] - centers[k, group]
                cov = .74 * (delta.T @ delta / len(delta)) + .26 * common_cov + .04 * np.eye(dim)
                precision[k, group, group] = solve(cov, np.eye(dim), assume_a="pos")
                log_normalizer[k, i] = -.5 * (dim * np.log(2 * np.pi) + np.linalg.slogdet(cov)[1])

        context_keys, context_ids = np.unique([v.context for v in vowels], return_inverse=True)
        context_counts = 30. * np.tile(prior, (len(context_keys), 1))
        np.add.at(context_counts, (context_ids, state), 1)
        context_prior = context_counts / context_counts.sum(axis=1, keepdims=True)
        transition = 35. * np.tile(prior, (N_STATES, 1))
        np.add.at(transition, (state[edges[:, 0]], state[edges[:, 1]]), 1)
        transition /= transition.sum(axis=1, keepdims=True)
        return cls(keys, beta, scale, centers, precision, log_normalizer, context_keys, context_prior, prior, transition)

    def save(self, path):
        with path.with_suffix(".tmp").open("wb") as handle:
            np.savez_compressed(handle, **vars(self))
        path.with_suffix(".tmp").replace(path)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as saved:
            return cls(**{k: saved[k] for k in saved.files})

    def context(self, vowels):
        result = np.tile(self.prior, (len(vowels), 1))
        by_name = {name: i for i, name in enumerate(self.context_keys)}
        for i, v in enumerate(vowels):
            if v.context in by_name:
                result[i] = self.context_prior[by_name[v.context]]
        return result

    def log_density_gain(self, measured, vowels):
        """Compare a shared mixture state with the product of its four marginal mixtures."""
        mu = design(vowels, self.feature_keys) @ self.regression
        error = (measured - mu) / self.scale
        log_prior = np.log(self.context(vowels))
        likelihood = []
        for i, group in enumerate(GROUPS):
            deviations = error[:, None, group] - self.centers[None, :, group]
            mahalanobis = np.einsum("nkd,kde,nke->nk", deviations, self.precision[:, group, group], deviations)
            likelihood.append(self.log_normalizer[None, :, i] - .5 * mahalanobis)
        joint = logsumexp(log_prior + np.sum(likelihood, axis=0), axis=1)
        independent = sum(logsumexp(log_prior + terms, axis=1) for terms in likelihood)
        return joint - independent

    def predictions(self, observed, vowels):
        mean = design(vowels, self.feature_keys) @ self.regression
        centers = mean[:, None, :] + self.centers * self.scale
        deviation = (observed[:, None] - centers) / self.scale
        losses = np.stack([np.mean(np.minimum(deviation[:, :, group] ** 2, 16.), axis=2) for group in GROUPS])
        unary = -np.log(self.context(vowels))
        transition_penalty = -.45 * np.log(self.transition / self.prior)
        breaks = np.flatnonzero(np.diff([v.phrase for v in vowels])) + 1
        independent = mean.copy()
        joint = mean.copy()
        path_pairs = []
        for members in np.split(np.arange(len(vowels)), breaks):
            joint_states = best_path(unary[members] + .7 * losses[:, members].mean(axis=0), transition_penalty)
            joint[members] = centers[members, joint_states]
            group_states = []
            for group, loss in zip(GROUPS, losses):
                path = best_path(unary[members] + .7 * loss[members], transition_penalty)
                independent[members, group] = centers[members, path, group]
                group_states.append(path)
            path_pairs.extend(zip(joint_states.tolist(), np.column_stack(group_states).tolist()))
        return {"mean": mean, "joint": joint, "independent": independent}, path_pairs


def best_path(unary, transition):
    cost = unary[0].copy()
    back = []
    for row in unary[1:]:
        incoming = cost[:, None] + transition
        back.append(np.argmin(incoming, axis=0))
        cost = row + np.min(incoming, axis=0)
    path = [int(np.argmin(cost))]
    for parent in reversed(back):
        path.append(int(parent[path[-1]]))
    return np.asarray(path[::-1])


def base_control(text, seed):
    phones = plan_en_v2(text)["phones"]
    if not phones:
        raise ValueError("Expected nonempty English text")
    spans = []
    kb = get_en_stage10_knowledge()
    ctrl, subharm = build_stage10_en_control(
        text, kb.speaker_f0_med_hz, VoiceParams(seed=seed), en_kb=kb, project_to_zh_speaker=False,
        clone_target_profile=None, phone_spans=spans,
    )
    if [s.phone for s in spans] != [p["ipa"] for p in phones]:
        raise ValueError("English text plans differ between frontend and renderer")
    return phones, np.asarray([(s.start, s.end) for s in spans]), ctrl, subharm


def allocate_vowel_frames(original, proposed):
    lower = np.ceil(.72 * original).astype(int)
    upper = np.floor(1.40 * original).astype(int)
    total = int(original.sum())
    lo, hi = 0., 4.
    for _ in range(28):
        scale = (lo + hi) / 2
        if np.sum(np.clip(scale * proposed, lower, upper)) < total:
            lo = scale
        else:
            hi = scale
    frames = np.clip(hi * proposed, lower, upper)
    whole = np.floor(frames).astype(int)
    remaining = total - int(whole.sum())
    if remaining:
        order = np.argsort(whole - frames, kind="stable")
        eligible = order[whole[order] < upper[order]]
        whole[eligible[:remaining]] += 1
    if whole.sum() != total or np.any(whole < lower) or np.any(whole > upper):
        raise ValueError("Could not preserve phrase duration")
    return whole


def apply_trajectories(base, spans, selected, observed, targets):
    indices = np.asarray([v.phone for v in selected])
    original = spans[:, 1] - spans[:, 0]
    duration = original.copy()
    phrase_ids = np.asarray([v.phrase for v in selected])
    proposed = original[indices] * np.exp(np.clip(DURATION_STRENGTH * (targets[:, 0] - observed[:, 0]), -.55, .55))
    for phrase in np.unique(phrase_ids):
        here = phrase_ids == phrase
        keep = indices[here]
        duration[keep] = allocate_vowel_frames(original[keep], proposed[here])

    delay = np.r_[0, np.cumsum(duration - original)[:-1]]
    new_spans = np.column_stack((spans[:, 0] + delay, spans[:, 0] + delay + duration))
    if not np.array_equal(new_spans[1:, 0] - new_spans[:-1, 1], spans[1:, 0] - spans[:-1, 1]):
        raise ValueError("Timed pause lengths changed")
    positions, covered = _time_map(len(base.voiced), len(base.voiced), new_spans, spans)
    if not covered.all() or new_spans[-1, 1] != spans[-1, 1]:
        raise ValueError("M15 controls must cover the original sample clock")
    result = retime(base, positions, base.n_samples)
    fields = {"pitch_st": [], "level_db": [], "shape_db": []}
    pitch_change = np.zeros(len(result.voiced))
    pitch_weight = np.zeros(len(result.voiced))
    for i, (a, b) in enumerate(new_spans[indices]):
        n = b - a
        taper = np.minimum(1., np.minimum(np.arange(n), np.arange(n)[::-1]) / 3.)
        taper *= result.voiced[a:b]
        pitch_delta = np.clip(F0_STRENGTH * expand_curve(targets[i, GROUPS[1]] - observed[i, GROUPS[1]], n), -4., 4.)
        level_delta = np.clip(LEVEL_STRENGTH * expand_curve(targets[i, GROUPS[2]] - observed[i, GROUPS[2]], n), -6., 6.)
        coeff = (targets[i, GROUPS[3]] - observed[i, GROUPS[3]]).reshape(2, len(CEP))
        motion = np.zeros((3, N_CEP_MOTION))
        motion[1:, CEP] = coeff
        shape = cep_to_log_env(expand_curve(motion, n)) * SHAPE_STRENGTH
        shape *= taper[:, None]
        if taper.sum() > 0:
            shape -= taper[:, None] * shape.sum(axis=0) / taper.sum()
        shape /= max(1., float(np.max(np.abs(shape))) / (3. / DB_PER_NEPER))
        old = result.log_env[a:b]
        new = old + shape
        result.log_env[a:b] = new + log_level(old) - log_level(new) + (level_delta * taper / DB_PER_NEPER)[:, None]
        pitch_change[a:b] = pitch_delta * taper
        pitch_weight[a:b] = taper
        fields["level_db"].extend(np.abs(level_delta * taper)[taper > 0].tolist())
        fields["shape_db"].extend((DB_PER_NEPER * np.sqrt(np.mean(shape ** 2, axis=1)))[taper > 0].tolist())
    selected_pitch = pitch_weight > 0
    if np.any(selected_pitch):
        shift = np.sum(pitch_change) / np.sum(pitch_weight)
        pitch_change = np.clip(pitch_change - shift * pitch_weight, -4., 4.)
        result.f0_hz[selected_pitch] *= np.exp2(pitch_change[selected_pitch] / 12.)
        fields["pitch_st"] = np.abs(pitch_change[selected_pitch]).tolist()
    changes = {name: float(np.mean(values)) if values else 0. for name, values in fields.items()}
    changes["vowel_duration_ms"] = float(np.mean(np.abs(original[indices] - duration[indices])) * 5.)
    return result, new_spans, changes


def synth_controls(text, seed, model):
    phones, spans, base, subharm = base_control(text, seed)
    vowels, _ = vowel_contexts(phones)
    observed, indices = control_observations(vowels, spans, base)
    selected = [vowels[i] for i in indices]
    output = {"baseline": (base, spans, None)}
    if selected:
        predictions, paths = model.predictions(observed, selected)
        for name in MODES[1:]:
            output[name] = apply_trajectories(base, spans, selected, observed, predictions[name])
    else:
        output.update({name: (base.copy(), spans.copy(), None) for name in MODES[1:]})
        paths = []
    return phones, vowels, output, paths, subharm


def render(ctrl, seed, subharm=0.):
    return synthesize_larynx_v2(ctrl, seed=seed, subharm_strength=float(subharm))
