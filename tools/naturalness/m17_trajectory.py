"""Select single vowel parameter trajectories from measured training data."""

from dataclasses import dataclass
import pickle

import numpy as np

from exp_20_pybot_larynx import HOP, N_CEP, SR
from exp_20_pybot_larynx.larynx.synth import log_env_to_cep

from .m15_lj_data import N_KNOTS, TOKENS
from .m15_lj_model import base_control, design
from .m16_inventory import adjacent
from .m16_spectral_model import apply, contexts, spectrum_coefficients
from .m16_study import verify_controls


POOL_SIZE = 32
COARSE = slice(1, 24)
STRENGTH = .65
SYSTEMS = ("baseline", "m16_coarse", "context", "trajectory", "average", "centered")


@dataclass
class Inventory:
    cep: np.ndarray
    vowel: np.ndarray
    stress: np.ndarray
    neighbor: np.ndarray
    duration: np.ndarray
    transition: np.ndarray
    valid_join: np.ndarray
    utterance: np.ndarray
    phone_index: np.ndarray

    def save(self, path):
        with path.with_suffix(".tmp").open("wb") as handle:
            np.savez_compressed(handle, **vars(self))
        path.with_suffix(".tmp").replace(path)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as saved:
            return cls(**{key: saved[key] for key in saved.files})


def measure_inventory(fit_ids):
    with TOKENS.open("rb") as handle:
        data = pickle.load(handle)
    fit = set(fit_ids)
    if data["speaker"] != "ljspeech" or not fit <= set(data["train_ids"]):
        raise ValueError("M17 requires fixed LJSpeech training alignments")
    records, names, stress, neighbors, duration, transitions, valid, sources, phone_indices = ([] for _ in range(9))
    for row in data["utterances"]:
        if row["id"] not in fit:
            continue
        phones = row["phones"]
        for name, info in contexts(phones):
            i = info.phone
            item = phones[i]
            if item["voiced_frac"] < .70 or item["dur_ms"] < 25.:
                continue
            cep = np.asarray(item["cep_5"], dtype=np.float32)
            if cep.shape != (N_KNOTS, N_CEP) or not np.isfinite(cep).all():
                raise ValueError(f"Bad vowel trajectory in {row['id']}")
            left, right = adjacent(info)
            delta = np.zeros((2, COARSE.stop - 1), dtype=np.float32)
            mask = np.zeros(2, dtype=bool)
            if i > 0 and left != "left=sil" and phones[i-1]["voiced_frac"] >= .65:
                delta[0] = cep[0, COARSE] - phones[i-1]["cep_5"][-1, COARSE]
                mask[0] = True
            if i+1 < len(phones) and right != "right=sil" and phones[i+1]["voiced_frac"] >= .65:
                delta[1] = cep[-1, COARSE] - phones[i+1]["cep_5"][0, COARSE]
                mask[1] = True
            cep[:, 0] = 0.
            records.append(cep.astype(np.float16))
            names.append(name)
            stress.append(info.stress)
            neighbors.append((left, right))
            duration.append(item["dur_ms"])
            transitions.append(delta.astype(np.float16))
            valid.append(mask)
            sources.append(row["id"])
            phone_indices.append(i)
    return Inventory(np.stack(records), np.asarray(names), np.asarray(stress, dtype=np.int8), np.asarray(neighbors),
                     np.asarray(duration, dtype=np.float32), np.stack(transitions), np.stack(valid),
                     np.asarray(sources), np.asarray(phone_indices, dtype=np.int16))


def descriptors(cep):
    y = np.asarray(cep[..., COARSE], dtype=np.float32)
    mid = y.mean(axis=-2)
    entry = y[..., 0, :] - mid
    release = y[..., -1, :] - mid
    turn = y[..., 2, :] - .5 * (y[..., 0, :] + y[..., -1, :])
    return np.stack((mid, entry, turn, release), axis=-2)


@dataclass
class VowelPool:
    indices: np.ndarray
    motion: np.ndarray
    scales: np.ndarray
    joins: np.ndarray
    join_scale: np.ndarray
    join_valid: np.ndarray


def shortlist_with_coverage(pool, ordered):
    """Cover acoustic variation inside the best ranked part of the bank."""
    start = ordered[:min(len(ordered), 192)]
    if len(start) <= POOL_SIZE:
        return start
    vectors = (pool.motion[start] / pool.scales)[:, 1:, :].reshape(len(start), -1)
    chosen = [0]
    mindist = np.full(len(start), np.inf)
    rank_discount = 1. + np.arange(len(start)) / 96.
    while len(chosen) < POOL_SIZE:
        d2 = np.mean((vectors - vectors[chosen[-1]]) ** 2, axis=1)
        mindist = np.minimum(mindist, d2)
        mindist[chosen] = -np.inf
        chosen.append(int(np.argmax(mindist / rank_discount)))
    return start[chosen]


class Selector:
    def __init__(self, model, inventory):
        self.model = model
        self.data = inventory
        self.pools = {}
        for symbol in np.unique(inventory.vowel):
            ids = np.flatnonzero(inventory.vowel == symbol)
            motion = descriptors(inventory.cep[ids])
            scale = np.maximum(motion.std(axis=0), .60)
            joins = inventory.transition[ids].astype(np.float32)
            valid = inventory.valid_join[ids]
            join_scale = np.stack([np.maximum(joins[valid[:, i], i].std(axis=0), .85) if np.any(valid[:, i])
                                   else np.ones(joins.shape[-1]) for i in range(2)])
            self.pools[symbol] = VowelPool(ids, motion, scale, joins, join_scale, valid)

    def select(self, symbol, entry, query, previous_next, duration, audit=False):
        pool = self.pools.get(symbol)
        if pool is None:
            return None
        ids = pool.indices
        left, right = adjacent(entry)
        distance = self.data.neighbor[ids]
        categorical = 2. * (distance[:, 0] != left) + 2. * (distance[:, 1] != right) + (self.data.stress[ids] != entry.stress)
        position = ((pool.motion - descriptors(query)) / pool.scales) ** 2
        center = np.mean(position[:, 0], axis=1)
        motion = np.mean(position[:, 1:], axis=(1, 2))
        timing = np.minimum((np.log(self.data.duration[ids] / max(duration, 5.)) / .5) ** 2, 9.)
        connection = np.zeros(len(ids))
        for i, neighbor in enumerate(previous_next):
            if neighbor is not None:
                edge = query[0 if i == 0 else -1, COARSE] - neighbor
                discrepancy = np.mean(((pool.joins[:, i] - edge) / pool.join_scale[i]) ** 2, axis=1)
                connection += np.where(pool.join_valid[:, i], np.minimum(discrepancy, 9.), 1.)
        cost = .63 * center + .37 * motion + .10 * categorical + .11 * timing + .085 * connection
        context = np.argsort(categorical, kind="stable")[:POOL_SIZE]
        by_motion = np.argsort(cost, kind="stable")
        by_motion_32 = by_motion[:POOL_SIZE]
        chosen_context = context[np.argmin(cost[context])]
        chosen_motion = by_motion_32[0]
        top = by_motion_32[:8]
        average = self.data.cep[ids[top]].astype(np.float32).mean(axis=0)
        result = {"context": self.data.cep[ids[chosen_context]], "trajectory": self.data.cep[ids[chosen_motion]],
                  "average": average, "context_source": int(ids[chosen_context]), "trajectory_source": int(ids[chosen_motion])}
        if audit:
            static = np.argsort(center + .10 * categorical + .11 * timing, kind="stable")[:POOL_SIZE]
            diverse = shortlist_with_coverage(pool, by_motion)
            result["pools"] = {"context32": ids[context], "center32": ids[static], "motion32": ids[by_motion_32],
                               "diverse32": ids[diverse], "all": ids}
        return result

    def plan(self, text, seed, audit=False):
        phones, spans, base, subharm = base_control(text, seed)
        entries = list(contexts(phones))
        if not entries:
            return phones, spans, base, subharm, entries, np.empty((0, N_KNOTS, N_CEP)), []
        x = design([v for _, v in entries], self.model.keys)
        predicted = spectrum_coefficients(x @ self.model.direct_weights)
        cep = log_env_to_cep(base.log_env)
        plans = []
        for j, (symbol, entry) in enumerate(entries):
            i = entry.phone
            a, b = spans[i]
            neighbors = []
            for idx in (i-1, i+1):
                positions = np.empty(0, dtype=int)
                if 0 <= idx < len(spans):
                    start, end = spans[idx]
                    if idx < i and a-end <= 2:
                        positions = np.arange(max(start, end-3), end)
                    elif idx > i and start-b <= 2:
                        positions = np.arange(start, min(end, start+3))
                selected = positions[base.voiced[positions]]
                neighbors.append(cep[selected, COARSE].mean(axis=0) if len(selected) >= 2 else None)
            plans.append(self.select(symbol, entry, predicted[j], neighbors, (b-a)*1000.*HOP/SR, audit=audit))
        return phones, spans, base, subharm, entries, predicted, plans

    def controls(self, text, seed):
        _, spans, base, subharm, entries, predicted, plans = self.plan(text, seed)
        use = [j for j, p in enumerate(plans) if p is not None]
        chosen = [entries[j] for j in use]
        controls = {"baseline": base, "m16_coarse": apply(base, spans, entries, predicted, strength=STRENGTH, band=COARSE)}
        for name in ("context", "trajectory", "average", "centered"):
            source = "trajectory" if name == "centered" else name
            params = [plans[j][source] for j in use]
            controls[name] = apply(base, spans, chosen, params, strength=STRENGTH, preserve_center=name == "centered")
        verify_controls(controls)
        return controls, subharm
