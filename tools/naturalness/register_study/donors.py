"""Paired counterfactual male rime dictionaries. Selection keys are identical in both arms."""

from __future__ import annotations

from collections import defaultdict
from copy import copy
from hashlib import sha256

import numpy as np
from scipy.spatial import cKDTree

from ..c0_dynamics.control import DB
from ..c0_dynamics.corpus import BANK
from ..zh_p9_trajectory_index import unpack


def positions(voice):
    """Each entry contains all rime positions with a reliable three-frame frequency run."""
    groups = defaultdict(list)
    for index, item in enumerate(voice.tokens):
        begin = int(item["start"]) + int(item["split"])
        end = int(item["end"])
        if end - begin < 3:
            continue
        a = voice.frames[begin:end]
        f = a["pitch"].astype(float)
        level = a["level"].astype(float)
        ok = (f > 60) & (level > -44)
        for register, lo, hi in ((0, 75, 112), (1, 130, 165)):
            hit = ok & (f >= lo) & (f < hi)
            i = np.flatnonzero(hit[:-2] & hit[1:-1] & hit[2:]) + 1
            if not len(i):
                continue
            key = (str(item["final"]), int(item["uid"]) // 10000, int(item["tone"]), register)
            groups[key].append(
                np.column_stack(
                    [begin + i, i / (end - begin - 1), level[i], f[i], np.full(len(i), index)]
                )
            )
    return {k: np.concatenate(v) for k, v in groups.items()}


def pair(voice):
    groups = positions(voice)
    by = defaultdict(list)
    for (rime, sp, tone, band), low in sorted(groups.items()):
        if band != 0 or (rime, sp, tone, 1) not in groups:
            continue
        normal = groups[rime, sp, tone, 1]

        def coords(a):
            return a[:, 1:3] / np.array([0.10, 2.5])

        tree = cKDTree(coords(normal))
        dist, ix = tree.query(coords(low), k=12, distance_upper_bound=1.0)
        i, j = np.nonzero(np.isfinite(dist))
        order = np.argsort(dist[i, j], kind="stable")
        used = set()
        matched = set()
        for k in order:
            left = i[k]
            h = ix[left, j[k]]
            if left in used or h in matched or low[left, 4] == normal[h, 4]:
                continue
            used.add(left)
            matched.add(h)
            by[rime].append(np.stack([low[left], normal[h]]))
    return {name: np.stack(vals) for name, vals in by.items() if len(vals) >= 4}


def audit(voice, matched):
    all_pairs = []
    finals = {}
    for name, p in sorted(matched.items()):
        ix = p[:, :, 4].astype(int)
        tok = voice.tokens[ix]
        loc = p[:, :, 0].astype(int)
        if not (
            np.all(tok["final"] == name)
            and np.all(tok["uid"][:, 0] // 10000 == tok["uid"][:, 1] // 10000)
            and np.all(tok["tone"][:, 0] == tok["tone"][:, 1])
            and np.all(ix[:, 0] != ix[:, 1])
            and np.all(loc >= tok["start"] + tok["split"])
            and np.all(loc < tok["end"])
            and np.array_equal(p[:, :, 3], voice.frames["pitch"][loc])
            and np.all((p[:, 0, 3] >= 75) & (p[:, 0, 3] < 112))
            and np.all((p[:, 1, 3] >= 130) & (p[:, 1, 3] < 165))
            and np.max(abs(p[:, 0, 1] - p[:, 1, 1])) <= 0.1000001
            and np.max(abs(p[:, 0, 2] - p[:, 1, 2])) <= 2.500001
        ):
            raise ValueError("Unmatched rime donors")
        finals[name] = len(p)
        all_pairs.append(p)
    a = np.concatenate(all_pairs)
    if len(np.unique(a[:, :, 0])) != 2 * len(a):
        raise ValueError("Reused donor frame")
    return dict(
        count=len(a),
        finals=finals,
        pool_size=len(finals),
        low_hz=float(np.median(a[:, 0, 3])),
        mid_hz=float(np.median(a[:, 1, 3])),
        level_abs=float(np.mean(abs(a[:, 0, 2] - a[:, 1, 2]))),
        time_abs=float(np.mean(abs(a[:, 0, 1] - a[:, 1, 1]))),
        ids=sha256(a.astype("<f8").tobytes()).hexdigest(),
    )


def pools(bridge):
    from exp21_bridge import FREQ, BAND, interp, shape, _FORM_W, mel_dct_to_log_env

    voice = bridge.male_src.voice
    pairs = pair(voice)
    info = audit(voice, pairs)
    out = [dict(bridge.rime_pools), dict(bridge.rime_pools)]
    for rime, p in sorted(pairs.items()):
        if rime not in out[0]:
            raise ValueError("Different rime inventory")
        side = []
        for col in (0, 1):
            x = unpack(voice.frames[p[:, col, 0].astype(int)]).astype(float)
            sp = voice.tokens["uid"][p[:, col, 4].astype(int)] // 10000
            env = shape(mel_dct_to_log_env(x[:, 8:]))
            for s in np.unique(sp):
                if int(s) in bridge.male_src.sp_shift:
                    env[sp == s] += bridge.male_src.sp_shift[int(s)][None, :]
            side.append((env.astype(np.float32), x[:, 2:8].astype(np.float32)))
        center = 0.5 * (side[0][0] + side[1][0])
        key = shape(interp(center, FREQ, BAND))
        key = np.column_stack([key * _FORM_W[None, :], 1.35 * p[:, :, 1].mean(1)]).astype(
            np.float32
        )
        energy = np.einsum("ij,ij->i", key, key).astype(np.float32)
        for col in (0, 1):
            out[col][rime] = (key, energy, *side[col])
    return out, info


def marker(c):
    """Relative envelope around 100 Hz. No assertion that this measures pitch."""
    hz = np.fft.rfftfreq(1024, 1 / 24000)
    voiced = np.flatnonzero(c.voiced)
    x = c.log_env[voiced] / DB
    level = x[:, (hz >= 75) & (hz <= 150)].mean(1) - x[:, (hz >= 350) & (hz <= 1250)].mean(1)
    return float(np.mean(level))


class Swap:
    """Private copy of the bridge. No patch of class methods or shared project code."""

    def __init__(self, original, table, matched):
        self._bridge = copy(original)
        self._bridge.rime_pools = table
        self._paired = {id(table[s]) for s in matched}
        self.visits = 0
        self.changed = 0
        self.stage = {}
        self.queries = sha256()
        match = self._bridge._match_pool

        def trace(env, loc, pool, **kw):
            if not kw.get("is_uv", False):
                self.visits += len(env)
                for x in (env, loc, pool[0], pool[1]):
                    self.queries.update(np.ascontiguousarray(x).tobytes())
                if id(pool) in self._paired:
                    self.changed += len(env)
            return match(env, loc, pool, **kw)

        self._bridge._match_pool = trace

    def bridge(self, u, **kw):
        out = self._bridge.bridge(u, **kw)
        self.stage = dict(
            before=marker(u.control),
            after=marker(out.control),
            support=float(self.changed / max(self.visits, 1)),
        )
        return out


def voice_bank():
    from ..zh_p9_trajectory_index import Voice

    return Voice(BANK / "male")
