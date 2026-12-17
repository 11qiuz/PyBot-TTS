"""Keep Mandarin releases intact while allowing two paths through each rime.

The first dynamic program chooses a full onset and vowel attack, then either
stays on that recording or moves inside the same rime. A join between words
can therefore retain the release AND the approach to it in one continuous
TRAIN recording. Marks and source indices refer only to control frames.
"""

from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d as gf
from scipy.spatial.distance import cdist

from ..zh_p9_trajectory import (
    Utterance,
    decode,
    Settings,
    _ON_GROUP,
    _F_END,
    _split_phone,
    _syllable,
    _silence,
    _fade,
    _blend,
)
from ..zh_p9_trajectory_index import unpack
from ..zh_p9_trajectory_match import DB
from ..zh_p9_trajectory_quality import bridge_vowels
from .features import groups, kind
from .predictors import uninterrupted


@dataclass(frozen=True)
class Selection:
    beam: int = 46
    tone: float = 0.85
    duration: float = 0.91
    onset_scale: float = 0.89
    level: float = 0.39
    pitch: float = 0.77
    coupler: float = 1.14
    guard: float = 0.85
    contiguous: float = 1.25
    neighbor: float = 3.12
    seam: float = 2.42
    blend: float = 0.65
    native: float = 0.65
    lanczos: float = 0.93
    texture: float = 0.29


@dataclass
class Match:
    head: int
    tail: int
    incoming: float
    outgoing: float
    cost: float
    kind: str


@dataclass
class Pool:
    ids: np.ndarray
    cost: np.ndarray


class RimePath:
    def __init__(self, v):
        self.v = v
        self.t = t = v.tokens
        self.p = v.penalties
        self.end = t["last"] | (t["pause"] >= 35)
        self.start = t["initial"] | (t["prev_pause"] >= 35)
        self.inc = t["split"].astype(float)
        self.dur = (t["end"] - t["start"]).astype(float)
        self.len = self.dur - self.inc
        self.left = np.r_[False, uninterrupted(t)]
        self.right = np.r_[uninterrupted(t), False]
        self.group = np.array([_ON_GROUP.get(k, 5) for k in t["onset"]])
        self.family = np.array([_F_END.get(k, k) for k in t["final"]])
        self.final = defaultdict(list)
        for (_, r), ids in v.lookup.items():
            self.final[r].extend(ids)
        self.final = {r: np.sort(np.asarray(ids, np.int32)) for r, ids in self.final.items()}

    def single(self, w, ids, p, att):
        t = self.t[ids]
        target = np.clip(w["duration_ms"] / 5, 14, 88)
        onset = w["onset_ms"] / 5 if w["onset"] else 0.0
        actual = self.dur[ids]
        # Favor the natural contour near the edge that will be retained.
        part = slice(0, 2) if att else slice(1, 3)
        st = np.asarray(w["f0_3pt_st"])
        cost = p.tone * ((t["tone"] != w["tone"]) * 1.65 + ((t["tone"] == 5) != (w["tone"] == 5)) * 0.6)
        cost += 0.32 * np.abs(t["pitch"][:, part] - st[part]).mean(1)
        cost += 0.27 * (t["hanzi"] != w["hanzi"]) + 0.52 * (t["onset"] != w["onset"])
        cost += 0.19 * np.abs(t["db"] + 21.5 - w["gain_db"])
        cost += 0.11 * np.abs(t["gain"] - w["gain_db"])
        cost += 1.4 * np.abs(np.log(actual / target))
        cost += 1.55 * np.abs(np.log(np.maximum(5.0, self.len[ids]) / max(8.0, target - onset)))
        cost += 0.066 * np.abs(self.inc[ids] - onset)
        cost += 2.5 * np.maximum(0.0, 0.56 - t["voiced"])
        cost += 1.38 * t["penalty"] + 1.18 * self.p[ids]
        cost += 0.36 * np.abs(np.minimum(3, t["break"]).astype(float) - min(3, w["prosodic_break"]))
        cost += 0.63 * (self.start[ids] != w["_first"]) + 0.93 * (self.end[ids] != w["_last"])
        return cost

    def view(self, ids, fractions):
        q = self.t[ids]
        s = q["start"] + q["split"]
        r = q["end"]
        k = s[:, None] + np.rint((r - s - 1)[:, None] * fractions).astype(int)
        sample = (k[:, :, None] + np.array([-3, -2, -1, 0, 1, 2, 3])).clip(
            s[:, None, None], r[:, None, None] - 1
        )
        z = unpack(self.v.frames[sample.ravel()]).reshape((*sample.shape, -1))
        w = np.array([0.05, 0.12, 0.2, 0.26, 0.2, 0.12, 0.05])
        pitch = z[:, :, :, 0]
        v = pitch > 60
        st = 12.0 * np.log2(np.maximum(pitch, 52.0) / q["register"][:, None, None])
        occ = (v * w).sum(2)
        ht = (v * st * w).sum(2) / np.maximum(occ, 0.012)
        features = np.concatenate(
            [
                z[:, :, :, 9:37] * np.r_[np.full(12, 0.093), np.full(16, 0.059)],
                z[:, :, :, 1:2] * 0.17,
                np.where(v, st, ht[:, :, None])[:, :, :, None] * 0.19,
                z[:, :, :, 2:5] * 0.86,
                v[:, :, :, None] * 2.6,
            ],
            axis=3,
        )
        value = np.einsum("idjk,j->idk", features, w)
        slope = np.einsum("idjk,j->idk", features, [-0.11, -0.2, -0.19, 0.0, 0.19, 0.2, 0.11])
        # Favor material that has enough room and a stable vowel.
        risk = 1.95 * (1.0 - occ) + 0.54 * np.linalg.norm(slope[:, :, :28], axis=2)
        risk += 0.85 * np.maximum(0.0, 1.0 - (r - s)[:, None] / 12.0)
        risk += 0.12 * np.maximum(-28.0 - np.einsum("idj,j->id", z[:, :, :, 1], w), 0.0)
        return np.concatenate([value, 0.90 * slope], 2), risk

    def middle(self, head, tail, w, p):
        a, b = head.ids, tail.ids
        xa = xb = 0.52 + np.array([-0.235, -0.122, 0.0, 0.122, 0.235])
        same = a[:, None] == b[None, :]
        left, lbad = self.view(a, xa)
        right, rbad = self.view(b, xb)
        f = len(xa)
        c = cdist(left.reshape(len(a) * f, -1), right.reshape(len(b) * f, -1)).reshape(len(a), f, len(b), f)
        n1 = self.len[a, None, None, None] * xa[None, :, None, None]
        n2 = self.len[b][None, None, :, None] * (1.0 - xb[None, None, None, :])
        expect = max(9.0, (w["duration_ms"] - w["onset_ms"]) / 5.0)
        off = 1.12 * np.abs(np.log((n1 + n2) / expect))
        # In the same rime, an exact common token allows no cut.
        fcost = (
            c
            + p.guard * (lbad[:, :, None, None] + rbad[None, None, :, :]) * 0.52
            + 3.2 * np.abs(xa[:, None] - xb)[None, :, None, :]
            + 0.9 * np.abs(xa[None, :, None, None] - 0.5)
        )
        val = (p.coupler * fcost + off * 0.78).transpose(0, 2, 1, 3).reshape(len(a), len(b), -1)
        best = val.argmin(2)
        cost = val.min(2)
        if "onset_from" in w:
            cost[~same] = np.inf
        cost[same] = -p.contiguous
        return cost, xa[best // f], xb[best % f]

    def candidates(self, group, p):
        t = self.t
        heads = []
        tails = []
        for i, w in enumerate(group):
            a = group[i - 1] if i else None
            b = group[i + 1] if i + 1 < len(group) else None
            w["_first"] = a is None
            w["_last"] = b is None
            ids = self.v.lookup.get((w["onset"], w["final"]))
            if ids is None:
                ids = _split_phone(self.v, w)
            head = 0.66 * self.single(w, ids, p, True)
            if a:
                off = self.left[ids]
                head += 0.18 * (t["prev_final"][ids] != a["final"]) + 0.45 * ~off
                same = (t["prev_final"][ids] == a["final"]) & off
                priority = 1.0 * same + 0.6 * same * (t["onset"][np.maximum(ids - 1, 0)] == a["onset"])
            else:
                head += 1.8 * ~self.start[ids]
                priority = 0.35 * self.start[ids]
            if b:
                priority += 0.8 * (t["next_onset"][ids] == b["onset"]) * self.right[ids]
                priority += (
                    0.7 * (t["final"][np.minimum(ids + 1, len(t) - 1)] == b["final"]) * self.right[ids]
                )
            else:
                priority += 0.72 * self.end[ids]
            ranking = np.argsort(head - priority, kind="stable")[: p.beam]
            ids = ids[ranking]
            heads.append(Pool(ids, head[ranking]))
            finals = self.final[w["final"]]
            tail = 0.44 * self.single(w, finals, p, False)
            if b:
                r = np.minimum(finals + 1, len(t) - 1)
                off = self.right[finals]
                group_ok = self.group[r] == _ON_GROUP.get(b["onset"], 5)
                same = (t["onset"][r] == b["onset"]) & off
                pair = same & (t["final"][r] == b["final"])
                next_voice = kind(b["onset"]) == 1
                tail += 0.24 * ~off
                bias = 0.45 * off * group_ok + 1.1 * same + (3.8 if next_voice else 2.6) * pair
            else:
                tail += 1.8 * ~self.end[finals] + 0.24 * (t["punct"][finals] != w["punct_after"])
                bias = 0.31 * self.end[finals]
            keep = np.argsort(tail - bias, kind="stable")[: p.beam]
            chosen = finals[keep]
            add = ids[~np.isin(ids, chosen)]
            choice = np.concatenate((chosen, add))
            tails.append(Pool(choice, tail[np.searchsorted(finals, choice)]))
        return heads, tails

    def edge(self, a, b, first, next_, p):
        t = self.t
        i = a.ids
        j = b.ids
        x, y = t["right"][i], t["left"][j]
        after = np.minimum(i + 1, len(t) - 1)
        before = np.maximum(j - 1, 0)
        real = (i[:, None] + 1 == j[None, :]) & self.right[i, None]
        if "onset_from" in next_:
            real[:] = False
        level = np.abs(x[:, 2:3] - y[None, :, 2])
        color = cdist(x[:, 3:], y[:, 3:]) / 14.0
        voice = np.abs(x[:, 1:2] - y[None, :, 1])
        across = np.minimum(x[:, 1:2], y[None, :, 1])
        low = (x[:, 2:3] < -32.0) & (y[None, :, 2] < -32.0)
        tag = kind(next_["onset"])
        active = tag == 1
        onset = _ON_GROUP.get(next_["onset"], 5)
        coda = _F_END.get(first["final"], first["final"])
        match_left = (t["onset"][after] == next_["onset"]) & self.right[i]
        match_right = (t["final"][before] == first["final"]) & self.left[j]
        quality = 0.66 * (color + 0.074 * level + 2.2 * voice)
        # Lower risk at a stop closure or during sustained noise.
        quality *= 1.0 - 0.67 * low
        quality += 0.68 * (self.group[after] != onset)[:, None]
        quality += 0.56 * (self.family[before] != coda)[None, :]
        bad_left = (~match_left).astype(float)
        bad_right = (~match_right).astype(float)
        quality += (0.65 if active else 0.29) * (bad_left[:, None] + bad_right[None, :])
        quality += 0.54 * (~self.right[i])[:, None] + 0.55 * (~self.left[j])[None, :]
        quality += (1.35 if active else 0.37) + across * 0.65
        cost = np.where(real, -p.neighbor, p.seam * quality)
        return cost

    def route(self, group, p):
        A, B = self.candidates(group, p)
        states = A[0].cost
        trace = []
        for i, (head, tail, w) in enumerate(zip(A, B, group)):
            if i:
                jump = self.edge(B[i - 1], head, group[i - 1], w, p)
                chain = states[:, None] + jump
                h = chain.argmin(0)
                states = chain[h, np.arange(len(h))] + head.cost
            else:
                h = None
            d, a, b = self.middle(head, tail, w, p)
            chain = states[:, None] + d
            k = chain.argmin(0)
            states = chain[k, np.arange(len(k))] + tail.cost
            # Keep only the winning head and diagonal cost per possible tail.
            cols = np.arange(len(k))
            trace.append((h, k, d[k, cols], a[k, cols], b[k, cols]))
        j = states.argmin()
        path = []
        next_id = None
        for i in reversed(range(len(group))):
            h, k, d, a, b = trace[i]
            head_index = k[j]
            left = A[i].ids[head_index]
            right = B[i].ids[j]
            tag = (
                "end"
                if next_id is None
                else (
                    "cont"
                    if next_id == right + 1 and self.right[right] and "onset_from" not in group[i + 1]
                    else "change"
                )
            )
            path.append(Match(int(left), int(right), float(a[j]), float(b[j]), float(d[j]), tag))
            j = h[head_index] if i else 0
            next_id = left
        return path[::-1]


def stretch(x, at):
    loc = at.clip(0, len(x) - 1)
    j = loc.astype(int)
    d = loc - j
    z = x[j] + (x[(j + 1).clip(max=len(x) - 1)] - x[j]) * d[:, None]
    z[:, 0] = x[loc.round().astype(int), 0]
    return z


def prepare(v, ix, u, p):
    token = v.tokens[ix]
    x = v.read(ix).astype(float)
    f = x[:, 0]
    voiced = f > 60
    f[voiced] = 238.0 * np.exp2(np.clip(np.log2(f[voiced] / token["register"]), -0.96, 0.97))
    gain = p.level * np.clip(u["gain_db"] - token["db"] - 21.5, -7.0, 7.0)
    x[:, 1] += gain
    x[:, 8] += gain * DB * 16.0
    return x


def point(x, j, weight=1.0):
    """Keep the release and voicing decision at the nearest valid frame.
    Interpolate smoother control components using a finite-window sinc.
    """
    if not len(j):
        return np.zeros((0, x.shape[1]))
    if not len(x):
        raise ValueError("missing source")
    if len(j) == len(x) and np.max(abs(j - np.arange(len(x)))) < 0.0001:
        return x.copy()
    pos = j.clip(0.0, len(x) - 1)
    n = pos.round().astype(int)
    z = stretch(x, pos)
    if weight <= 0.0 or len(x) < 5:
        return z
    center = pos.astype(int)
    indices = center[:, None] + np.arange(-4, 6)[None, :]
    distance = indices - pos[:, None]
    loc = indices.clip(0, len(x) - 1)
    kernel = np.sinc(distance) * np.sinc(distance / 5.0)
    # Keep shape detail away from the edges of a release. Do not create
    # extra spectral peaks between a closure and a bright plosive.
    kernel /= kernel.sum(1, keepdims=True)
    sinc = np.einsum("ik,ikj->ij", kernel, x[loc])
    q = gf(x[:, 1], 0.73)
    activity = np.exp(-0.007 * (q[np.minimum(n + 1, len(x) - 1)] - q[np.maximum(n - 1, 0)]) ** 2)
    same = (x[n, 0] > 60) == (x[center, 0] > 60)
    k = weight * activity * np.where(same, 1.0, 0.3)
    z[:, 1:] += k[:, None] * (sinc[:, 1:] - z[:, 1:])
    z[:, 2:8] = z[:, 2:8].clip(0.004, 1.0)
    return z


def retime(x, n, p):
    if n == len(x):
        return x.copy()
    return point(x, np.linspace(0.0, len(x) - 1, n), p.lanczos)


def rime(v, w, s, p, rate):
    A, B = v.tokens[s.head], v.tokens[s.tail]
    x = prepare(v, s.head, w, p)
    cut = int(A["split"])
    left = x[cut:]
    split = x[:cut]
    same = s.head == s.tail
    right = left if same else prepare(v, s.tail, w, p)[int(B["split"]) :]
    i = j = (len(left) - 1) * 0.5
    if not same:
        i = s.incoming * (len(left) - 1)
        j = s.outgoing * (len(right) - 1)
    native = i + len(right) - j
    stim = max(7.0, (w["duration_ms"] - w["onset_ms"]) / 5.0)
    desired_onset = w["onset_ms"] / 5.0 if w["onset"] else 0.0
    duration = p.duration
    fac = 1.0 / rate
    final = max(7, int(round(native * (stim / max(1.0, native)) ** duration * fac)))
    onset = max(1, int(round((cut + p.onset_scale * duration * (desired_onset - cut)) * fac))) if cut else 0
    if same:
        y = retime(left, final, p)
        cut = None
    else:
        # Preserve both articulatory endpoints. In the center, only fade
        # on the selected common rime, never across the following release.
        loc = np.linspace(0, native - 1, final)
        if p.native > 0.0:
            past = i / max(1.0, native - 1) * (final - 1)
            lag = np.arange(final) - past
            drift = p.native * np.exp(-0.5 * (lag / 4.0) ** 2)
            loc += drift * (lag + i - loc)
            loc = np.maximum.accumulate(loc)
        rel = loc - i
        prev = point(left, loc, p.lanczos)
        nxt = point(right, rel + j, p.lanczos)
        span = max(0.66, min(i, j, len(left) - i, len(right) - j, 6.0 * p.blend))
        wgt = np.clip(0.5 + rel / (2.0 * span), 0.0, 1.0)
        mix = 0.5 - 0.5 * np.cos(wgt * np.pi)
        y = prev + mix[:, None] * (nxt - prev)
        both = (prev[:, 0] > 60) & (nxt[:, 0] > 60)
        y[~both, 0] = np.where(mix < 0.5, prev[:, 0], nxt[:, 0])[~both]
        if p.texture:
            weight = 4.0 * mix * (1.0 - mix)
            da = prev[:, 8:] - gf(prev[:, 8:], 1.5, axis=0)
            db = nxt[:, 8:] - gf(nxt[:, 8:], 1.5, axis=0)
            y[:, 8:] += p.texture * weight[:, None] * ((1 - mix)[:, None] * da + mix[:, None] * db)
        cut = int(abs(rel).argmin())
    z = np.vstack([retime(split, onset, p), y])
    k = z[:, 0] > 60.0
    # The independent phrase pass will overwrite the broad pitch contour.
    # Retain local curvature while constructing a safe lexical fallback.
    frac = (np.arange(len(z)) - onset + 0.5) / final
    pitch = np.interp(frac, [0.2, 0.5, 0.8], w["f0_3pt_st"])
    z[k, 0] = 238.0 * np.exp2(
        (p.pitch * pitch[k] + (1.0 - p.pitch) * 12.0 * np.log2(z[k, 0] / 238.0)) / 12.0
    )
    return z, onset, (None if cut is None else cut + onset)


def smooth_join(a, b, o):
    if o in ("", "m", "n", "l", "r"):
        _blend(a, b)
        return
    n = min(5, len(b) // 2, len(a) // 2)
    if not n:
        return
    # Keep closures, high-frequency bursts, aspiration, and their relative timing.
    if max(a[-1, 1], b[0, 1]) < -35.0 or min(a[-1, 1], b[0, 1]) < -41.0:
        return
    if a[-1, 0] > 60 and b[0, 0] > 60:
        _blend(a, b)
        return
    if a[-1, 0] < 60 and b[0, 0] < 60:
        _blend(a, b)
        return


def articulate(g, units, rate=1.0, p=Selection()):
    v = g.v
    parts = [_silence(9)]
    frames = 9
    ids = []
    spans = []
    matches = []
    marks = []
    for group in groups(units):
        route = g.route(group, p)
        for j, (w, s) in enumerate(zip(group, route)):
            if "onset_from" in w:
                x, k = _syllable(v, s.head, w, Settings(rate=rate, duration_mix=p.duration))
                mark = None
            else:
                x, k, mark = rime(v, w, s, p, rate)
            if not j:
                _fade(x, True)
            elif route[j - 1].kind == "change":
                smooth_join(parts[-1], x, w["onset"])
            if j + 1 == len(group):
                _fade(x, False)
            parts.append(x)
            ids.append(s.head)
            spans.append((frames, frames + k, frames + len(x)))
            matches.append(s)
            marks.append(None if mark is None else frames + mark)
            frames += len(x)
        pause = 10 if group[-1] is units[-1] else max(1, round(group[-1]["pause_after_ms"] / 5.0 / rate))
        parts.append(_silence(pause))
        frames += pause
    c = decode(np.concatenate(parts))
    bridge_vowels(c, spans)
    for w, join, mark in zip(units, matches, marks, strict=True):
        w["join"] = join
        w["cut_frame"] = mark
    return Utterance(units, np.asarray(ids), spans, c)
