"""Mandarin phrase and tonal gesture planning from the TRAIN control tables.

The flow and articulation algorithms come from the project's trajectory
experiments 17 and 18. This runtime subset has no imports from sample
scripts, evaluation, file writers or speaker enrollment.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter1d as gf, median_filter, minimum_filter1d, maximum_filter1d

from tools.naturalness.zh_p9_clone import accents
from tools.naturalness.zh_p9_clone.articulation import RimePath, Selection, Pool, rime, smooth_join
from tools.naturalness.zh_p9_clone.features import groups, kind
from tools.naturalness.zh_p9_clone.phrasing import _set_tone
from tools.naturalness.zh_p9_clone.predictors import (
    Predictors,
    VOICING,
    N_ON,
    RIME,
    ONSET,
    LEVEL,
    uninterrupted,
)
from tools.naturalness.zh_p9_trajectory import (
    Utterance,
    Settings,
    _ON_GROUP,
    _split_phone,
    _syllable,
    _silence,
    decode,
)
from tools.naturalness.zh_p9_trajectory_match import DB, rms_db
from tools.naturalness.zh_p9_trajectory_quality import bridge_vowels


@dataclass(frozen=True)
class Config:
    """Fixed planning parameters for the native narrator."""

    jump: float = 2.01
    join: float = 1.03
    anchor: float = 0.14
    penalty: float = 0.0
    release: float = 0.27
    reg: float = 0.87
    emphasis: float = 0.66
    span: float = 1.0
    tone: float = 1.0
    voicing: float = 0.88
    energy: float = 0.37
    shifts: float = 0.59
    beam: int = 128
    dynamic: float = 0.78
    level: float = 0.92
    aperture: float = 0.87
    length: float = 0.62


class Events:
    def __init__(self, p):
        self.p = p
        a = self.a = p.arcs
        v = self.v = p.voice
        t = v.tokens
        self.x = a.features
        self.choices = {k: np.flatnonzero(t["tone"] == k) for k in range(1, 6)}
        j = t["start"] + t["split"]
        r = t["end"]
        off = np.arange(24) / 23.0
        sel = j[:, None] + np.rint((r - j - 1)[:, None] * off[None, :]).astype("i")
        obs = v.frames[sel.ravel()].reshape(len(t), -1)
        f = obs["pitch"].astype(float)
        db = obs["level"].astype(float)
        usable = (f > 60.0) & (db > -43.0)
        self.reg = a.ratio
        self.rel = usable.mean(1)
        self.voice = usable[:, 3:16].mean(1)
        self.last = usable[:, -6:].mean(1)
        self.f0 = a.F
        self.link = np.r_[uninterrupted(t), False]
        self.bad = (
            np.maximum(0.26 - self.rel, 0) * 16.0
            + t["penalty"] * 0.28
            + 0.66 * np.maximum(abs(a.F).max(1) - 10.0, 0.0)
        )

    def unary(self, g, X, Y, i, ids, want, c):
        a = self.a
        h = self.x
        t = a.t
        y = Y[i]
        v = y[VOICING][N_ON:]
        weak = np.clip(1.0 - v[3:16].mean(), 0.0, 0.76)
        weak_tail = np.clip(1.0 - v[-6:].mean(), 0.0, 0.95)
        start = X.start[i]
        end = X.end[i]
        exact = t["hanzi"][ids] == X.hanzi[i]
        dist = (
            0.75 * (h.kind[ids] != X.kind[i])
            + 0.80 * (h.after_v[ids] != X.after_v[i])
            + 0.29 * (h.o_grp[ids] != X.o_grp[i])
        )
        dist += (
            0.31 * (h.onset[ids] != X.onset[i])
            + 0.46 * (h.final[ids] != X.final[i])
            + 0.40 * (h.end_group[ids] != X.end_group[i])
        )
        dist += 0.33 * (h.weak[ids] != X.weak[i]) - 0.87 * exact
        dist += 1.29 * (h.start[ids] != start) + 2.3 * (h.end[ids] != end)
        dist += 1.10 * (h.prev[ids] != X.prev[i]) + 1.08 * (h.next[ids] != X.next[i])
        dist += 0.32 * (h.x0[ids] != X.x0[i]) + 0.27 * (h.x4[ids] != X.x4[i])
        dist += 0.59 * abs(h.bg[ids] - X.bg[i]) + 0.45 * abs(h.before_brk[ids] - X.before_brk[i])
        dist += 0.14 * (h.foot[ids] != X.foot[i]) + 0.23 * (h.head[ids] != X.head[i])
        dist += 0.77 * abs(h.phase[ids] - X.phase[i]) + 0.35 * abs(np.log(h.num[ids] / X.num[i]))
        if end:
            dist += 0.94 * (h.punct[ids] != X.punct[i]) + 0.62 * (h.clause[ids] != X.clause[i])
        dist += self.bad[ids] + c.penalty * a.bad[ids]
        # Represent a likely loss of periodicity by selecting a real low
        # voice event. Avoid isolated single-frame holes of unknown origin.
        goal = np.clip(weak * 1.35 - (0.12 if weak < 0.28 else 0.0), 0.0, 0.78)
        dist += c.release * (
            2.12 * abs((1.0 - self.voice[ids]) - goal) + 0.78 * abs((1.0 - self.last[ids]) - weak_tail)
        )
        energy = a.r[ids, LEVEL]
        dur = a.r[ids, RIME]
        base = a.r[ids, :16]
        st = base.mean(1)
        shift = want.reg[i]
        cost = 0.18 * (abs(st - shift * 0.39) - 1.0).clip(0.0)
        cost += 0.31 * abs(base - st[:, None]).mean(1)
        cost += 0.29 * abs(energy - 0.68 * want.prom[i]) + 0.90 * abs(dur)
        dist += c.anchor * cost
        return dist

    def edges(self, i, A, B, X, Y, w, c):
        a = self.a
        con = ((A[:, None] + 1) == B[None, :]) & self.link[A, None]
        left = a.F[A, -2:].mean(1) + self.reg[A] * c.reg
        right = a.F[B, :2].mean(1) + self.reg[B] * c.reg
        shift = Y[i + 1, :2].mean() - Y[i, -2:].mean()
        open0 = X.kind[i + 1] == 1
        gain = a.r[A, LEVEL][:, None] - a.r[B, LEVEL]
        dur = a.r[A, RIME][:, None] - a.r[B, RIME]
        pace = left[:, None] - right
        pos = pace + shift
        thresh = 1.32 if open0 else 3.4
        charge = (
            0.21 * np.maximum(0.0, abs(pos) - thresh)
            + 0.042 * np.maximum(0.0, abs(pos) - 2.0 * thresh) ** 2
        )
        if open0:
            # Consecutive voiced syllables share a register in the absence of a stop.
            charge += 0.44 * np.maximum(0.0, abs(pace) - 2.10)
        charge += 0.052 * np.maximum(0.0, abs(gain) - 2.0) + 0.37 * abs(dur)
        charge += (
            0.13 * abs((self.reg[A, None] - self.reg[B]))
            + 0.25 * (self.x.next[A, None] != X.tone[i + 1])
            + 0.23 * (self.x.prev[B] != X.tone[i])
        )
        return np.where(con, -c.jump, c.join * charge)

    def choose(self, g, c):
        n = len(g)
        a = self.a
        X = Predictors.phrase(g)
        Y = a.model.apply(X)
        want = a.prior(g, X, self.p.contour)
        pool = []
        for i in range(n):
            ids = self.choices[X.tone[i]]
            z = self.unary(g, X, Y, i, ids, want, c)
            order = np.argsort(z, kind="stable")[: c.beam]
            pool.append((ids[order], z[order]))
        # Connect tone-compatible candidates across the full phrase.
        scores = pool[0][1]
        trace = []
        for i in range(n - 1):
            A = pool[i][0]
            B, rank = pool[i + 1]
            trans = self.edges(i, A, B, X, Y, want, c)
            table = trans + scores[:, None]
            best = table.argmin(0)
            scores = rank + table[best, np.arange(len(best))]
            trace.append(best)
        path = [scores.argmin()]
        for h in reversed(trace):
            path.append(h[path[-1]])
        ids = np.array([k[0][z] for k, z in zip(pool, reversed(path))])
        return X, Y, want, ids

    def offsets(self, ids, Y, X, want, c):
        n = len(ids)
        f = self.f0[ids] + self.reg[ids, None] * c.reg
        target = Y[:, :16].mean(1) + want.reg * 0.37
        d = f.mean(1) - target
        err0 = (d * 0.20).clip(-1.8, 1.8)
        mat = np.eye(n)
        rhs = -err0
        for i in range(n - 1):
            if ids[i] + 1 == ids[i + 1] and self.link[ids[i]]:
                weight = 7.0
                adj = 0.0
            else:
                open0 = X.kind[i + 1] == 1
                weight = 1.42 if open0 else 0.14
                natural = f[i + 1, 0] - f[i, -1]
                shift = Y[i + 1, 0] - Y[i, 15]
                adj = natural - shift * (0.29 if open0 else 1.0)
                adj = np.clip(adj, -4.8, 4.8)
            mat[i, i] += weight
            mat[i + 1, i + 1] += weight
            mat[i, i + 1] -= weight
            mat[i + 1, i] -= weight
            rhs[i] += adj * weight
            rhs[i + 1] -= adj * weight
        return np.linalg.solve(mat, rhs).clip(-3.0, 3.0) * c.shifts


def grid(m, u, i, c):
    x = u.control
    w = u.units[i]
    k = w["motion"]
    row = m.v.tokens[k]
    z = m.v.read(k).astype(float)
    f = z[:, 0]
    d = z[:, 1]
    s = int(row["split"])
    begin, q, r = u.spans[i]
    h = q - begin
    d0 = rms_db(x.log_env[begin:r])
    # Match the audible part of the source, then parameterize the residual
    # warp using the vowel's cumulative energy rather than phoneme length only.
    a = np.arange(r - begin)

    def profile(y):
        e = max(-39.0, np.percentile(y, 76))
        p = 0.32 + 0.68 * np.exp(np.clip((y - e) * 0.104, -2.55, 0.63))
        return (np.cumsum(p) - 0.5 * p) / p.sum()

    if h:
        t = np.maximum(0.0, s * (a[:h] + 0.5) / h - 0.5)
    else:
        t = []
    b = len(z) - s
    ca = profile(d[s:])
    cb = profile(d0[h:])
    expanded = np.interp(cb, ca, np.arange(b))
    linear = np.clip((np.arange(len(cb)) + 0.5) * b / len(cb) - 0.5, 0.0, b - 1)
    at = np.r_[t, s + linear + c.aperture * (expanded - linear)]
    iv = np.flatnonzero((f > 60) & (d > -43.0))
    if not len(iv):
        iv = np.flatnonzero(f > 60.0)
    if not len(iv):
        raise ValueError(k)
    st = 12.0 * np.log2(f[iv] / row["register"])
    stable = median_filter(st, size=3, mode="nearest")
    st = stable + (st - stable).clip(-1.5, 1.5)
    st = st.clip(-12.45, 11.55)
    val = np.interp(at, iv, st)
    # Reject short octave-tracking excursions while retaining genuine spans
    # on both sides of a nonperiodic interval.
    level = np.interp(at, np.arange(len(z)), d)
    vv = f[np.rint(at).astype(int)] > 60
    compare = (a - h + 0.5) / max(1, r - q)
    y = np.interp(compare, np.linspace(0.0, 1.0, 16), w["expect"][:16])
    pitch = y + c.tone * (val + w["adjust"] - y)
    return vv, level, pitch, compare


class DialoguePath(RimePath):
    """Protect post-pause sonorants/vowels and loud-start tokens without hurting obstruents."""

    def __init__(self, v):
        super().__init__(v)
        # First-frame level of every token in the bank (fast vectorized lookup)
        self.edge0_db = v.frames[self.t["start"]]["level"].astype(float)
        self.edge0_voiced = v.frames[self.t["start"]]["pitch"].astype(float) > 60.0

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
                # Group start (utterance start or post-pause >= 35 ms):
                # Sonorants (l, m, n, r) and zero-onset syllables carry heavy coarticulation
                # (e.g. nasal coda ong -> lou) and loud frame-0 energy when taken from mid-phrase.
                # Unvoiced obstruents starting quietly (<-38 dB) do NOT suffer this and should
                # keep contiguous pairs when genuine start tokens are scarce.
                sonorant = w["onset"] in ("", "l", "m", "n", "r")
                has_start = bool(self.start[ids].any())
                loud_nonstart = (~self.start[ids]) & (
                    (self.edge0_db[ids] > -35.0) | self.edge0_voiced[ids]
                )
                if sonorant and has_start:
                    head += 8.5 * (~self.start[ids])
                    head += 0.12 * np.maximum(0.0, self.edge0_db[ids] + 38.0)
                    priority = 1.6 * self.start[ids]
                else:
                    head += 1.8 * (~self.start[ids]) + (3.2 if has_start else 1.2) * loud_nonstart
                    head += 0.08 * np.maximum(0.0, self.edge0_db[ids] + 34.0)
                    priority = 0.45 * self.start[ids]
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
                tail += 2.2 * ~self.end[finals] + 0.24 * (t["punct"][finals] != w["punct_after"])
                bias = 0.45 * self.end[finals]
            keep = np.argsort(tail - bias, kind="stable")[: p.beam]
            chosen = finals[keep]
            add = ids[~np.isin(ids, chosen)]
            choice = np.concatenate((chosen, add))
            tails.append(Pool(choice, tail[np.searchsorted(finals, choice)]))
        return heads, tails


def _fade_gentle(x, begin):
    if begin:
        n = min(3 if x[0, 1] > -42.0 else 2, len(x) // 2)
    else:
        n = min(6, len(x) // 2)
    if not n:
        return
    edge = x[:n] if begin else x[-n:][::-1]
    change = np.minimum(0.0, -55.0 - edge[0, 1]) * (1.0 - np.arange(n) / n) ** 2
    edge[:, 1] += change
    edge[:, 8] += change * DB * 16.0


def articulate(g, units, rate=1.0, p=Selection()):
    v = g.v
    parts = [_silence(9)]
    frames = 9
    ids, spans, matches, marks = [], [], [], []
    for group in groups(units):
        route = g.route(group, p)
        for j, (w, s) in enumerate(zip(group, route)):
            if "onset_from" in w:
                x, k = _syllable(v, s.head, w, Settings(rate=rate, duration_mix=p.duration))
                mark = None
            else:
                x, k, mark = rime(v, w, s, p, rate)
            if not j:
                _fade_gentle(x, True)
            elif route[j - 1].kind == "change":
                smooth_join(parts[-1], x, w["onset"])
            if j + 1 == len(group):
                _fade_gentle(x, False)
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


# ---------------------------------------------------------------------------
# 2. General Mandarin Reading & Prosody Refinements
# ---------------------------------------------------------------------------

_POTENTIAL_COMPLEMENTS = set("开了完动到住起下过出上来去着见得懂清稳住")


def repair_words(words):
    """Conservative, general Mandarin lexical-tone & erhua refinements."""
    n = len(words)
    for i, w in enumerate(words):
        ch = w["hanzi"]
        prev_ch = words[i - 1]["hanzi"] if i > 0 and words[i - 1]["pause_after_ms"] < 35.0 else ""
        next_ch = words[i + 1]["hanzi"] if i + 1 < n and w["pause_after_ms"] < 35.0 else ""
        # '两个' -> ge5 (missed '两' in phrasing.py)
        if ch == "个" and prev_ch == "两" and next_ch not in ("性", "体", "头", "别", "子", "人"):
            _set_tone(w, 5)
            w["lexical_tone"] = 5
            w["is_func_word"] = True
        # Potential complement 'V + 不 + C' (抽不开, 打不开, 走不动, 看不见, 听不清)
        if ch == "不" and prev_ch and next_ch in _POTENTIAL_COMPLEMENTS:
            if prev_ch not in (
                "并",
                "决",
                "绝",
                "并",
                "从",
                "还",
                "也",
                "都",
                "就",
                "可",
                "能",
                "会",
                "要",
                "是",
                "对",
                "太",
                "真",
                "很",
                "更",
                "最",
                "实",
                "再",
            ):
                if words[i - 1]["prosodic_break"] == 0 and w["prosodic_break"] <= 1:
                    _set_tone(w, 5)
                    w["lexical_tone"] = 5
                    w["is_func_word"] = True
    return words


def plan(m: Events, text: str, opt: Config, *, words=None):
    """exp17 flow planning + general reading repairs + natural group-start prominence."""
    if words is None:
        words = m.p.phrasing.plan(text)
    repair_words(words)
    a = m.a
    for g in groups(words):
        X, Y, want, ids = m.choose(g, opt)
        adjust = m.offsets(ids, Y, X, want, opt)
        for i, (w, k) in enumerate(zip(g, ids)):
            w["motion"] = int(k)
            w["expect"] = y = Y[i]
            w["adjust"] = h = adjust[i] + m.reg[k] * opt.reg + 0.21 * want.reg[i]
            w["target_db"] = y[LEVEL] + opt.level * np.clip(a.r[k, LEVEL], -5.8, 5.8) + 0.27 * want.prom[i]
            w["gain_db"] = w["target_db"] + 21.5
            w["f0_3pt_st"] = (a.C[k] + h).clip(-11.0, 10.0).tolist()
            d = np.exp(y[RIME] + opt.length * np.clip(a.r[k, RIME], -0.51, 0.52))
            on = (
                np.expm1(y[ONSET] + opt.length * np.clip(a.r[k, ONSET], -0.27, 0.31))
                if w["onset"]
                else 0.0
            )
            w["onset_ms"] = np.clip(on, 0.0, 41.0) * 5.0
            w["duration_ms"] = w["onset_ms"] + np.clip(d, 8.0, 78.0) * 5.0
            # Reduced erhua suffix (er5): keep short glide instead of a full 180 ms syllable
            if w["hanzi"] == "儿" and w["tone"] == 5 and i > 0:
                w["duration_ms"] = min(w["duration_ms"], 85.0)
                w["target_db"] -= 1.8
                w["gain_db"] = w["target_db"] + 21.5
        accents.apply(g, opt.emphasis)
        # A fresh breath group starts with a little more pressure.
        if len(g) >= 2:
            g[0]["target_db"] = float(np.clip(g[0]["target_db"] + 1.35, -34.0, -10.0))
            g[0]["gain_db"] = g[0]["target_db"] + 21.5
            if len(g) >= 4:
                g[1]["target_db"] = float(np.clip(g[1]["target_db"] + 0.45, -34.0, -10.0))
                g[1]["gain_db"] = g[1]["target_db"] + 21.5
    return words


def transfer(m: Events, u: Utterance, c: Config) -> None:
    """Follow the selected tonal gesture while retaining vowels from articulation."""
    out = u.control
    n = len(out.voiced)
    db = rms_db(out.log_env)
    origin = out.voiced.copy()
    new = origin.copy()
    f0 = np.interp(
        np.arange(n), np.flatnonzero(origin), np.log2(np.maximum(out.f0_hz[origin], 56.0)) * 12.0
    ) - 12.0 * np.log2(238.0)
    fresh = f0.copy()
    delta = np.zeros(n)
    for i, ((begin, s, r), w) in enumerate(zip(u.spans, u.units, strict=True)):
        k = w["motion"]
        row = m.v.tokens[k]
        ix = slice(begin, r)
        orig = out.voiced[ix]
        vv, d, p, phase = grid(m, u, i, c)
        final = w["pause_after_ms"] >= 35 or i + 1 == len(u.units)
        aligned = kind(w["onset"]) == kind(row["onset"])
        same = w["onset"] == row["onset"]
        fac = np.where(phase < 0.0, 0.72 if same else (0.32 if aligned else 0.10), 1.0)
        loss = (~vv) & (phase >= 0.0)
        edge = np.clip((phase - 0.74) / 0.26, 0.0, 1.0)
        permit = w["tone"] == 3 or final or w["tone"] == 2
        age = minimum_filter1d(loss.astype(float), 2)
        loss = (maximum_filter1d(age, 2, origin=-1) > 0.3) & loss
        score = np.where((phase >= 0.05) & (phase <= 0.81), 1.0, 0.7) + edge * 0.44
        score *= c.voicing * (1.0 if permit else 0.47)
        off = loss & (score > 0.60) & orig
        if np.sum(orig & ~off & (phase >= 0.0)) < max(4, 0.22 * (r - s)):
            off[:] = False
        new[ix] &= ~off
        dmas = p - f0[ix]
        fresh[ix] = f0[ix] + np.where(phase >= 0.0, 1.0, 0.93 if same else 0.71) * dmas
        # Measure the level on the rime to keep quiet onsets from biasing it.
        uold = db[ix]
        rime_db = db[s:r] if r > s + 2 else uold
        baseline = float(np.percentile(rime_db, 75))
        natural = row["db"]
        gain = np.clip(w["target_db"] - baseline, -9.0, 8.5)
        change = (d - natural) - (uold - baseline)
        profile = fac * change.clip(-10.0, 9.0) * c.energy
        if not final:
            profile *= 1.0 - edge * 0.58 * (row["next_onset"] != u.units[i + 1]["onset"])
        delta[ix] = c.dynamic * gain * np.where(phase < 0.0, 0.78, 1.0) + profile
    if not new.any():
        raise ValueError("no speech")
    fresh = np.interp(np.arange(n), np.flatnonzero(new), fresh[new])
    dest = gf(fresh, 0.92)
    shifts = np.clip(fresh - dest, -1.0, 1.0)
    pitch = dest + 0.15 * shifts
    gain = gf(delta, 0.95).clip(-12.0, 10.5) * np.clip((db + 58.0) / 14.0, 0.0, 1.0)
    out.log_env[:] += DB * gain[:, None]

    out.f0_hz[:] = np.where(origin, 238.0 * np.exp2((c.span * pitch).clip(-12.4, 11.45) / 12.0), 0.0)
    accents.inflect(u)
