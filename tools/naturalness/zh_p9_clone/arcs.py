"""A second, independent dynamic program for tone-to-tone motion.

Keep the end of one tone and the attack of the next from the same recorded
transition. Neighboring transitions share a syllable. Match its slope as
well as its pitch, then solve for one register and level offset per pair.
"""

from __future__ import annotations
from dataclasses import dataclass
from types import SimpleNamespace
import numpy as np
from scipy.linalg import solve_banded
from scipy.spatial.distance import cdist
from .predictors import Predictors, LEVEL, ONSET, RIME
from .features import groups
from . import accents


@dataclass(frozen=True)
class Contour:
    beam: int = 92
    length: float = 0.73
    dynamic: float = 0.71
    emphasis: float = 0.29
    spread: float = 1.03
    anchor: float = 0.89
    chain: float = 1.27
    guard: float = 0.8
    balance: float = 0.8
    reg: float = 0.38
    contour: float = 0.79


def flex(x, a=0.7):
    return np.sqrt(np.asarray(x) ** 2 + a * a) - a


def relative_energy(t, energy):
    _, sub = np.unique(t["final"], return_inverse=True)
    mu = np.bincount(sub, weights=energy) / np.bincount(sub)
    return energy - mu[sub]


class Arcs:
    def __init__(self, v, tables):
        self.v = v
        self.t = t = v.tokens
        self.model = tables.ridge
        self.features = X = Predictors.learned(t).expand()
        self.r = tables.residual
        z = X.tone * 10 + X.next
        self.edges = {k: np.flatnonzero((z == k) & ~X.end) for k in np.unique(z[~X.end])}
        self.groups = np.minimum(X.bg, 3)
        self.precut = X.before_brk
        self.relative = relative_energy(t, tables.energy)
        self.F = tables.pitch
        self.C = np.column_stack(
            [self.F[:, 2:5].mean(1), self.F[:, 6:10].mean(1), self.F[:, 11:14].mean(1)]
        )
        reliability = np.maximum(0.0, np.max(abs(np.diff(self.F, axis=1)), axis=1) - 1.85)
        excess = np.abs(self.F).max(1)
        self.bad = tables.penalty * 0.57 + 0.6 * reliability + 0.28 * np.maximum(0.0, excess - 10.6)
        self.ratio = 12.0 * np.log2(t["register"] / 245.0)
        self.word_l = X.fl
        self.word_r = X.fr

    def lookup(self, X, i):
        key = X.tone[i] * 10 + X.tone[i + 1]
        if key not in self.edges:
            raise ValueError(f"Missing tone transition {key}")
        return self.edges[key]

    def prior(self, g, X, c):
        n = len(g)
        # Basic sentence declination and breath-group stress.
        idx = np.arange(n)
        head = X.before_brk >= 2
        tail = X.bg >= 2
        position = idx - np.maximum.accumulate(np.where(head, idx, 0))
        remaining = np.minimum.accumulate(np.where(tail, idx, n - 1)[::-1])[::-1] - idx
        role = np.array([1.0 if u["focus"] else 0.24 if u["word_len"] >= 2 else 0.0 for u in g])
        weak = X.weak.astype(float)
        rel = 1.0 - 2 * X.phase
        strength = -0.58 * weak + 0.33 * tail + 0.47 * role + 0.34 * head + 0.30 * (position == 1)
        importance = strength + c.emphasis * (0.42 * rel - 0.48 * weak + 0.65 * role + 0.82 * tail)
        tilt = 0.94 * rel + 0.43 * head - 0.3 * (remaining == 1)
        height = importance * np.where(X.tone == 3, -1.4, 0.95) + tilt
        if X.q[-1]:
            height += 1.8 * X.phase**4
        return SimpleNamespace(l=position, r=remaining, prom=importance, reg=height, tilt=tilt)

    def unary(self, X, Y, j, i, c, p):
        t = self.t
        a = self.features
        same = t["hanzi"][j] == X.hanzi[i]
        # Phonetic manner matters for the voicing at tone transitions.
        cost = (
            0.43 * (a.kind[j] != X.kind[i])
            + 0.37 * (a.after_v[j] != X.after_v[i])
            + 0.35 * (a.onset[j] != X.onset[i])
            + 0.32 * (a.final[j] != X.final[i])
            + 0.27 * (a.end_group[j] != X.end_group[i])
            + 0.28 * (a.weak[j] != X.weak[i])
            - 0.68 * same
        )
        cost += 1.06 * ((a.start[j] != X.start[i]).astype(float)) + 1.65 * (a.end[j] != X.end[i])
        cost += 0.61 * (a.prev[j] != X.prev[i]) + 0.73 * (a.next[j] != X.next[i])
        cost += 0.51 * (a.x0[j] != X.x0[i]) + 0.52 * (a.x4[j] != X.x4[i])
        cost += (
            0.65 * np.abs(a.bg[j] - X.bg[i]).clip(0, 2)
            + 0.43 * np.abs(self.precut[j] - X.before_brk[i])
            + 0.18 * np.minimum(abs(self.word_l[j] - p.l[i]), 3)
            + 0.18 * np.minimum(abs(self.word_r[j] - p.r[i]), 3)
        )
        cost += 0.55 * abs(a.phase[j] - X.phase[i]) + 0.23 * np.abs(np.log(a.num[j] / X.num[i]))
        if X.end[i]:
            cost += 0.64 * (a.clause[j] != X.clause[i]) + 0.55 * (a.punct[j] != X.punct[i])
        cost += c.guard * self.bad[j]
        z = self.r[j]
        height = (self.F[j] - Y[i, :16]).mean(1)
        shape = np.mean(abs((self.F[j] - Y[i, :16]) - height[:, None]), axis=1)
        cost += c.anchor * (
            0.25 * flex(height - 0.73 * p.reg[i])
            + 0.32 * flex(shape, 0.4)
            + 0.19 * flex(z[:, LEVEL] - p.prom[i])
            + 0.94 * flex(z[:, RIME] - 0.056 * p.prom[i], 0.1)
        )
        return cost

    def agreement(self, left, right, c):
        # The shared syllable must agree in pitch, slope, strength and length.
        z = left + 1
        a = self.C[z]
        b = self.C[right]
        height = flex(a[:, 1, None] - b[None, :, 1])
        slope = flex((a[:, 2] - a[:, 0])[:, None] - (b[:, 2] - b[:, 0])[None, :], 1.0)
        gesture = cdist(self.F[z, 2:-2], self.F[right, 2:-2], "euclidean") / np.sqrt(12.0)
        energy = flex(self.r[z, LEVEL, None] - self.r[right, LEVEL][None, :])
        tempo = abs(self.r[z, RIME, None] - self.r[right, RIME][None, :])
        bias = abs(self.ratio[z, None] - self.ratio[right][None, :])
        same = z[:, None] == right[None, :]
        cost = 0.23 * height + 0.31 * slope + 0.24 * gesture + 0.14 * energy + 1.23 * tempo + 0.07 * bias
        return np.where(same, -c.chain, cost)

    def choose(self, group, c):
        X = Predictors.phrase(group)
        Y = self.model.apply(X)
        want = self.prior(group, X, c)
        n = len(group)
        if n == 1:
            ids = np.flatnonzero(self.features.tone == X.tone[0])
            score = self.unary(X, Y, ids, 0, c, want)
            seq = np.array([ids[score.argmin()]])
            return seq, seq, X, Y, want
        layers = []
        for i in range(n - 1):
            ids = self.lookup(X, i)
            a = self.unary(X, Y, ids, i, c, want)
            b = self.unary(X, Y, ids + 1, i + 1, c, want)
            discount = (1.0 if i == 0 else 0.54) * a + (1.0 if i == n - 2 else 0.54) * b
            # Prefer original movement through the same type of word boundary.
            discount += 0.84 * (self.groups[ids] != X.bg[i]) + 0.35 * (
                self.features.kind[ids + 1] != X.kind[i + 1]
            )
            discount += 0.54 * (self.t["pause"][ids] > 15.0)
            layers.append((ids, discount))
        pool = []
        for i, (ids, cost) in enumerate(layers):
            local = cost.copy()
            if i:
                local -= 0.62 * c.chain * np.isin(ids - 1, layers[i - 1][0])
            if i + 1 < len(layers):
                local -= 0.62 * c.chain * np.isin(ids + 1, layers[i + 1][0])
            order = np.argsort(local, kind="stable")[: c.beam]
            pool.append((ids[order], cost[order]))
        back = []
        score = pool[0][1]
        for (left, _), (right, nextcost) in zip(pool, pool[1:]):
            z = self.agreement(left, right, c)
            table = score[:, None] + z
            best = table.argmin(0)
            score = table[best, np.arange(len(right))] + nextcost
            back.append(best)
        end = [int(score.argmin())]
        for row in reversed(back):
            end.append(int(row[end[-1]]))
        take = np.array([k[0][i] for k, i in zip(pool, reversed(end))])
        A = np.r_[take[0], take + 1]
        B = np.r_[take, take[-1] + 1]
        return A, B, X, Y, want

    def offsets(self, A, B, Y, want, c):
        """Solve a positive tridiagonal system, linear in the clause length."""
        n = len(A)
        if n == 1:
            return np.zeros((1, 2)), np.zeros((1, 2))
        da = np.column_stack([self.C[A, 1] + self.ratio[A] * c.reg, self.relative[A]])
        db = np.column_stack([self.C[B, 1] + self.ratio[B] * c.reg, self.relative[B]])
        mismatch = (da - db)[1:-1]
        target = Y[:, :16].mean(1) + want.reg * c.emphasis
        pose = (self.F[B[:-1]].mean(1) + self.F[A[1:]].mean(1)) * 0.5 + self.ratio[B[:-1]] * c.reg
        gain = (self.r[B[:-1], LEVEL] + self.r[A[1:], LEVEL]) * 0.5
        correct = np.column_stack(
            [
                0.5 * (target[:-1] + target[1:]) - pose,
                0.5 * (want.prom[:-1] + want.prom[1:]) * c.emphasis - gain,
            ]
        )
        active = A[1:-1] == B[1:-1]
        w = np.where(active, 6.0, 1.0)

        rhs = 0.11 * c.anchor * correct
        band = np.zeros((3, n - 1))
        band[1] = 0.64
        if n > 2:
            band[0, 1:] = band[2, :-1] = -w
            band[1, :-1] += w
            band[1, 1:] += w
            rhs[:-1] -= w[:, None] * mismatch
            rhs[1:] += w[:, None] * mismatch
        offset = solve_banded((1, 1), band, rhs) * c.balance
        offset[:, 0] = offset[:, 0].clip(-3.2, 3.2)
        offset[:, 1] = offset[:, 1].clip(-4.0, 4.0)
        return np.vstack([offset[0], offset]), np.vstack([offset, offset[-1]])

    def plan(self, words, c=Contour(), *, emphasis=0.88):
        for group in groups(words):
            A, B, X, Y, want = self.choose(group, c)
            L, R = self.offsets(A, B, Y, want, c)
            for i, (w, a, b) in enumerate(zip(group, A, B, strict=True)):
                w["pair"] = (int(a), int(b), L[i], R[i])
                w["expect"] = Y[i]
                w["arc_raise"] = want.reg[i]
                gain = (
                    Y[i, LEVEL]
                    + (0.5 * c.dynamic) * (self.r[a, LEVEL] + L[i, 1] + self.r[b, LEVEL] + R[i, 1])
                    + want.prom[i] * c.emphasis
                )
                w["target_db"] = float(gain)
                w["gain_db"] = float(gain + 21.5)
                log_r = Y[i, RIME] + 0.5 * c.length * (self.r[a, RIME] + self.r[b, RIME]).clip(-0.68, 0.78)
                log_r += c.emphasis * 0.072 * want.prom[i]
                log_o = Y[i, ONSET] + c.length * np.clip(self.r[a, ONSET], -0.35, 0.42)
                dur = np.clip(np.exp(log_r), 8.0, 82.0)
                onset = np.clip(np.exp(log_o) - 1.0, 2.0, 45.0) if w["onset"] else 0.0
                w["duration_ms"] = 5.0 * float(onset + dur)
                w["onset_ms"] = 5.0 * float(onset)
                f = np.array(
                    [
                        self.C[a, 0] + L[i, 0],
                        0.5 * (self.C[a, 1] + L[i, 0] + self.C[b, 1] + R[i, 0]),
                        self.C[b, 2] + R[i, 0],
                    ]
                )
                w["f0_3pt_st"] = np.clip(c.spread * (f + c.emphasis * want.reg[i]), -11.0, 10.0).tolist()

            accents.apply(group, emphasis)
        return words
