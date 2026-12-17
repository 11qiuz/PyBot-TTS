"""exp18: Clean Mandarin Clone prototype (independent of public larynx/WebUI).

Addresses four diagnosed root causes over exp17:
1. Post-pause sonorant/loud-start onset corruption (e.g. 102 '楼' -> '谋')
   without regressing unvoiced obstruent starts (e.g. 103 '桌').
2. Prosody & phrasing calibration:
   - Fix group-start weakness (start_db 1.07 -> ~2.3 dB) and end_dur (308 -> ~292 ms).
   - General Mandarin neutral-tone & erhua repairs ('两个', 'V不开/不了/...', short '儿').
3. Band-split & VTL-safe multi-cluster timbre conversion:
   - Decouple H1 tracking from VTL formant scaling so high-F0 female /u/ ('树')
     never collapses F1 and shifts into /ao/ ('烧').
   - Unsupervised K-cluster local Gaussian optimal transport (zero NN, zero text)
     in the phonetic formant band (300-2300 Hz) so vowel-specific shifts never smear
     global open-vowel means into /u/ or /i/.
   - Preserve target speaker identity manifold (chest <300 Hz, F3-F5 >2300 Hz,
     and fine vocal-tract cavity structure) + exact long-term band-energy match
     (eliminating exp17's +3 dB excess in 1400-2700 Hz that crashed ECAPA/CAM++).
"""
from __future__ import annotations

import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d as gf, median_filter, minimum_filter1d, maximum_filter1d

import exp17 as ev
import exp17_fresh as fr
from exp10_tract import sample, level
from exp10_ee import part
from exp12_adapt import smooth_env
from tools.naturalness.zh_p9_clone import accents
from tools.naturalness.zh_p9_clone.articulation import (
    RimePath,
    Selection,
    Pool,
    rime,
    smooth_join,
)
from tools.naturalness.zh_p9_clone.features import groups, kind
from tools.naturalness.zh_p9_clone.phrasing import characters, _set_tone
from tools.naturalness.zh_p9_trajectory import (
    Utterance,
    Settings,
    _ON_GROUP,
    _split_phone,
    _syllable,
    _silence,
    _fade,
    decode,
)
from tools.naturalness.zh_p9_trajectory_match import (
    FREQ,
    BAND,
    DB,
    BASE_HZ,
    interp,
    rms_db,
    shape,
    _covariance_map,
)
from tools.naturalness.zh_p9_trajectory_quality import bridge_vowels
from exp_20_pybot_larynx.clone.profile import mel_dct_to_log_env
from exp_v5_arch.crossling_frontend import pinyin_to_ipa
from exp_20_pybot_larynx.acoustics.knowledge import normalize_of


# ---------------------------------------------------------------------------
# 1. Targeted Articulation (RimePath18): protect post-pause sonorants & loud starts
# ---------------------------------------------------------------------------

class RimePath18(RimePath):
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
                loud_nonstart = (~self.start[ids]) & ((self.edge0_db[ids] > -35.0) | self.edge0_voiced[ids])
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


def articulate18(g, units, rate=1.0, p=Selection()):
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
_ERHUA_PREV = set("会这那哪点儿玩块边事画花鸟字劲门味气声")


def repair_words18(words):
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
            if prev_ch not in ("并", "决", "绝", "并", "从", "还", "也", "都", "就", "可", "能", "会", "要", "是", "对", "太", "真", "很", "更", "最", "实", "再"):
                if words[i - 1]["prosodic_break"] == 0 and w["prosodic_break"] <= 1:
                    _set_tone(w, 5)
                    w["lexical_tone"] = 5
                    w["is_func_word"] = True
    return words


def plan18(m: ev.Events, text: str, opt: ev.Config):
    """exp17 flow planning + general reading repairs + natural group-start prominence."""
    words = m.p.phrasing.plan(text)
    repair_words18(words)
    a = m.a
    for g in groups(words):
        X, Y, want, ids = m.choose(g, opt)
        adjust = m.offsets(ids, Y, X, want, opt)
        for i, (w, k) in enumerate(zip(g, ids)):
            w["motion"] = int(k)
            w["pair"] = (int(k), int(k), np.zeros(2), np.zeros(2))
            w["expect"] = y = Y[i]
            w["adjust"] = h = adjust[i] + m.reg[k] * opt.reg + 0.21 * want.reg[i]
            w["arc_raise"] = want.reg[i]
            w["target_db"] = y[ev.LEVEL] + opt.level * np.clip(a.r[k, ev.LEVEL], -5.8, 5.8) + 0.27 * want.prom[i]
            w["gain_db"] = w["target_db"] + 21.5
            w["f0_3pt_st"] = (a.C[k] + h).clip(-11.0, 10.0).tolist()
            d = np.exp(y[ev.RIME] + opt.length * np.clip(a.r[k, ev.RIME], -0.51, 0.52))
            on = np.expm1(y[ev.ONSET] + opt.length * np.clip(a.r[k, ev.ONSET], -0.27, 0.31)) if w["onset"] else 0.0
            w["onset_ms"] = np.clip(on, 0.0, 41.0) * 5.0
            w["duration_ms"] = w["onset_ms"] + np.clip(d, 8.0, 78.0) * 5.0
            # Reduced erhua suffix (er5): keep short glide instead of a full 180 ms syllable
            if w["hanzi"] == "儿" and w["tone"] == 5 and i > 0:
                w["duration_ms"] = min(w["duration_ms"], 85.0)
                w["target_db"] -= 1.8
                w["gain_db"] = w["target_db"] + 21.5
        accents.apply(g, opt.emphasis)
        # Compensate accents.py's linear phase bias so breath-group onset matches real speech
        # (real DEV60 start-mid = +2.83 dB vs exp17 flow +2.16 dB, start rel p92 = 2.45 vs 1.07 dB)
        if len(g) >= 2:
            g[0]["target_db"] = float(np.clip(g[0]["target_db"] + 1.35, -34.0, -10.0))
            g[0]["gain_db"] = g[0]["target_db"] + 21.5
            if len(g) >= 4:
                g[1]["target_db"] = float(np.clip(g[1]["target_db"] + 0.45, -34.0, -10.0))
                g[1]["gain_db"] = g[1]["target_db"] + 21.5
    return words


def transfer18(m: ev.Events, u: Utterance, c: ev.Config, *, defer_nonmodal: bool = True):
    """transfer17 with rime-based level baseline AND deferred non-modal voicing application.

    CRITICAL ARCHITECTURAL FIX over exp17:
    When `defer_nonmodal=True`, `u.control.voiced` remains intact during `speaker.convert(u)`
    so `Voiced.apply` converts 100% of vowel formants and `Unvoiced.apply` NEVER hijacks
    devoiced T3/final vowel frames (previously 5.85% of all vowel frames, up to 16% on
    short sentences, were replaced by fricative/stop noise!).
    The returned `nonmodal` dict is then applied AFTER speaker conversion via `apply_nonmodal18`.
    """
    out = u.control
    n = len(out.voiced)
    db = rms_db(out.log_env)
    origin = out.voiced.copy()
    new = origin.copy()
    f0 = ev.continuous(origin, out.f0_hz) - 12.0 * np.log2(238.0)
    fresh = f0.copy()
    delta = np.zeros(n)
    ap = out.bap.copy()
    off_all = np.zeros(n, dtype=bool)
    noisy_boost = np.zeros((n, 6), dtype=np.float64)
    ap_target = out.bap.copy()
    ap_weight = np.zeros(n, dtype=np.float64)
    for i, ((l, s, r), w) in enumerate(zip(u.spans, u.units)):
        k = w["motion"]
        row = m.v.tokens[k]
        orig = out.voiced[l:r]
        ix = slice(l, r)
        vv, d, air, p, phase = ev.grid(m, u, i, c)
        final = w["pause_after_ms"] >= 35 or i + 1 == len(u.units)
        aligned = kind(w["onset"]) == kind(row["onset"])
        overlap = orig & vv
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
        off_all[ix] |= off
        usable = overlap & (phase > -0.02)
        local = ap[ix]
        local[usable] = np.clip(local[usable] + c.mix * (air[usable] - local[usable]), 0.005, 0.92)
        ap_target[ix] = local
        ap_weight[ix] = np.where(usable, 0.55, 0.0)
        noisy = loss & ~off & orig
        if noisy.any():
            b_add = c.voicing * (0.35 + 0.22 * edge[noisy, None])
            noisy_boost[l:r][noisy] = b_add
            local[noisy] = np.clip(local[noisy] + b_add * (0.95 - local[noisy]), 0.004, 0.86)
        local[off] = 1.0
        dmas = p - f0[ix]
        fresh[ix] = f0[ix] + np.where(phase >= 0.0, 1.0, 0.93 if same else 0.71) * dmas
        # Compute baseline on the rime (s:r) instead of full syllable (l:r)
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
    if defer_nonmodal:
        # Keep ALL original vowels voiced during speaker conversion so Voiced.apply converts
        # their formants cleanly and Unvoiced.apply never overwrites vowels with fricatives!
        out.f0_hz[:] = np.where(origin, 238.0 * np.exp2((c.span * pitch).clip(-12.4, 11.45) / 12.0), 0.0)
        accents.inflect(u)
        u.nonmodal = dict(off=off_all, noisy_boost=noisy_boost, ap_target=ap_target, ap_weight=ap_weight)
    else:
        out.bap[:] = ap
        out.voiced[:] = new
        out.f0_hz[:] = np.where(new, 238.0 * np.exp2((c.span * pitch).clip(-12.4, 11.45) / 12.0), 0.0)
        accents.inflect(u)
        u.nonmodal = None
    return u


def apply_nonmodal18(ctrl, nonmodal, *, off_strength: float = 1.0):
    """Apply deferred non-modal voicing & breathy/creaky BAP AFTER speaker conversion.

    Preserves the target speaker's converted vowel formants inside devoiced/creaky
    intervals instead of letting Unvoiced.apply overwrite them with fricative noise.
    """
    if nonmodal is None:
        return ctrl
    off = nonmodal["off"]
    nb = nonmodal["noisy_boost"]
    ap_t = nonmodal["ap_target"]
    ap_w = nonmodal["ap_weight"]
    v = ctrl.voiced
    # Gently fuse event-transferred BAP into converted voiced frames
    w = (ap_w * v)[:, None]
    ctrl.bap[:] = np.clip(ctrl.bap + 0.35 * w * (ap_t - ctrl.bap), 0.004, 0.94)
    # Apply non-modal breathiness/creak on partially devoiced frames
    has_nb = (nb[:, 0] > 1e-4) & v
    if has_nb.any():
        ctrl.bap[has_nb] = np.clip(ctrl.bap[has_nb] + nb[has_nb] * (0.90 - ctrl.bap[has_nb]), 0.004, 0.90)
    # Apply complete devoicing (whispered/creaky tail or T3 trough) on converted vowel spectra
    if off_strength > 0.5 and off.any():
        ctrl.voiced[off] = False
        ctrl.f0_hz[off] = 0.0
        ctrl.bap[off] = 1.0
        # Slight natural attenuation on devoiced vowel frames so whisper isn't harsh
        ctrl.log_env[off] -= DB * 1.4
    elif off.any():
        # Soft alternative: keep very breathy/creaky voiced instead of hard unvoicing
        ctrl.bap[off] = np.clip(ctrl.bap[off] + 0.55 * (0.92 - ctrl.bap[off]), 0.004, 0.92)
    return ctrl


def flow18_config():
    """exp17 flow config with rate=1.0 to match real end_dur (~292 ms vs 308 ms)."""
    return replace(ev.choices17()["flow"], rate=1.00)


# ---------------------------------------------------------------------------
# 3. Hybrid VTL-Safe Multi-Cluster + Band-Split Timbre Conversion (Timbre18)
# ---------------------------------------------------------------------------

GRID18 = 600.0 * np.expm1(np.linspace(0.0, np.log(21.0), 128))


def _vtl_coords(f_src, s_med, t_med, r_vtl):
    """Map target canonical grid -> source sampling frequencies.

    Crucially decouples H1 pitch alignment from VTL formant scaling:
    - Formants (>= 450 Hz target) scale strictly by VTL ratio `r_vtl` (~1.16-1.22 for F->M),
      NEVER dragged downward by high instantaneous F0 (`f_src = 335 Hz` in T4 '树').
    - Below 380 Hz target, anchor H1 (`t_med` -> `s_med` with gentle bounded tracking
      of instantaneous `f_src - s_med`), preventing F1 of /u/ (328 Hz) from collapsing to 160 Hz.
    """
    # Anchor points on target frequency axis (Hz) -> source frequency axis (Hz)
    # Keep H1 anchor near t_med, transition smoothly to pure VTL warp by ~520 Hz
    f_track = s_med + np.clip(0.45 * (f_src - s_med), -0.22 * s_med, 0.25 * s_med)
    p1_t = max(t_med * 1.05, 95.0)
    p2_t = max(p1_t + 260.0, 520.0)
    x = np.array([0.0, p1_t, p2_t, 2800.0, 6200.0, 9800.0, 12000.0])
    # Pure VTL warp above p2_t
    y_base = np.array([
        0.0,
        s_med,
        p2_t * r_vtl,
        2800.0 * r_vtl,
        6200.0 * (0.50 + 0.50 * r_vtl),
        9800.0 * (0.80 + 0.20 * r_vtl),
        12000.0,
    ])
    # Ensure strictly monotonic source sampling axis even for extreme pitches
    y_base[2] = max(y_base[2], s_med * 1.45)
    base = np.interp(GRID18, x, y_base)
    # Local H1 shift ONLY near p1_t, decaying to 0 at p2_t so F1/F2 stay intact!
    bell = np.clip(np.minimum(GRID18 / p1_t, (p2_t - GRID18) / (p2_t - p1_t)), 0.0, 1.0)
    where = base[None, :] + (f_track - s_med)[:, None] * bell[None, :]
    return np.clip(where, 0.0, 12000.0)


def _vtl_inverse(z, f_tgt, t_med):
    """Inverse map from canonical GRID18 back to linear 513-bin FREQ."""
    p1_t = max(t_med * 1.05, 95.0)
    p2_t = max(p1_t + 260.0, 520.0)
    peak = p1_t + np.clip(0.45 * (f_tgt - t_med), -0.25 * t_med, 0.30 * t_med)
    v = peak[:, None]
    freq = np.where(
        FREQ[None, :] <= v,
        FREQ[None, :] * p1_t / np.maximum(v, 40.0),
        np.where(
            FREQ[None, :] >= p2_t,
            FREQ[None, :],
            p1_t + (FREQ[None, :] - v) * (p2_t - p1_t) / np.maximum(p2_t - v, 40.0),
        ),
    )
    j = np.clip(np.log1p(freq / 600.0) / np.log(21.0) * 127.0, 0.0, 126.999)
    k = j.astype(int)
    i = np.arange(len(f_tgt))[:, None]
    return z[i, k] + (z[i, k + 1] - z[i, k]) * (j - k)


def _kmeans(X, K, iters=25, seed=2026):
    """Pure NumPy K-means++ on normalized phonetic-band features."""
    rng = np.random.default_rng(seed)
    n = len(X)
    K = min(K, max(1, n // 40))
    centers = np.empty((K, X.shape[1]), dtype=np.float64)
    centers[0] = X[rng.integers(n)]
    for c in range(1, K):
        d2 = np.min(np.sum((X[:, None, :] - centers[None, :c, :]) ** 2, axis=2), axis=1)
        probs = d2 / max(float(d2.sum()), 1e-12)
        centers[c] = X[rng.choice(n, p=probs)]
    for _ in range(iters):
        d2 = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        lab = d2.argmin(axis=1)
        new_c = centers.copy()
        for c in range(K):
            m = lab == c
            if m.sum() >= 8:
                new_c[c] = X[m].mean(0)
        if np.max(np.abs(new_c - centers)) < 1e-4:
            break
        centers = new_c
    return centers


class Timbre18:
    """Unsupervised multi-cluster VTL-safe transport + speaker-band fusion & tilt lock.

    Zero neural networks, zero text. Built strictly from BZ TRAIN sample + 30s enrollment.
    """

    def __init__(self, src_frames, tgt_frames, n_clusters=8, ridge=0.10):
        # Extract voiced active frames
        def _voiced(x):
            ids = (x[:, 0] > 60.0) & (x[:, 1] > np.percentile(x[:, 1], 95) - 24.0)
            return x[ids, 0], mel_dct_to_log_env(x[ids, 8:]), ids

        fx, X_env, _ = _voiced(src_frames)
        fy, Y_env, _ = _voiced(tgt_frames)
        self.s = float(np.median(fx))
        self.hz = float(np.median(fy))
        # Physical vocal-tract length scaling (~1.18 for 245->103 Hz, gentler than 1.252)
        self.r_vtl = float(1.0 / np.clip((self.hz / self.s) ** 0.21, 0.80, 1.22))

        # 1. Normalize source (VTL-warped) and target onto shared canonical GRID18
        x0 = shape(sample(X_env, _vtl_coords(fx, self.s, self.hz, self.r_vtl)))
        y0 = shape(sample(Y_env, _vtl_coords(fy, self.hz, self.hz, 1.0)))

        # Global Bures-Wasserstein map (fallback & regularizer)
        self.gx0 = x0.mean(0)
        self.gy0 = y0.mean(0)
        self.gmap = _covariance_map(x0, y0, ridge).astype(np.float64)

        # 2. Unsupervised K-cluster conditional transport in the vowel/formant subspace!
        # Cluster on smoothed phonetic-band shape (250-3000 Hz) after global alignment so
        # source /u/ aligns with target /u/, /i/ with /i/, /a/ with /a/, nasals with nasals!
        phon_mask = (GRID18 >= 220.0) & (GRID18 <= 3200.0)
        self.phon_mask = phon_mask
        x_glob = (x0 - self.gx0) @ self.gmap + self.gy0
        feat_x = gf(x_glob[:, phon_mask], 1.8, axis=1)
        feat_y = gf(y0[:, phon_mask], 1.8, axis=1)
        # Joint clustering in aligned phonetic space
        both = np.vstack([feat_x, feat_y])
        self.centers = _kmeans(both, n_clusters, iters=25, seed=2026)
        self.K = len(self.centers)

        # Estimate soft cluster temperature from typical squared distance
        d2_x = np.sum((feat_x[:, None, :] - self.centers[None, :, :]) ** 2, axis=2)
        d2_y = np.sum((feat_y[:, None, :] - self.centers[None, :, :]) ** 2, axis=2)
        self.temp = float(np.median(np.min(d2_y, axis=1))) * 1.15 + 1e-4

        wx = self._weights(feat_x)
        wy = self._weights(feat_y)

        # Per-cluster local mean & regularized diagonal/shrinkage shift
        # (shrink toward global map when a cluster has few target frames -> safe for 22-30s refs!)
        self.c_x0 = np.zeros((self.K, 128), dtype=np.float64)
        self.c_y0 = np.zeros((self.K, 128), dtype=np.float64)
        self.c_scale = np.ones((self.K, 128), dtype=np.float64)
        for c in range(self.K):
            sx = float(wx[:, c].sum())
            sy = float(wy[:, c].sum())
            if sx > 15.0 and sy > 15.0:
                mx = (wx[:, c, None] * x0).sum(0) / sx
                my = (wy[:, c, None] * y0).sum(0) / sy
                # Also compute local residual relative to global linear map
                mg = (mx - self.gx0) @ self.gmap + self.gy0
                trust = sy / (sy + 45.0)  # empirical Bayes shrinkage
                self.c_x0[c] = mx
                self.c_y0[c] = mg + trust * (my - mg)
                vx = np.sqrt(((wx[:, c, None] * (x_glob - mg) ** 2).sum(0) / sx) + 0.08)
                vy = np.sqrt(((wy[:, c, None] * (y0 - my) ** 2).sum(0) / sy) + 0.08)
                self.c_scale[c] = 1.0 + trust * np.clip(vy / vx - 1.0, -0.35, 0.35)
            else:
                self.c_x0[c] = self.gx0
                self.c_y0[c] = self.gy0

        # 3. Record exact target POWER-DOMAIN long-term spectral profile (513 bins)!
        # Note: matching log(mean(exp(2*level(env)))) instead of mean(log_env) ensures
        # the synthesized waveform's band power ratios (b1_freq, b2_freq, b3_freq)
        # match the real speaker within ~0.3 dB (fixing the +2.5-3.1 dB b2_freq excess!).
        def _power_ltas(env_mat):
            e_norm = level(env_mat)
            p_mean = np.mean(np.exp(np.clip(2.0 * e_norm, -30.0, 20.0)), axis=0)
            return 0.5 * np.log(np.maximum(p_mean, 1e-15))

        self.tgt_pow_ltas = _power_ltas(Y_env)
        mapped_train = self._map_grid(x0)
        tr_env = _vtl_inverse(mapped_train, np.full(len(x0), self.hz), self.hz)
        self.mapped_pow_ltas = _power_ltas(tr_env)
        # Smooth power-domain LTAS correction (broad spectral balance only, preserving formants)
        self.ltas_corr = gf(self.tgt_pow_ltas - self.mapped_pow_ltas, 9.0)

    def _weights(self, feat):
        d2 = np.sum((feat[:, None, :] - self.centers[None, :, :]) ** 2, axis=2)
        logits = -d2 / self.temp
        logits -= logits.max(axis=1, keepdims=True)
        w = np.exp(np.maximum(logits, -40.0))
        return w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)

    def _map_grid(self, norm):
        glob = (norm - self.gx0) @ self.gmap + self.gy0
        feat = gf(glob[:, self.phon_mask], 1.8, axis=1)
        w = self._weights(feat)
        # Soft multi-cluster local mean + variance calibration on top of global covariance transport
        out = np.zeros_like(glob)
        for c in range(self.K):
            mg = (self.c_x0[c] - self.gx0) @ self.gmap + self.gy0
            local = self.c_y0[c] + (glob - mg) * self.c_scale[c]
            out += w[:, c, None] * local
        return shape(out)

    def paint(
        self,
        src,
        out,
        hz,
        *,
        blend_phon=0.55,
        blend_chest=0.15,
        blend_high=0.10,
        keep_fine=0.82,
        tilt_lock=1.0,
        contrast=0.10,
        smooth_str=0.0,
    ):
        """Fuse clean VTL-safe multi-cluster transport in the phonetic band with P4's
        speaker-identity bands (chest <280 Hz, F3-F5 >2400 Hz, fine spectral structure)
        and exact power-domain LTAS tilt lock.
        """
        u = out.copy()
        ids = np.flatnonzero(src.voiced & out.voiced)
        if not len(ids):
            return u
        x_src = src.log_env[ids]
        f_new = out.f0_hz[ids]
        norm = shape(sample(x_src, _vtl_coords(hz[ids], self.s, self.hz, self.r_vtl)))
        mapped_g = self._map_grid(norm)
        est = _vtl_inverse(mapped_g, f_new, self.hz)

        # Energy-normalize both est (clean phonetic) and ref (P4 speaker-rich)
        ref_e = level(out.log_env[ids])
        est_e = level(est + tilt_lock * self.ltas_corr[None, :])
        if contrast > 0.0:
            # Sharpen formant peaks/valleys slightly (matching P4's a.contrast)
            est_e = level(est_e + contrast * (est_e - gf(est_e, 5.0, axis=1)))

        # Separate broad spectral envelope (formants + tilt) from fine cavity detail
        ref_broad = gf(ref_e, 3.8, axis=1)
        est_broad = gf(est_e, 3.8, axis=1)
        ref_fine = ref_e - ref_broad
        est_fine = est_e - est_broad

        # Frequency-selective fusion mask:
        #   < 280 Hz (chest/H1): favor target speaker P4 manifold (blend_chest)
        #   400-1900 Hz (F1/F2 phonetic band): clean VTL multi-cluster transport (blend_phon)
        #   > 2400 Hz (F3/F4/F5 speaker identity): favor target speaker P4 manifold (blend_high)
        w_broad = np.interp(
            FREQ,
            [0.0, 220.0, 360.0, 520.0, 1750.0, 2300.0, 2900.0, 12000.0],
            [blend_chest, blend_chest, 0.5 * (blend_chest + blend_phon), blend_phon, blend_phon, 0.5 * (blend_phon + blend_high), blend_high, blend_high],
        )
        # Keep fine target speaker cavity texture strongly so speaker identity is preserved
        w_fine_ref = keep_fine * np.interp(FREQ, [0.0, 420.0, 950.0, 2100.0, 12000.0], [0.45, 0.55, 0.85, 1.0, 1.0])

        fused_broad = ref_broad + w_broad[None, :] * (est_broad - ref_broad)
        fused_fine = est_fine + w_fine_ref[None, :] * (ref_fine - est_fine)
        fused = level(fused_broad + fused_fine)

        db = rms_db(out.log_env[ids])
        u.log_env[ids] = fused + DB * db[:, None]

        # Optional gentle low-band pitch-period smoothing (preserving exact power-domain tilt!)
        if smooth_str > 0.0:
            def _pow_ltas(m):
                en = level(m)
                return 0.5 * np.log(np.maximum(np.mean(np.exp(np.clip(2.0 * en, -30.0, 20.0)), axis=0), 1e-15))
            before_ltas = _pow_ltas(u.log_env[ids])
            u = smooth_env(u, hz, strength=smooth_str, body=0.0, leveling=0.65, harmonic=1.0)
            after_ltas = _pow_ltas(u.log_env[ids])
            drift = gf(before_ltas - after_ltas, 9.0)
            db2 = rms_db(u.log_env[ids])
            u.log_env[ids] = level(u.log_env[ids] + drift[None, :]) + DB * db2[:, None]
        return u


def cycle18(p, m, rp18, opt, cl, timbre18, text):
    rate = 1.0 + 0.48 * (cl.speaker.cadence.rate(1.0) - 1.0)
    words = plan18(m, text, opt)
    speed = rate * opt.rate
    u = articulate18(rp18, words, speed)
    hz = ev.measured_hz(p, u, speed)
    transfer18(m, u, opt)
    out = cl.speaker.convert(u)
    ev.restore_level(u.control, out, amount=0.82)
    fused = timbre18.paint(u.control, out, hz)
    return u, out, fused


# ---------------------------------------------------------------------------
# 4. Voiced18: Formant-Guarded, Contrast-Preserving Speaker Conversion
# ---------------------------------------------------------------------------

def _power_ltas(env_mat):
    e_norm = level(env_mat)
    p_mean = np.mean(np.exp(np.clip(2.0 * e_norm, -30.0, 20.0)), axis=0)
    return 0.5 * np.log(np.maximum(p_mean, 1e-15))


class H1Prior:
    """Pitch-synchronous H1-aligned linear covariance prior with exact power-domain LTAS lock.
    Used inside `convert18` BEFORE `0.86 * contrast` to guard 350-2600 Hz formants without
    losing P4's <320 Hz chest warmth, >2600 Hz speaker cavity resonances, or spectral sharpness.
    """

    def __init__(self, src_frames, tgt_frames):
        self.color = fr.Color(src_frames, tgt_frames, count=0)
        self.hz = self.color.hz
        self.s = self.color.s
        fy_i = (tgt_frames[:, 0] > 60.0) & (tgt_frames[:, 1] > np.percentile(tgt_frames[:, 1], 95) - 24.0)
        Y_env = mel_dct_to_log_env(tgt_frames[fy_i, 8:])
        mapped_g = self.color.q.base(self.color.train)
        tr_env = fr.inverse(mapped_g, np.full(len(mapped_g), self.hz), self.hz, self.color.bend)
        self.ltas_corr = gf(_power_ltas(Y_env) - _power_ltas(tr_env), 9.0)

    def prior_env(self, src_log_env, src_hz, tgt_f0):
        norm = fr.normalize(src_log_env, src_hz, self.s, self.hz, self.color.r, self.color.bend)
        est = fr.inverse(self.color.q.base(norm), tgt_f0, self.hz, self.color.bend)
        return level(est + self.ltas_corr[None, :])


def convert18(
    speaker,
    utt,
    hz=None,
    *,
    h1_prior: H1Prior | None = None,
    guard: float = 0.50,
    sonorants: float = 0.68,
    fine_phon: float = 0.42,
    fine_id: float = 0.94,
    restore_amt: float = 0.82,
):
    """Independent candidate speaker conversion (does NOT mutate zh_p9_trajectory_match/voice).

    Replicates MandarinVoice.convert while upgrading Voiced.apply with:
    - Frequency-selective `fine` weighting (damp noisy single-frame KNN formant spikes in
      380-2400 Hz to `fine_phon`, retain `fine_id` in <320 Hz chest & >2600 Hz speaker cavity),
    - Wide formant guard (320-2600 Hz) anchored either to `global_shape` or pitch-synchronous
      `h1_prior`, applied BEFORE `a.contrast` (0.86) so formants & timbre stay sharp!
    - Active sonorant transition protection (`sonorants=0.68`).
    """
    from tools.naturalness.zh_p9_trajectory_voice import _masks, _accent
    from tools.naturalness.zh_p9_trajectory_cadence import phonation, close_voicing

    a = speaker.art
    src = utt.control
    out = src.copy()
    stop, obs, sib, transition = _masks(utt, sonorants)
    initial = gf(transition, 1.8) * a.transition

    # --- Upgraded Voiced.apply (self-contained, zero mutation of speaker.voiced) ---
    vd = speaker.voiced
    v = src.voiced
    if v.any():
        warp = interp(src.log_env[v], FREQ, vd.axis)
        lvl = rms_db(src.log_env[v])
        x = shape(interp(warp, FREQ, BAND))
        query = vd.query(x, src.f0_hz[v], lvl, src.bap[v])
        data, sel = vd.motion.match(query)
        target_b = data[:, :96]
        y = target_b - vd.motion.mean
        mapped = 0.44 * (y @ vd.motion.restore) + 0.56 * y + vd.dist.target_mu
        global_shape = vd.dist.baseline(x)
        alpha = np.interp(
            BAND,
            [0, 150, 300, 1000, 1800, 3000, 5000, 12000],
            [1.05, 1.05, 0.35, 0.35, 0.35, 1.05, 1.05, 1.05],
        )
        goal = global_shape + alpha * (mapped - global_shape)
        # Frequency-selective `fine` weighting: preserve speaker texture in chest & high F3-F5,
        # reduce single-frame KNN formant corruption in 380-2400 Hz!
        fine = vd.motion.values[sel, :96] - target_b
        fine_w = np.interp(
            BAND,
            [0.0, 260.0, 420.0, 1950.0, 2700.0, 12000.0],
            [fine_id, fine_id, fine_phon, fine_phon, fine_id, fine_id],
        )
        goal += fine_w[None, :] * (fine - gf(fine, 2.0, axis=1))
        delta = 0.55 * gf(goal - x, 0.73, axis=0) + 0.45 * (gf(goal, 0.73, axis=0) - x)
        env = warp + interp(delta.clip(-5.0, 5.0), BAND, FREQ)

        # Compute F0 first so h1_prior can align to exact target F0
        bap = data[:, 96:102]
        ap = 0.6 * bap + 0.4 * np.clip(src.bap[v] + vd.bap_bias, 0.004, 1.0)
        ap[:, :2] = np.clip(1.15 * ap[:, :2], 0.005, 0.65)
        out.bap[v] = ap
        f0 = np.clip(vd.hz * (src.f0_hz[v] / BASE_HZ) ** vd.pitch_scale, 60.0, 495.0)
        f0 *= np.exp(0.1 * np.clip(data[:, 103] - np.log(f0), -0.22, 0.22))
        f0 *= np.exp2(0.6 * np.clip(data[:, 104], -0.07, 0.07))

        if guard > 0.0:
            if h1_prior is not None and hz is not None:
                prior = h1_prior.prior_env(src.log_env[v], hz[v], f0)
                correction = shape(prior - env)
            else:
                prior = interp(global_shape, BAND, FREQ)
                correction = shape(prior - env)
            band = np.interp(
                FREQ,
                [0.0, 180.0, 340.0, 600.0, 2250.0, 2850.0, 3600.0, 12000.0],
                [0.02, 0.12, 0.90, 1.0, 1.0, 0.45, 0.06, 0.0],
            )
            env += guard * band[None, :] * gf(correction, 2.0, axis=1)

        weight = np.interp(FREQ, [0, 260, 420, 1300, 1800, 3000, 3700, 12000], [0, 0.28, 0.75, 1.0, 1.0, 0.6, 0.0, 0.0])
        seen = shape(interp(interp(env, FREQ, BAND), BAND, FREQ))
        env += initial[v, None] * weight * (interp(global_shape, BAND, FREQ) - seen)
        lvl = lvl + 0.45 * np.clip(data[:, 102] + vd.sl - lvl, -9.0, 9.0)
        out.log_env[v] = env + DB * (lvl - rms_db(env))[:, None]
        weak = ((0.8 * bap[:, 0] + 0.2 * bap[:, 1] > 0.31) & (lvl < vd.sl - 6.0)) | ((lvl < vd.sl - 18.0) & (bap[:, 0] > 0.14))
        out.voiced[v] = ~weak
        out.f0_hz[v] = np.where(weak, 0.0, f0)

    # --- Remainder of MandarinVoice.convert (identical unvoiced, accent, contrast, dynamics) ---
    phonation(utt, out, speaker.pitch_hz)
    speaker.unvoiced.apply(src, out)
    f0_all = out.f0_hz
    f0_all *= np.exp2(_accent(utt, out, vd.hz) * a.tone / 12.0)
    f0_all[out.voiced] = np.clip(f0_all[out.voiced], 59.0, 490.0)
    uv = ~src.voiced
    lvl_all = rms_db(out.log_env)
    tgt = shape(out.log_env)
    wt = gf(0.9 * stop + 0.17 * obs, 0.92).clip(0, 1) * a.protect
    band_uv = np.interp(FREQ, [0, 420, 1300, 3800, 6500, 10500], [0.2, 0.35, 0.8, 1.0, 1.0, 0.4])
    tgt[uv] += wt[uv, None] * band_uv * (shape(src.log_env[uv]) - tgt[uv])
    rise = gf(stop * uv * np.clip((rms_db(src.log_env) + 52.0) / 12.0, 0.0, 1.0), 0.72)
    lvl_all += rise * a.release + sib * uv * a.sibilant
    tgt += a.contrast * (tgt - gf(tgt, 5.0, axis=1))
    lvl_all += np.clip((lvl_all + 24.0) / 7.0, -2.0, 1.5) * a.dynamics
    out.log_env[:] = tgt + DB * (lvl_all - rms_db(tgt))[:, None]
    out.bap[out.voiced, :3] = np.clip(out.bap[out.voiced, :3] + a.breath * np.array([0.6, 1.0, 1.0]), 0.004, 0.70)
    if a.calibrate:
        vm = out.voiced
        scale = 1.0 + a.calibrate * (speaker.excursion - 1.0)
        f0_all[vm] = np.clip(vd.hz * (f0_all[vm] / vd.hz) ** scale, 60.0, 490.0)
    close_voicing(out, lvl_all, a.closure)
    if restore_amt > 0.0:
        ev.restore_level(src, out, amount=restore_amt)
    return out
