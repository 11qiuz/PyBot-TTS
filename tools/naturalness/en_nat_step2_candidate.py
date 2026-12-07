"""Step 2: Pure-Text 0.0 MB English Naturalness Candidate (Fit, Dev Eval & Blind Pack).

Strictly ZERO neural network weights (`0.0 MB` ML) at runtime. Fits 4 linear
Ridge regression tables offline on the completely disjoint ARCTIC training set
(`aew`, `clb`, `jmk`, `ksp` x 24 `train` utterances = 96 utterances; 0 overlap
with `bdl`/`rms` or `dev`/`test`/`judge`/`DEV_KEYS`):

  1. Cohesive duration log-ratios (zero-meaned per sentence to honor `speed`).
  2. Cohesive intra-sentence relative F0 residual (`3` phases/phone, zero-medianed
     to honor `pitch_shift_st`, `pitch_range`, and `clone_f0`).
  3. Cohesive intra-sentence relative loudness (`energy_delta`, `3` phases/phone,
     zero-medianed).
  4. De-globalized full-phone contextual spectral shape (`5` phases/phone x `32`
     Mel-DCT dims `c1..c32`), zero-centered per utterance & voicing class so global
     speaker LTAS stays unchanged (`~0.0 dB` shift) and `bap`/`voiced` stay untouched.

Run (with `pybot-eval-site` for Whisper WER + ECAPA SpkSim diagnostics):
    PYTHONPATH = D:\\ZaWu\\PyBotTTS\\PyBot-TTS;D:\\ZaWu\\PyBotTTS\\.venvs\\pybot-eval-site
    D:\\Anaconda\\python.exe -X utf8 -B -m tools.naturalness.en_nat_step2_candidate
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from time import perf_counter
from typing import Any
from unittest.mock import patch

import numpy as np
import soundfile as sf

from exp_20_pybot_larynx import EXP_DIR, HOP, REPO_ROOT, SR
from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import mel_frames
from exp_20_pybot_larynx.clone.probe_english_envelope import exchange_envelope, log_level
from exp_20_pybot_larynx.clone.probe_paired_timbre import visible_wave
from exp_20_pybot_larynx.clone.profile import (
    extract_clone_profile_from_wavs,
    log_env_to_mel_dct,
    mel_dct_to_log_env,
)
from exp_20_pybot_larynx.crossling.en_frontend_v2 import plan_en_v2
from exp_20_pybot_larynx.crossling.en_stage10_renderer import is_stage10_en_ready
from exp_20_pybot_larynx.larynx.synth import LarynxControl, retime
from exp_20_pybot_larynx.multilingual.schema import PhoneEvent, lookup_ipa_info
from exp_v5_eval.metrics import check_wav_sanity
from pybot_webui.engine import LarynxStudioEngine

from .en_nat_step1 import (
    DEV_KEYS,
    RULER_AUDIO,
    RULER_MANIFEST,
    STUDIO_SEED,
    build_phone_events_for_spans,
    log_frame_level,
)
from .m14_data import (
    EN_FIT_SPEAKERS,
    PAIRED,
    Case,
    ReferenceAlignmentError,
    analyze,
    arctic_case,
    corpus,
    normalized,
    reference_spans,
)
from .m14_probe import DB_PER_NEPER, _time_map, equalized_wavs, load_aligner, put_on_clock, wave_metrics
from .m15_lj_data import write_json

OUT = EXP_DIR / "samples" / "en_nat_step2"
MODEL_PATH = OUT / "en_nat_step2_model.npz"

N_PHASE_SHAPE = 5
N_PHASE_PROS = 3
N_SHAPE = 32
N_SCALARS_SHAPE = 4
N_SCALARS_PROS = 4

RIDGE_DUR = 16.0
RIDGE_F0 = 20.0
RIDGE_ENERGY = 20.0
RIDGE_SHAPE = 24.0

SHAPE_STRENGTH = 0.85
SHAPE_CAP_DB = 4.2
ENERGY_STRENGTH = 0.75
ENERGY_CAP_NP = 0.75
F0_STRENGTH = 0.85
F0_CAP_ST = 3.5
DUR_STRENGTH = 0.85
DUR_CAP_LOG = 0.38

BLIND_ARMS: tuple[str, ...] = ("Base", "Cand_env", "Cand_joint")
BLIND_LETTERS: tuple[str, ...] = ("A", "B", "C")
BLIND_SEED = 20261209


@dataclass
class LinearTable:
    """Pure NumPy Ridge parameter table (`beta`: `[n_phases, n_scalars + n_terms, out_dim]`)."""

    terms: dict[str, int]
    beta: np.ndarray
    n_scalars: int

    def predict(self, term_list: tuple[str, ...], scalars: np.ndarray) -> np.ndarray:
        out = np.einsum("s,pso->po", scalars, self.beta[:, : self.n_scalars, :])
        ids = [self.terms[t] + self.n_scalars for t in term_list if t in self.terms]
        if ids:
            out = out + self.beta[:, ids, :].sum(axis=1)
        return out


@dataclass
class Step2Model:
    """Complete frozen Step 2 pure-text parameter bundle (0.0 MB neural nets)."""

    dur_table: LinearTable
    f0_table: LinearTable
    energy_table: LinearTable
    shape_table: LinearTable

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, np.ndarray] = {}
        for prefix, tbl in (
            ("dur", self.dur_table),
            ("f0", self.f0_table),
            ("energy", self.energy_table),
            ("shape", self.shape_table),
        ):
            payload[f"{prefix}_terms"] = np.array(list(tbl.terms.keys()), dtype=str)
            payload[f"{prefix}_beta"] = np.asarray(tbl.beta, dtype=np.float32)
            payload[f"{prefix}_n_scalars"] = np.array([tbl.n_scalars], dtype=np.int32)
        np.savez_compressed(path, **payload)

    @classmethod
    def load(cls, path: Path) -> Step2Model:
        with np.load(path, allow_pickle=False) as d:
            tables = {}
            for prefix in ("dur", "f0", "energy", "shape"):
                keys = [str(k) for k in d[f"{prefix}_terms"].tolist()]
                terms = {k: i for i, k in enumerate(keys)}
                beta = np.asarray(d[f"{prefix}_beta"], dtype=np.float64)
                n_scalars = int(d[f"{prefix}_n_scalars"][0])
                tables[prefix] = LinearTable(terms=terms, beta=beta, n_scalars=n_scalars)
        return cls(
            dur_table=tables["dur"],
            f0_table=tables["f0"],
            energy_table=tables["energy"],
            shape_table=tables["shape"],
        )


def _linguistic_context(
    phones: list[dict[str, Any]],
    events: list[PhoneEvent],
    i: int,
    dur_fr: int,
    voiced_frac: float,
    is_question: bool,
) -> tuple[tuple[str, ...], tuple[str, ...], np.ndarray, np.ndarray]:
    """Extract discrete linguistic terms & scalar features purely from `plan_en_v2` + duration."""
    ev = events[i]
    info = lookup_ipa_info(ev.ipa)
    manner = info.manner
    place = info.place
    n_ev = len(events)
    ph = phones[i] if i < len(phones) else {}

    prev_ev = events[i - 1] if i > 0 else None
    next_ev = events[i + 1] if i + 1 < n_ev else None
    p_touch = prev_ev is not None and (prev_ev.end_fr == ev.start_fr or ev.start_fr - prev_ev.end_fr < 4)
    n_touch = next_ev is not None and (ev.end_fr == next_ev.start_fr or next_ev.start_fr - ev.end_fr < 4)
    prev_art = lookup_ipa_info(prev_ev.ipa).art_class if p_touch else 0
    next_art = lookup_ipa_info(next_ev.ipa).art_class if n_touch else 0
    prev_man = lookup_ipa_info(prev_ev.ipa).manner if p_touch else "sil"
    next_man = lookup_ipa_info(next_ev.ipa).manner if n_touch else "sil"

    stress = str(ph.get("stress") if ph.get("stress") is not None else "none")
    w_stress = str(ph.get("word_stress", 0))
    is_func = bool(ph.get("is_func", ev.is_func_word))
    w_init = bool(ph.get("is_word_initial", False))
    w_fin = bool(ph.get("is_word_final", False))
    p_fin = bool(ph.get("is_phrase_final", ev.is_phrase_final))
    u_fin = bool(ph.get("is_utterance_final", i == n_ev - 1))
    in_p_fin_w = bool(ph.get("is_in_phrase_final_word", False))
    clen = int(ph.get("cluster_len", 1))
    wpos = "init" if w_init else ("fin" if w_fin else "mid")
    v_cls = "V" if voiced_frac >= 0.5 else "U"
    q_tag = "Q" if is_question else "S"
    pos_utt = float(i + 0.5) / float(max(1, n_ev))

    shape_terms = (
        f"ipa/{ev.ipa}",
        f"allo/{ev.allophone}",
        f"man/{manner}",
        f"plc/{place}",
        f"vc/{v_cls}",
        f"prev/{manner}/{prev_art}",
        f"next/{manner}/{next_art}",
        f"bi_p/{ev.ipa}/{prev_art}",
        f"bi_n/{ev.ipa}/{next_art}",
        f"st/{ev.ipa}/{stress}",
        f"mst/{manner}/{stress}",
        f"wp/{ev.ipa}/{wpos}",
        f"mwp/{manner}/{wpos}",
        f"pf/{manner}/{p_fin}",
        f"fn/{manner}/{is_func}",
        f"ifn/{ev.ipa}/{is_func}",
    )
    pros_terms = (
        f"q/{q_tag}",
        f"qpf/{q_tag}/{p_fin}",
        f"quf/{q_tag}/{u_fin}",
        f"ipa/{ev.ipa}",
        f"man/{manner}",
        f"pman/{manner}/{prev_man}",
        f"nman/{manner}/{next_man}",
        f"st/{manner}/{stress}",
        f"wst/{manner}/{w_stress}",
        f"fn/{manner}/{is_func}",
        f"wi/{manner}/{w_init}",
        f"wf/{manner}/{w_fin}",
        f"pf/{manner}/{p_fin}",
        f"uf/{manner}/{u_fin}",
        f"ipfw/{manner}/{in_p_fin_w}",
        f"cl/{manner}/{min(3, clen)}",
    )
    log_dur = float(np.clip(np.log(max(dur_fr, 1) / 16.0), -1.8, 1.8))
    scalars_shape = np.array([1.0, log_dur, pos_utt - 0.5, voiced_frac - 0.5], dtype=np.float64)
    scalars_pros = np.array([1.0, pos_utt - 0.5, (pos_utt - 0.5) ** 2, log_dur], dtype=np.float64)
    return shape_terms, pros_terms, scalars_shape, scalars_pros


def _fit_table(
    obs_terms: list[tuple[str, ...]],
    obs_scalars: list[np.ndarray],
    obs_y: list[np.ndarray],
    obs_w: list[np.ndarray],
    *,
    ridge: float,
    n_scalars: int,
) -> LinearTable:
    vocab = {t: i for i, t in enumerate(sorted({t for ts in obs_terms for t in ts}))}
    n_obs = len(obs_terms)
    x = np.zeros((n_obs, n_scalars + len(vocab)), dtype=np.float64)
    for idx, (ts, sc) in enumerate(zip(obs_terms, obs_scalars)):
        x[idx, :n_scalars] = sc
        cols = [vocab[t] + n_scalars for t in ts]
        if cols:
            x[idx, cols] = 1.0
    y = np.stack(obs_y, axis=0)   # [N, P, D]
    w = np.stack(obs_w, axis=0)   # [N, P]
    n_p = y.shape[1]
    eye = np.eye(x.shape[1], dtype=np.float64)
    eye[0, 0] = 0.05  # tiny regularization on bias column
    penalty = ridge * eye
    betas = []
    for p in range(n_p):
        xtw = x.T * w[:, p]
        betas.append(np.linalg.solve(xtw @ x + penalty, xtw @ y[:, p, :]))
    return LinearTable(terms=vocab, beta=np.stack(betas, axis=0), n_scalars=n_scalars)


def verify_zero_leakage_splits(split_data: dict[str, Any]) -> None:
    """Assert fitting speakers and texts are strictly disjoint from BDL/RMS/dev/test/judge."""
    ids = split_data["ids"]
    if set(EN_FIT_SPEAKERS) & {"bdl", "rms"}:
        raise AssertionError("Training speakers overlap with BDL/RMS")
    texts = split_data["texts"]
    tr_norm = {normalized(texts[u]) for u in ids["train"]}
    tr_enr_norm = {normalized(texts[u]) for u in ids["train_enroll"]}
    held_norm = (
        {normalized(texts[u]) for u in ids["dev"]}
        | {normalized(texts[u]) for u in ids["test"]}
        | {normalized(texts[u]) for u in ids["judge"]}
    )
    if tr_norm & held_norm:
        raise AssertionError("Training texts overlap dev/test/judge texts")
    if tr_enr_norm & held_norm:
        raise AssertionError("Train enrollment texts overlap heldout texts")
    mf = json.loads(RULER_MANIFEST.read_text(encoding="utf-8"))
    dev_norm = {normalized(t["text"]) for t in mf["trials"] if t["key"] in DEV_KEYS}
    if tr_norm & dev_norm:
        raise AssertionError("Training texts overlap Step 1 BDL DEV_KEYS")


def _render_studio_base(eng: LarynxStudioEngine, text: str, profile_id: str) -> tuple[LarynxControl, list[Any], bool]:
    from pybot_webui import crossling as _cw
    real_s10 = _cw.build_stage10_en_control
    s10_hits = 0
    cap: dict[str, Any] = {}

    def _s10_spy(*a, **kw):
        nonlocal s10_hits
        s10_hits += 1
        return real_s10(*a, **kw)

    def _tap(ctrl_in, spans):
        cap["ctrl"] = ctrl_in.copy()
        cap["spans"] = list(spans)
        return ctrl_in.copy()

    with patch.object(_cw, "build_stage10_en_control", _s10_spy):
        eng.synthesize_segment(
            text,
            {
                "engine_mode": "studio",
                "clone_profile_id": profile_id,
                "clone_f0": True,
                "clone_rate": False,
                "seed": STUDIO_SEED,
            },
            english_phone_transform=_tap,
        )
    return cap["ctrl"], cap["spans"], (s10_hits == 1 and len(cap["spans"]) > 0)


def fit_step2_model(
    *,
    out_dir: Path = OUT,
    log=print,
) -> tuple[Step2Model, dict[str, Any]]:
    """Fit Step 2 Ridge tables on 96 disjoint ARCTIC utterances (`aew, clb, jmk, ksp`)."""
    if not is_stage10_en_ready():
        raise RuntimeError("Stage 10 English assets are required")

    split_data = json.loads((PAIRED / "split.json").read_text(encoding="utf-8"))
    verify_zero_leakage_splits(split_data)

    eng = LarynxStudioEngine()
    eng.ensure_ready()
    data = corpus()
    aligner = load_aligner(data)

    train_uids = list(split_data["ids"]["train"])
    enroll_uids = list(split_data["ids"]["train_enroll"])
    texts = split_data["texts"]

    dur_terms_l, dur_sc_l, dur_y_l, dur_w_l = [], [], [], []
    pros_terms_l, pros_sc_l, f0_y_l, f0_w_l, en_y_l, en_w_l = [], [], [], [], [], []
    shp_terms_l, shp_sc_l, shp_y_l, shp_w_l = [], [], [], []
    align_failures: list[dict[str, Any]] = []
    n_fitted_utts = 0

    t0 = perf_counter()
    for spk in EN_FIT_SPEAKERS:
        ref_paths = [PAIRED / "wav" / spk / f"{u}.wav" for u in enroll_uids]
        prof = extract_clone_profile_from_wavs(ref_paths, name=spk, profile_id=f"step2_fit_{spk}")
        with eng._clone_lock:
            eng._clone_profiles[f"step2_fit_{spk}"] = prof

        for uid in train_uids:
            text = str(texts[uid])
            case = arctic_case(spk, uid, text)
            base_ctrl, spans, s10_ok = _render_studio_base(eng, text, f"step2_fit_{spk}")
            if not s10_ok:
                raise RuntimeError(f"Expected Stage 10 for {case.key}")
            ir = plan_en_v2(text)
            phones = ir["phones"]
            is_q = bool(ir.get("is_question", False))
            base_sp = np.asarray([(int(s.start), int(s.end)) for s in spans], dtype=int)
            events, ev_meta = build_phone_events_for_spans(text, spans)
            if not ev_meta["v2_ipa_exact_match"]:
                phones = [{} for _ in events]

            real_wave, real_ctrl = analyze(case)
            try:
                real_sp = reference_spans(case, data, aligner, real_wave, real_ctrl, events, force_align=True)
            except ReferenceAlignmentError as err:
                align_failures.append({"key": case.key, "error": str(err)})
                continue

            # Map real controls onto REAL clock & BASE retimed clock cleanly
            retimed_base = put_on_clock(base_ctrl, base_sp, real_ctrl, real_sp)
            n_r = len(real_ctrl.voiced)
            speech = np.zeros(n_r, dtype=bool)
            for a, b in real_sp:
                speech[a:b] = True
            r_lvl = log_frame_level(real_ctrl.log_env)
            thresh = np.percentile(r_lvl[speech], 90) - 34.0 / DB_PER_NEPER
            active = speech & (real_ctrl.voiced | (r_lvl > thresh))
            matched = active & (real_ctrl.voiced == retimed_base.voiced)
            if int(np.sum(matched)) < 20:
                align_failures.append({"key": case.key, "error": "too_few_matched_frames"})
                continue

            # 1) Duration log-ratio target (utterance centered -> captures relative lengthening/shortening)
            d_base = np.maximum(1.0, base_sp[:, 1] - base_sp[:, 0]).astype(np.float64)
            d_real = np.maximum(1.0, real_sp[:, 1] - real_sp[:, 0]).astype(np.float64)
            log_dur_ratio = np.log(d_real / d_base)
            log_dur_ratio -= float(np.mean(log_dur_ratio))

            # 2) Relative F0 contour residual (semitones)
            v_both = active & real_ctrl.voiced & retimed_base.voiced & (real_ctrl.f0_hz > 40.0) & (retimed_base.f0_hz > 40.0)
            has_f0 = int(np.sum(v_both)) >= 8
            f0_res_st = np.zeros(n_r, dtype=np.float64)
            if has_f0:
                rel_r = 12.0 * (np.log2(real_ctrl.f0_hz[v_both]) - float(np.median(np.log2(real_ctrl.f0_hz[v_both]))))
                rel_b = 12.0 * (np.log2(retimed_base.f0_hz[v_both]) - float(np.median(np.log2(retimed_base.f0_hz[v_both]))))
                f0_res_st[v_both] = np.clip(rel_r - rel_b, -5.0, 5.0)
                f0_res_st[v_both] -= float(np.median(f0_res_st[v_both]))

            # 3) Relative energy residual (nepers)
            en_res = (log_frame_level(real_ctrl.log_env) - log_frame_level(retimed_base.log_env))
            en_res[matched] -= float(np.median(en_res[matched]))
            en_res = np.clip(en_res, -1.2, 1.2)

            # 4) De-globalized spectral shape residual in 32-dim Mel-DCT (c1..c32)
            delta = real_ctrl.log_env - retimed_base.log_env
            ds = delta - delta.mean(axis=1, keepdims=True)
            noglob = np.zeros_like(ds)
            for v_cls in (True, False):
                tk = matched & (real_ctrl.voiced == v_cls)
                if np.any(tk):
                    noglob[tk] = ds[tk] - np.mean(ds[tk], axis=0, keepdims=True)
            mel_shape = log_env_to_mel_dct(noglob, n_dim=N_SHAPE + 1, sr=SR)[:, 1:]

            # Extract per-phone observations on `real_sp` (duration uses `base_sp` length feature)
            for i, (ev, (ba, bb), (ra, rb)) in enumerate(zip(events, base_sp, real_sp)):
                v_frac = float(np.mean(real_ctrl.voiced[ra:rb])) if rb > ra else 0.0
                sh_t, pr_t, sc_sh, sc_pr = _linguistic_context(phones, events, i, int(bb - ba), v_frac, is_q)

                dur_terms_l.append(pr_t)
                dur_sc_l.append(sc_pr)
                dur_y_l.append(np.array([[np.clip(log_dur_ratio[i], -0.8, 0.8)]], dtype=np.float64))
                dur_w_l.append(np.array([1.0], dtype=np.float64))

                # 3-phase F0 & Energy
                len_r = max(1, rb - ra)
                ph3 = ((np.arange(len_r) + 0.5) * N_PHASE_PROS / len_r).astype(int)
                ph3 = np.clip(ph3, 0, N_PHASE_PROS - 1)
                y_f0 = np.zeros((N_PHASE_PROS, 1), dtype=np.float64)
                w_f0 = np.zeros(N_PHASE_PROS, dtype=np.float64)
                y_en = np.zeros((N_PHASE_PROS, 1), dtype=np.float64)
                w_en = np.zeros(N_PHASE_PROS, dtype=np.float64)
                for p3 in range(N_PHASE_PROS):
                    if has_f0:
                        u_f = (ph3 == p3) & v_both[ra:rb]
                        if np.any(u_f):
                            y_f0[p3, 0] = float(np.mean(f0_res_st[ra:rb][u_f]))
                            w_f0[p3] = min(1.0, float(np.sum(u_f)) / 2.0)
                    u_e = (ph3 == p3) & matched[ra:rb]
                    if np.any(u_e):
                        y_en[p3, 0] = float(np.mean(en_res[ra:rb][u_e]))
                        w_en[p3] = min(1.0, float(np.sum(u_e)) / 2.0)
                pros_terms_l.append(pr_t)
                pros_sc_l.append(sc_pr)
                f0_y_l.append(y_f0)
                f0_w_l.append(w_f0)
                en_y_l.append(y_en)
                en_w_l.append(w_en)

                # 5-phase Mel-DCT shape
                if int(np.sum(matched[ra:rb])) >= 3:
                    ph5 = ((np.arange(len_r) + 0.5) * N_PHASE_SHAPE / len_r).astype(int)
                    ph5 = np.clip(ph5, 0, N_PHASE_SHAPE - 1)
                    y_sh = np.zeros((N_PHASE_SHAPE, N_SHAPE), dtype=np.float64)
                    w_sh = np.zeros(N_PHASE_SHAPE, dtype=np.float64)
                    for p5 in range(N_PHASE_SHAPE):
                        u_s = (ph5 == p5) & matched[ra:rb]
                        if np.any(u_s):
                            y_sh[p5] = np.mean(mel_shape[ra:rb][u_s], axis=0)
                            w_sh[p5] = min(1.0, float(np.sum(u_s)) / 2.0)
                    shp_terms_l.append(sh_t)
                    shp_sc_l.append(sc_sh)
                    shp_y_l.append(y_sh)
                    shp_w_l.append(w_sh)

            n_fitted_utts += 1

    log(f"[Step2-Fit] Fitted {n_fitted_utts}/96 ARCTIC clips in {perf_counter() - t0:.1f}s (align_failures={len(align_failures)})", flush=True)
    if len(align_failures) > 9:
        raise RuntimeError(f"Too many ARCTIC training alignment failures: {len(align_failures)}/96")

    dur_tbl = _fit_table(dur_terms_l, dur_sc_l, dur_y_l, dur_w_l, ridge=RIDGE_DUR, n_scalars=N_SCALARS_PROS)
    f0_tbl = _fit_table(pros_terms_l, pros_sc_l, f0_y_l, f0_w_l, ridge=RIDGE_F0, n_scalars=N_SCALARS_PROS)
    en_tbl = _fit_table(pros_terms_l, pros_sc_l, en_y_l, en_w_l, ridge=RIDGE_ENERGY, n_scalars=N_SCALARS_PROS)
    shp_tbl = _fit_table(shp_terms_l, shp_sc_l, shp_y_l, shp_w_l, ridge=RIDGE_SHAPE, n_scalars=N_SCALARS_SHAPE)
    model = Step2Model(dur_table=dur_tbl, f0_table=f0_tbl, energy_table=en_tbl, shape_table=shp_tbl)

    out_dir.mkdir(parents=True, exist_ok=True)
    model_path = out_dir / "en_nat_step2_model.npz"
    model.save(model_path)
    meta = {
        "schema": "en-nat-step2-model-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "runtime_neural_weights_mb": 0.0,
        "model_npz": str(model_path),
        "model_size_kb": round(model_path.stat().st_size / 1024.0, 2),
        "model_sha256": sha256(model_path.read_bytes()).hexdigest(),
        "train_speakers": list(EN_FIT_SPEAKERS),
        "n_train_utterances_target": len(EN_FIT_SPEAKERS) * len(train_uids),
        "n_train_utterances_fitted": n_fitted_utts,
        "alignment_failures": align_failures,
        "n_phone_obs_pros": len(dur_terms_l),
        "n_phone_obs_shape": len(shp_terms_l),
        "vocab_sizes": {
            "dur": len(dur_tbl.terms),
            "f0": len(f0_tbl.terms),
            "energy": len(en_tbl.terms),
            "shape": len(shp_tbl.terms),
        },
        "hyperparams": {
            "n_shape_dims": N_SHAPE,
            "n_phase_shape": N_PHASE_SHAPE,
            "n_phase_pros": N_PHASE_PROS,
            "shape_strength": SHAPE_STRENGTH,
            "shape_cap_db": SHAPE_CAP_DB,
            "energy_strength": ENERGY_STRENGTH,
            "f0_strength": F0_STRENGTH,
            "dur_strength": DUR_STRENGTH,
        },
    }
    write_json(out_dir / "model_meta.json", meta)
    return model, meta


def make_step2_phone_transform(
    text: str,
    model: Step2Model,
    *,
    mode: str = "joint",
    diag_out: dict[str, Any] | None = None,
):
    """Build Stage 10 `english_phone_transform(mod_ctrl, phone_spans)` purely from text + frozen tables."""
    if mode not in ("base", "env", "joint"):
        raise ValueError(f"Unsupported Step 2 mode={mode!r}")

    def _transform(ctrl_in: LarynxControl, phone_spans: list[Any]) -> LarynxControl:
        if mode == "base" or not phone_spans:
            if diag_out is not None:
                diag_out.update({"mode": mode, "global_ltas_shift_db": 0.0, "shape_rms_db": 0.0})
            return ctrl_in.copy()

        ir = plan_en_v2(text)
        phones = ir["phones"]
        is_q = bool(ir.get("is_question", False))
        events, ev_meta = build_phone_events_for_spans(text, phone_spans)
        if not ev_meta["v2_ipa_exact_match"]:
            phones = [{} for _ in events]

        old_sp = np.asarray([(int(s.start), int(s.end)) for s in phone_spans], dtype=int)
        n_orig = len(ctrl_in.voiced)

        # Optional Step A (joint mode): cohesive duration retiming (zero-meaned to honor user `speed`!)
        if mode == "joint" and len(events) >= 2:
            raw_durs = np.maximum(1, old_sp[:, 1] - old_sp[:, 0]).astype(np.float64)
            log_ratios = np.zeros(len(events), dtype=np.float64)
            for i in range(len(events)):
                a, b = int(old_sp[i, 0]), int(old_sp[i, 1])
                v_frac = float(np.mean(ctrl_in.voiced[a:b])) if b > a else 0.0
                _, pr_t, _, sc_pr = _linguistic_context(phones, events, i, int(b - a), v_frac, is_q)
                log_ratios[i] = float(model.dur_table.predict(pr_t, sc_pr)[0, 0]) * DUR_STRENGTH
            log_ratios -= float(np.mean(log_ratios))
            log_ratios = np.clip(log_ratios, -DUR_CAP_LOG, DUR_CAP_LOG)
            new_durs = np.maximum(2, np.rint(raw_durs * np.exp(log_ratios)).astype(int))
            # Scale slightly if integer rounding shifted total speech frames so overall rate stays exact
            scale = float(np.sum(raw_durs)) / float(max(1, np.sum(new_durs)))
            if abs(scale - 1.0) > 0.02:
                new_durs = np.maximum(2, np.rint(new_durs * scale).astype(int))

            gaps = [max(0, int(old_sp[i + 1, 0]) - int(old_sp[i, 1])) for i in range(len(events) - 1)]
            lead_in = max(0, int(old_sp[0, 0]))
            tail = max(0, n_orig - int(old_sp[-1, 1]))
            new_sp = np.zeros_like(old_sp)
            cur = lead_in
            for i in range(len(events)):
                new_sp[i, 0] = cur
                cur += int(new_durs[i])
                new_sp[i, 1] = cur
                if i < len(gaps):
                    cur += gaps[i]
            n_new = cur + tail
            pos, covered = _time_map(n_new, n_orig, new_sp, old_sp)
            work = retime(ctrl_in, pos, n_new * HOP)
            work.voiced[~covered] = False
            work.f0_hz[~covered] = 0.0
            work.log_env[~covered] = -16.0
            work.bap[~covered] = 0.995
            spans_work = new_sp
        else:
            work = ctrl_in.copy()
            work.n_samples = len(work.voiced) * HOP
            spans_work = old_sp

        n_fr = len(work.voiced)
        speech_mask = np.zeros(n_fr, dtype=bool)
        for a, b in spans_work:
            speech_mask[max(0, int(a)) : min(n_fr, int(b))] = True

        # Optional Step B (joint mode): cohesive relative F0 residual (zero-medianed to honor user F0!)
        if mode == "joint":
            f0_track = np.zeros(n_fr, dtype=np.float64)
            f0_w = np.zeros(n_fr, dtype=np.float64)
            c3 = (np.arange(N_PHASE_PROS) + 0.5) / float(N_PHASE_PROS)
            for i in range(len(events)):
                a, b = int(spans_work[i, 0]), int(spans_work[i, 1])
                length = b - a
                if length < 3:
                    continue
                v_frac = float(np.mean(work.voiced[a:b]))
                _, pr_t, _, sc_pr = _linguistic_context(phones, events, i, length, v_frac, is_q)
                knots_f0 = model.f0_table.predict(pr_t, sc_pr)[:, 0]
                ph = (np.arange(length) + 0.5) / float(length)
                steps = np.arange(length)
                win = np.minimum(np.minimum(steps, steps[::-1]) / 1.5, 1.0)
                f0_track[a:b] = np.interp(ph, c3, knots_f0) * win * F0_STRENGTH
                f0_w[a:b] = win
            vm = speech_mask & work.voiced & (work.f0_hz > 40.0) & (f0_w > 0.0)
            if np.any(vm):
                df0 = np.clip(f0_track[vm], -F0_CAP_ST, F0_CAP_ST)
                df0 -= float(np.median(df0))
                work.f0_hz[vm] = np.clip(work.f0_hz[vm] * (2.0 ** (df0 / 12.0)), 55.0, 480.0)

        # Step C (both `env` & `joint`): 5-phase Mel-DCT spectral shape (de-globalized) + energy_delta
        shp_res = np.zeros((n_fr, N_SHAPE), dtype=np.float64)
        en_res = np.zeros(n_fr, dtype=np.float64)
        fade = np.zeros(n_fr, dtype=np.float64)
        c5 = (np.arange(N_PHASE_SHAPE) + 0.5) / float(N_PHASE_SHAPE)
        c3 = (np.arange(N_PHASE_PROS) + 0.5) / float(N_PHASE_PROS)
        for i in range(len(events)):
            a, b = int(spans_work[i, 0]), int(spans_work[i, 1])
            length = b - a
            if length < 3:
                continue
            v_frac = float(np.mean(work.voiced[a:b]))
            sh_t, pr_t, sc_sh, sc_pr = _linguistic_context(phones, events, i, length, v_frac, is_q)
            knots_sh = model.shape_table.predict(sh_t, sc_sh)
            knots_en = model.energy_table.predict(pr_t, sc_pr)[:, 0]
            ph = (np.arange(length) + 0.5) / float(length)
            steps = np.arange(length)
            win = np.minimum(np.minimum(steps, steps[::-1]) / 1.5, 1.0)
            shp_res[a:b] = np.column_stack([np.interp(ph, c5, k) for k in knots_sh.T])
            en_res[a:b] = np.interp(ph, c3, knots_en)
            fade[a:b] = win

        edited = fade > 0.0
        global_shift_db = 0.0
        shape_rms_db = 0.0
        if np.any(edited):
            # Subtract global voiced & unvoiced means so speaker static LTAS is preserved (0.0 dB shift)
            for v_cls in (True, False):
                tk = edited & (work.voiced == v_cls)
                if np.any(tk):
                    shp_res[tk] -= np.average(shp_res[tk], axis=0, weights=fade[tk])[None, :]

            mel_delta = np.column_stack((np.zeros(int(np.sum(edited)), dtype=np.float64), shp_res[edited]))
            env_delta = mel_dct_to_log_env(mel_delta, n_bins=work.log_env.shape[1], sr=SR)
            freq = np.fft.rfftfreq(work.n_fft, 1.0 / SR)
            env_delta *= np.clip((8500.0 - freq) / 1000.0, 0.0, 1.0)[None, :]
            rms = np.sqrt(np.mean(env_delta ** 2, axis=1))
            cap_np = SHAPE_CAP_DB / DB_PER_NEPER
            env_delta *= np.minimum(1.0, cap_np / np.maximum(rms, 1e-9))[:, None]

            old_env = work.log_env[edited]
            target_env = np.clip(old_env + env_delta * (fade[edited] * SHAPE_STRENGTH)[:, None], -16.0, 5.0)
            target_env += log_level(old_env) - log_level(target_env)

            # Apply zero-median predicted intra-sentence relative energy
            e_shift = np.clip(en_res[edited] * ENERGY_STRENGTH, -ENERGY_CAP_NP, ENERGY_CAP_NP)
            e_shift -= float(np.median(e_shift))
            target_env = np.clip(target_env + (fade[edited] * e_shift)[:, None], -16.0, 5.0)
            pre_v = work.log_env[edited & work.voiced]
            work.log_env[edited] = target_env

            post_v = work.log_env[edited & work.voiced]
            if len(post_v) > 0:
                g_d = np.mean(post_v - pre_v, axis=0)
                g_d -= np.mean(g_d)
                global_shift_db = round(float(np.sqrt(np.mean(g_d ** 2)) * DB_PER_NEPER), 4)
            shape_rms_db = round(float(np.sqrt(np.mean(((target_env - old_env) * DB_PER_NEPER) ** 2))), 3)

        if diag_out is not None:
            diag_out.update({
                "mode": mode,
                "n_frames_in": n_orig,
                "n_frames_out": n_fr,
                "global_ltas_shift_db": global_shift_db,
                "shape_rms_db": shape_rms_db,
            })
        return work

    return _transform


def _encode_wav_b64(wav_path: Path) -> str:
    return base64.b64encode(wav_path.read_bytes()).decode("ascii")


def build_step2_dev_html(items: list[dict[str, Any]], out_html: Path) -> None:
    """Write standalone 3-way A/B/C blind listening page for the 10 BDL dev sentences."""
    payload = {
        "schema": "en-nat-step2-dev-blind-v1",
        "options": list(BLIND_LETTERS),
        "cases": [
            {
                "id": it["blind_id"],
                "text": it["text"],
                "audio": {opt: _encode_wav_b64(Path(it["wav_paths"][opt])) for opt in BLIND_LETTERS},
            }
            for it in items
        ],
    }
    html = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PyBotTTS 纯英文自然度第 2 步 · BDL 10 句纯文本候选盲听</title>
<style>
:root{color-scheme:dark;--bg:#11171a;--card:#1a2428;--line:#32444a;--ink:#eef3f2;--muted:#a8bab8;--mint:#8de2c9}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.6 "Microsoft YaHei",system-ui,sans-serif}
main{max-width:960px;margin:auto;padding:28px 18px 60px}h1{margin:0 0 8px;font-size:23px}
.intro{color:var(--muted);margin:0 0 16px}
.toolbar{display:flex;gap:12px;align-items:center;margin-bottom:18px;flex-wrap:wrap}
button,select,input{color:var(--ink);background:var(--bg);border:1px solid var(--line);border-radius:7px;font:inherit;padding:6px 11px}
button{cursor:pointer}button:hover{border-color:var(--mint)}button[aria-pressed=true],.export{background:var(--mint);color:#122420;border-color:var(--mint);font-weight:600}
article{margin:16px 0;padding:18px;border:1px solid var(--line);border-radius:12px;background:var(--card)}
.meta{color:var(--muted);font-size:13px;margin:0 0 4px}h2{margin:0 0 12px;font-size:19px}
.btns{display:flex;gap:8px;flex-wrap:wrap;margin:8px 0}
audio{display:block;width:min(100%,540px);margin:10px 0}
.eval{display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-top:8px}
.eval input{flex:1 1 240px}
</style>
</head>
<body>
<main>
<h1>纯英文自然度第 2 步：BDL 开发集 10 句纯文本候选盲听（A / B / C）</h1>
<p class="intro">每句含 A / B / C 三个匿名版本（已按句做 -20 dBFS 同响度对齐；仅用新文本和已冻结参数表生成）。请盲听选出最自然版本，以及与最差版本之间的可听差距。</p>
<div class="toolbar">
  <button class="export" id="exportBtn" type="button">导出第 2 步试听 JSON</button>
  <span id="prog" class="intro"></span>
</div>
<div id="list"></div>
</main>
<script id="pack" type="application/json">__PACK__</script>
<script>
const pack = JSON.parse(document.querySelector('#pack').textContent);
const storeKey = 'PyBotTTS:en_nat_step2:dev_blind_v1';
let saved = {};
try { saved = JSON.parse(localStorage.getItem(storeKey) || '{}'); } catch {}
const listEl = document.querySelector('#list');
const progEl = document.querySelector('#prog');
let activeAudio = null;

function persist() {
  try { localStorage.setItem(storeKey, JSON.stringify(saved)); } catch {}
  const done = pack.cases.filter(c => (saved[c.id]?.best || '') !== '').length;
  progEl.textContent = `已评价 ${done} / ${pack.cases.length} 句`;
}

for (const item of pack.cases) {
  const card = document.createElement('article');
  const rec = saved[item.id] ??= { best: '', worst: '', ranking: '', heard: [], notes: '' };
  const pMeta = document.createElement('p');
  pMeta.className = 'meta';
  pMeta.textContent = `开发句 ${item.id}`;
  const h = document.createElement('h2');
  h.textContent = item.text;
  h.lang = 'en';

  const player = document.createElement('audio');
  player.controls = true;
  player.preload = 'none';
  player.addEventListener('play', () => {
    if (activeAudio && activeAudio !== player) activeAudio.pause();
    activeAudio = player;
  });

  const btns = document.createElement('div');
  btns.className = 'btns';
  const btnMap = new Map();
  for (const opt of pack.options) {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = `版本 ${opt}`;
    b.addEventListener('click', () => {
      for (const [k, el] of btnMap) el.setAttribute('aria-pressed', String(k === opt));
      if (!rec.heard.includes(opt)) { rec.heard.push(opt); persist(); }
      player.src = 'data:audio/wav;base64,' + item.audio[opt];
      player.play().catch(() => {});
    });
    btns.append(b);
    btnMap.set(opt, b);
  }

  const evalRow = document.createElement('div');
  evalRow.className = 'eval';
  const sel = document.createElement('select');
  sel.add(new Option('最自然？', ''));
  for (const opt of pack.options) sel.add(new Option(`版本 ${opt}`, opt));
  sel.add(new Option('三版差不多 / 分不出', 'tie'));
  sel.value = rec.best || '';
  sel.addEventListener('change', () => { rec.best = sel.value; persist(); });

  const selW = document.createElement('select');
  selW.add(new Option('最合成 / 最生硬？', ''));
  for (const opt of pack.options) selW.add(new Option(`版本 ${opt}`, opt));
  selW.add(new Option('都差不多', 'none'));
  selW.value = rec.worst || '';
  selW.addEventListener('change', () => { rec.worst = selW.value; persist(); });

  const rank = document.createElement('input');
  rank.placeholder = '排序如 C>B>A（选填）';
  rank.value = rec.ranking || '';
  rank.addEventListener('input', () => { rec.ranking = rank.value; persist(); });

  const note = document.createElement('input');
  note.placeholder = '备注：清晰度、停顿连贯性、像不像同一音色';
  note.value = rec.notes || '';
  note.addEventListener('input', () => { rec.notes = note.value; persist(); });

  evalRow.append(sel, selW, rank, note);
  card.append(pMeta, h, btns, player, evalRow);
  listEl.append(card);
}
persist();

document.querySelector('#exportBtn').addEventListener('click', () => {
  const blob = new Blob([JSON.stringify({ schema: pack.schema, answers: saved }, null, 2)], { type: 'application/json' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'en_nat_step2_dev_answers.json';
  a.click();
});
</script>
</body>
</html>
"""
    raw_json = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
    out_html.write_text(html.replace("__PACK__", raw_json), encoding="utf-8")


def _controls_match(a: LarynxControl, b: LarynxControl) -> bool:
    return bool(
        np.array_equal(a.log_env, b.log_env)
        and np.array_equal(a.f0_hz, b.f0_hz)
        and np.array_equal(a.bap, b.bap)
        and np.array_equal(a.voiced, b.voiced)
    )


def evaluate_dev_bdl(
    model: Step2Model,
    *,
    out_dir: Path = OUT,
    run_asr_judge: bool = True,
    log=print,
) -> dict[str, Any]:
    """Evaluate `Base`, `Cand_env`, `Cand_joint` on 10 BDL dev sentences + controllability + blind pack."""
    mf = json.loads(RULER_MANIFEST.read_text(encoding="utf-8"))
    by_key = {str(t["key"]): t for t in mf["trials"]}
    bdl_enroll = [REPO_ROOT / p for p in mf["enrollment"]["bdl"]]
    bdl_prof = extract_clone_profile_from_wavs(bdl_enroll, name="bdl_dev", profile_id="en_nat_step2_bdl")

    eng = LarynxStudioEngine()
    eng.ensure_ready()
    with eng._clone_lock:
        eng._clone_profiles["en_nat_step2_bdl"] = bdl_prof

    from pybot_webui import crossling as _cw
    real_s10 = _cw.build_stage10_en_control
    real_render = eng._render_larynx_v2

    def _synth_arm(text: str, mode: str, extra_params: dict[str, Any] | None = None):
        s10_hits = 0
        captured_in: list[LarynxControl] = []
        captured_voc: list[LarynxControl] = []
        diag_d: dict[str, Any] = {}
        xform = make_step2_phone_transform(text, model, mode=mode, diag_out=diag_d)

        def _s10_spy(*a, **kw):
            nonlocal s10_hits
            s10_hits += 1
            return real_s10(*a, **kw)

        def _render_spy(control, **kw):
            captured_voc.append(control.copy())
            return real_render(control, **kw)

        def _wrapped(c_in, spans):
            res = xform(c_in, spans)
            captured_in.append(res.copy())
            return res

        vp_d = {
            "engine_mode": "studio",
            "clone_profile_id": "en_nat_step2_bdl",
            "clone_f0": True,
            "clone_rate": False,
            "seed": STUDIO_SEED,
        }
        if extra_params:
            vp_d.update(extra_params)

        with patch.object(_cw, "build_stage10_en_control", _s10_spy), patch.object(eng, "_render_larynx_v2", _render_spy):
            clip = eng.synthesize_segment(text, vp_d, english_phone_transform=_wrapped)
        if not (s10_hits == 1 and len(captured_voc) == 1 and len(captured_in) == 1 and _controls_match(captured_voc[0], captured_in[0])):
            raise RuntimeError(f"Stage10/vocoder verification failed for {mode}")
        return clip, diag_d

    audio_dir = out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(BLIND_SEED)

    rows: list[dict[str, Any]] = []
    blind_items: list[dict[str, Any]] = []
    blind_key: dict[str, Any] = {}
    judge_items: list[dict[str, Any]] = []

    for s_idx, key in enumerate(DEV_KEYS, start=1):
        trial = by_key[key]
        text = str(trial["text"])
        human_mel = mel_frames(visible_wave(sf.read(REPO_ROOT / trial["human"], dtype="float64")[0]), SR)
        f5_mel = mel_frames(visible_wave(sf.read(RULER_AUDIO / key / "f5.flac", dtype="float64")[0]), SR)

        sounds: dict[str, np.ndarray] = {}
        arm_diags: dict[str, dict[str, Any]] = {}
        mode_map = {"Base": "base", "Cand_env": "env", "Cand_joint": "joint"}
        for arm, mode in mode_map.items():
            clip, dg = _synth_arm(text, mode)
            sounds[arm] = clip.samples
            arm_diags[arm] = dg

        tmp_eq = out_dir / "_tmp_eq" / key
        eq_db = equalized_wavs(tmp_eq, sounds, target_db=-20.0)

        blind_id = f"p{s_idx:02d}"
        perm = [BLIND_ARMS[i] for i in rng.permutation(len(BLIND_ARMS))]
        wav_paths: dict[str, str] = {}
        opt_to_arm: dict[str, str] = {}
        mel_vs_human: dict[str, float] = {}
        mel_vs_f5: dict[str, float] = {}
        sanity: dict[str, bool] = {}

        for opt, arm in zip(BLIND_LETTERS, perm):
            src_w = tmp_eq / f"{arm}.wav"
            dst_w = audio_dir / f"{blind_id}_opt{opt}.wav"
            dst_w.write_bytes(src_w.read_bytes())
            src_w.unlink()
            wav_paths[opt] = str(dst_w)
            opt_to_arm[opt] = arm

            w_arr, _ = sf.read(dst_w, dtype="float64")
            sanity[arm] = bool(check_wav_sanity(w_arr, SR)["ok"])
            mel_vs_human[arm] = round(float(wave_metrics(w_arr, human_mel)["mel_lsd_db"]), 3)
            mel_vs_f5[arm] = round(float(wave_metrics(w_arr, f5_mel)["mel_lsd_db"]), 3)
            judge_items.append({
                "id": f"{arm}__{key}",
                "wav": str(dst_w),
                "lang": "en",
                "text": text,
                "speaker": "bdl",
                "kind": "synth",
                "pipeline": arm,
            })
        tmp_eq.rmdir()

        rows.append({
            "blind_id": blind_id,
            "key": key,
            "text": text,
            "durations_s": {a: round(len(sounds[a]) / float(SR), 3) for a in BLIND_ARMS},
            "cand_env_diag": arm_diags["Cand_env"],
            "cand_joint_diag": arm_diags["Cand_joint"],
            "mel_lsd_vs_human_db": mel_vs_human,
            "mel_lsd_vs_f5_db": mel_vs_f5,
            "equalized_level_dbfs": round(eq_db, 3),
            "wav_sanity_ok": sanity,
        })
        blind_items.append({"blind_id": blind_id, "key": key, "text": text, "wav_paths": wav_paths})
        blind_key[blind_id] = {"key": key, "text": text, "mapping": opt_to_arm}
        log(
            f"[Step2-Dev] {blind_id} ({key}): mel_lsd_vs_f5={mel_vs_f5} "
            f"ltas_shift={arm_diags['Cand_joint']['global_ltas_shift_db']}dB",
            flush=True,
        )

    tmp_root = out_dir / "_tmp_eq"
    if tmp_root.is_dir():
        tmp_root.rmdir()

    # Controllability regression on `Cand_joint` (`bdl_a0051` + `bdl_a0223`)
    ctrl_checks: list[dict[str, Any]] = []
    for key in ("bdl_a0051", "bdl_a0223"):
        txt = str(by_key[key]["text"])
        c_s085, _ = _synth_arm(txt, "joint", {"speed": 0.85})
        c_s100, _ = _synth_arm(txt, "joint", {"speed": 1.00})
        c_s120, _ = _synth_arm(txt, "joint", {"speed": 1.20})
        c_p060, _ = _synth_arm(txt, "joint", {"pause_scale": 0.60})
        c_p160, _ = _synth_arm(txt, "joint", {"pause_scale": 1.60})
        c_pm3, _ = _synth_arm(txt, "joint", {"pitch_shift_st": -3.0})
        c_pp3, _ = _synth_arm(txt, "joint", {"pitch_shift_st": 3.0})
        c_pr07, _ = _synth_arm(txt, "joint", {"pitch_range": 0.70})
        c_pr13, _ = _synth_arm(txt, "joint", {"pitch_range": 1.30})

        speed_ok = c_s085.duration_s > c_s100.duration_s > c_s120.duration_s
        pause_ok = c_p160.duration_s > c_p060.duration_s
        shift_st = 12.0 * float(np.log2(c_pp3.f0_median_hz / max(1.0, c_pm3.f0_median_hz)))
        pitch_ok = (c_pm3.f0_median_hz < c_s100.f0_median_hz < c_pp3.f0_median_hz) and (5.0 <= shift_st <= 7.0)
        # Check F0 IQR spread via f0_median/samples or direct mod_ctrl std
        # Measure F0 range responsiveness by directly checking rendered F0 std from `_synth_arm` isn't exposed; use pitch estimator via analyze!
        from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env
        _, f_lo, v_lo, _ = analyze_true_harmonic_env(c_pr07.samples, bap_scale=1.0)
        _, f_hi, v_hi, _ = analyze_true_harmonic_env(c_pr13.samples, bap_scale=1.0)
        iqr_lo = float(np.percentile(12.0 * np.log2(f_lo[v_lo & (f_lo > 40)]), 75) - np.percentile(12.0 * np.log2(f_lo[v_lo & (f_lo > 40)]), 25))
        iqr_hi = float(np.percentile(12.0 * np.log2(f_hi[v_hi & (f_hi > 40)]), 75) - np.percentile(12.0 * np.log2(f_hi[v_hi & (f_hi > 40)]), 25))
        range_ok = iqr_hi > iqr_lo

        ctrl_checks.append({
            "key": key,
            "speed_durs_s": [round(c_s085.duration_s, 3), round(c_s100.duration_s, 3), round(c_s120.duration_s, 3)],
            "speed_ok": speed_ok,
            "pause_durs_s": [round(c_p060.duration_s, 3), round(c_p160.duration_s, 3)],
            "pause_ok": pause_ok,
            "pitch_shift_meds_hz": [round(c_pm3.f0_median_hz, 2), round(c_s100.f0_median_hz, 2), round(c_pp3.f0_median_hz, 2)],
            "pitch_shift_span_st": round(shift_st, 2),
            "pitch_shift_ok": pitch_ok,
            "pitch_range_iqr_st": [round(iqr_lo, 2), round(iqr_hi, 2)],
            "pitch_range_ok": range_ok,
        })

    # JudgeModels Whisper WER + ECAPA SpkSim (inside temp dir, zero persistent files)
    judge_summary: dict[str, Any] = {}
    if run_asr_judge:
        from tools.judge.judge_cli import run_judge
        with tempfile.TemporaryDirectory(prefix="pybot_step2_judge_") as td:
            td_p = Path(td)
            j_mf = td_p / "step2_manifest.json"
            j_out = td_p / "step2_judge.json"
            j_mf.write_text(
                json.dumps({
                    "schema": 1,
                    "references": {"bdl": [str(p) for p in bdl_enroll]},
                    "items": judge_items,
                }, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            log(f"[Step2-Judge] Running Whisper + ECAPA on {len(judge_items)} dev renders...", flush=True)
            scored = run_judge(j_mf, j_out)
            for arm in BLIND_ARMS:
                arows = [r for r in scored["items"] if r["pipeline"] == arm]
                judge_summary[arm] = {
                    "n": len(arows),
                    "wer": round(float(np.mean([r["asr_error"] for r in arows])), 4),
                    "spk_sim": round(float(np.mean([r["spk_sim"] for r in arows if r.get("spk_sim") is not None])), 4),
                    "worst_items": [
                        {"id": r["id"], "wer": r["asr_error"], "asr": r["asr_text"]}
                        for r in sorted(arows, key=lambda x: -x["asr_error"])[:3]
                        if r["asr_error"] > 0.0
                    ],
                }

    out_html = out_dir / "listen_dev_blind.html"
    build_step2_dev_html(blind_items, out_html)

    mean_vs_f5 = {a: round(float(np.mean([r["mel_lsd_vs_f5_db"][a] for r in rows])), 3) for a in BLIND_ARMS}
    mean_vs_hum = {a: round(float(np.mean([r["mel_lsd_vs_human_db"][a] for r in rows])), 3) for a in BLIND_ARMS}
    all_ctrl_ok = all(
        c["speed_ok"] and c["pause_ok"] and c["pitch_shift_ok"] and c["pitch_range_ok"]
        for c in ctrl_checks
    )
    eval_out = {
        "schema": "en-nat-step2-dev-eval-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "rerun_command": r"D:\Anaconda\python.exe -X utf8 -B -m tools.naturalness.en_nat_step2_candidate",
        "runtime_neural_weights_mb": 0.0,
        "n_dev_sentences": len(rows),
        "mean_mel_lsd_vs_f5_db": mean_vs_f5,
        "mean_mel_lsd_vs_human_db": mean_vs_hum,
        "judge_whisper_ecapa": judge_summary,
        "controllability_checks": ctrl_checks,
        "all_controllability_passed": all_ctrl_ok,
        "rows": rows,
    }
    manifest_out = {
        "schema": "en-nat-step2-manifest-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "arms": list(BLIND_ARMS),
        "dev_keys": list(DEV_KEYS),
        "listen_html": str(out_html),
        "items": blind_items,
    }
    write_json(out_dir / "dev_eval.json", eval_out)
    write_json(out_dir / "manifest.json", manifest_out)
    write_json(out_dir / "blind_key.json", {"schema": "en-nat-step2-blind-key-v1", "items": blind_key})
    return eval_out


def main() -> None:
    ap = argparse.ArgumentParser(description="Step 2: Pure-Text 0.0 MB English Naturalness Candidate.")
    ap.add_argument("--stage", choices=("fit", "eval", "all"), default="all")
    ap.add_argument("--out-dir", type=Path, default=OUT)
    ap.add_argument("--skip-judge", action="store_true")
    args = ap.parse_args()

    model: Step2Model
    if args.stage in ("fit", "all"):
        model, meta = fit_step2_model(out_dir=args.out_dir)
        print(f"[Step2-FitDone] n={meta['n_train_utterances_fitted']} size={meta['model_size_kb']}KB", flush=True)
    else:
        model = Step2Model.load(args.out_dir / "en_nat_step2_model.npz")

    if args.stage in ("eval", "all"):
        ev = evaluate_dev_bdl(model, out_dir=args.out_dir, run_asr_judge=(not args.skip_judge))
        print(
            f"[Step2-EvalDone] mean_vs_f5={ev['mean_mel_lsd_vs_f5_db']} "
            f"mean_vs_hum={ev['mean_mel_lsd_vs_human_db']} "
            f"judge={ev['judge_whisper_ecapa']} ctrl_ok={ev['all_controllability_passed']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
