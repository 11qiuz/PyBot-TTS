"""Stage P9 Phase 3B: 0.0 MB Coupled `(Mel64 + F0_st + Dur + vp + BAP)` Exemplar Bank & Renderer.

Offline prototype under `tools/naturalness/` (zero edits to runtime `exp_20_pybot_larynx/`).
Evaluates incremental fixes (`V0 -> V1 -> V2 -> V3 -> V4 -> V5`) against `L3` ceiling
with ECAPA + CAM++ + Whisper CER.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace as dc_replace
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from exp_20_pybot_larynx import HOP, N_BAP, N_BINS, REPO_ROOT, SR
from exp_20_pybot_larynx.acoustics.build_knowledge import _bin_segment
from exp_20_pybot_larynx.acoustics.knowledge import _interp_phase_bins
from exp_20_pybot_larynx.acoustics.knowledge_stage5 import _interp_phase_bins_cubic
from exp_20_pybot_larynx.clone.profile import VoiceCloneProfile, log_env_to_mel_dct, mel_dct_to_log_env
from exp_20_pybot_larynx.expressive import parse_expressive_text
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from exp_20_pybot_larynx.multilingual.build_zhen_multiregister_bases import (
    _raw_rec_to_analyzed,
    _worker_init_threads,
)
from exp_20_pybot_larynx.multilingual.native_rules import (
    IPACoarticulationAndSwitchRule,
    IPANasalAntiresonanceRule,
    IPAObstruentCrispnessRule,
)
from exp_20_pybot_larynx.multilingual.renderer import _parse_language_runs, register_default_frontends
from exp_20_pybot_larynx.multilingual.schema import (
    UNIVERSAL_VOICELESS_OBSTRUENTS,
    PhoneEvent,
    classify_universal_art_class,
    get_language_frontend,
    lookup_ipa_info,
    normalize_prosody_tag,
    strip_allophone_suffix,
)
from exp_v10_g2p_and_align.landmark_aligner import score_token_purity
from exp_v11_align_gmm.gmm_hmm_aligner import _train_and_align_gmm

from .en_nat_step1 import STUDIO_SEED
from .m15_lj_data import read_json, write_json
from .zh_nat_p6_bank import _read_24k_pcm, _safe_analyze_zh_utt_task, load_p6_zh_eval_texts
from .zh_p9_bank_batch import F5_BANKS_DIR
from .zh_p9_ceiling_ladder import _ScoringRig, _write_pcm24
from .zh_p9_heldout import MANIFEST_PATH, OUT_ROOT

N_PHASE_BINS = 7
N_MEL_DIM = 64
K_MAX = 40
_BIN_CENTERS_7 = (np.arange(N_PHASE_BINS, dtype=np.float64) + 0.5) / float(N_PHASE_BINS)

P3B_CACHE_DIR = OUT_ROOT / "p3b_cache"
P3B_WAV_DIR = OUT_ROOT / "p3b_wavs"
P3A_WAV_DIR = OUT_ROOT / "p3a_diag_wavs"
GATE_DIR = REPO_ROOT / "docs" / "gates" / "zh_nat_p9"

W_MODES: tuple[str, ...] = (
    "W1_clean_mel64",
    "W2_safe_dur",
    "W3_f0_hybrid_strict",
    "W4_f0_speaker_strict",
    "W5_w4_gentle_vp",
)
X_MODES: tuple[str, ...] = (
    "X1_pure_mel64_dur",
    "X2_spk_macro_micro_f0",
    "X3_spk_f0_blend40",
    "X4_x3_gentle_vp",
)
Y_MODES: tuple[str, ...] = (
    "Y1_v3_medoid_safedur",
    "Y2_y1_f0_cal_micro",
    "Y3_y1_f0_hybrid_varnorm",
    "Y3b_f0_hybrid70_varnorm",
    "Y4_y3_nucleus_vp",
)
COUPLED_MODES: tuple[str, ...] = (
    "V1_mel64_exemplars",
    "V2_plus_coupled_dur",
    "V3_plus_coupled_f0",
    "V4_plus_vp_gate",
    "V5_coupled_seam",
) + W_MODES + X_MODES + Y_MODES
ALL_EVAL_ARMS: tuple[str, ...] = ("V0_L4_base",) + COUPLED_MODES + ("B0_L3_base",)


def _canon_pk(lang: str, raw_name: str) -> str:
    clean = strip_allophone_suffix(str(raw_name))
    return f"{lang}:{clean}"


def build_coupled_cache_for_target(
    tgt: str,
    records: Sequence[dict[str, Any]],
    *,
    f5_dir: Path,
    f0_hint: float,
    out_dir: Path = P3B_CACHE_DIR,
    max_utts: int = 500,
    workers: int = 8,
    force: bool = False,
    log=print,
) -> dict[str, Any]:
    """Analyze & GMM-align up to `max_utts` F5 recordings and cache 7-bin coupled tokens."""
    out_dir.mkdir(parents=True, exist_ok=True)
    npz_p = out_dir / f"{tgt}_coupled_n{max_utts}.npz"
    meta_p = out_dir / f"{tgt}_coupled_n{max_utts}.json"
    if not force and npz_p.is_file() and meta_p.is_file():
        return read_json(meta_p)

    use_recs = [r for r in records if r.get("sanity_ok", True)][: int(max_utts)]
    ana_tasks: list[tuple[str, str, str, float, str, np.ndarray, None]] = []
    for r in use_recs:
        wp = f5_dir / str(r["wav"])
        if not wp.is_file():
            continue
        try:
            arr24, _ = _read_24k_pcm(wp)
        except Exception:
            continue
        if len(arr24) < int(0.35 * SR):
            continue
        ana_tasks.append((str(r["id"]), tgt, "zh", float(f0_hint), str(r["text"]).strip(), arr24, None))

    if len(ana_tasks) < 30:
        raise RuntimeError(f"Too few valid utterances ({len(ana_tasks)}) for {tgt}")

    log(f"[P9-P3B-Cache] Analyzing {len(ana_tasks)} utts for {tgt} (f0_hint={f0_hint:.1f}Hz, workers={workers})...", flush=True)
    if int(workers) > 1 and len(ana_tasks) >= 8:
        with ProcessPoolExecutor(max_workers=int(workers), initializer=_worker_init_threads) as ex:
            raw_recs = [r for r in ex.map(_safe_analyze_zh_utt_task, ana_tasks, chunksize=12) if r is not None]
    else:
        raw_recs = [r for r in (_safe_analyze_zh_utt_task(t) for t in ana_tasks) if r is not None]

    recs = [_raw_rec_to_analyzed(r) for r in raw_recs]
    warped_recs = [
        {
            "id": str(rec["id"]),
            "raw_id": str(rec["id"]),
            "speaker": str(rec["speaker"]),
            "wav": rec["wav"],
            "feats": rec["feats"],
            "bap6": rec["bap6"],
            "ipas": rec["ipas"],
            "plan_phones": rec["plan_phones"],
        }
        for rec in recs
    ]
    gmm, bounds_map = _train_and_align_gmm(warped_recs, n_em=4, sr=SR, hop=HOP)
    del gmm

    f0_medians: list[float] = []
    amp_medians: list[float] = []
    vfr_list: list[float] = []
    for rec in recs:
        fe = rec["feats"]
        vm = fe.voiced & (fe.f0_hz > 45.0)
        vfr_list.append(float(np.mean(vm)))
        if np.any(vm):
            f0_medians.append(float(np.median(fe.f0_hz[vm])))
            amp_medians.append(float(np.median(np.mean(fe.log_env[vm, 1:257], axis=1))))
    spk_f0_med = float(np.median(f0_medians)) if f0_medians else float(f0_hint)
    ref_log_amp = float(np.median(amp_medians)) if amp_medians else -4.6
    spk_vfr = float(np.mean(vfr_list)) if vfr_list else 0.55

    mel64_l: list[np.ndarray] = []
    bap_l: list[np.ndarray] = []
    vp_l: list[np.ndarray] = []
    f0_st_l: list[np.ndarray] = []
    f0_med_st_l: list[float] = []
    dur_ms_l: list[float] = []
    purity_l: list[bool] = []
    pk_l: list[str] = []
    ipa_l: list[str] = []
    ptag_l: list[int] = []
    prev_pk_l: list[str] = []
    next_pk_l: list[str] = []
    prev_cls_l: list[int] = []
    next_cls_l: list[int] = []
    pos_id_l: list[int] = []
    sw_prev_l: list[bool] = []
    sw_next_l: list[bool] = []
    pf_l: list[bool] = []
    utt_idx_l: list[int] = []
    phone_idx_l: list[int] = []

    for u_idx, wrec in enumerate(warped_recs):
        bnds = bounds_map.get(wrec["id"])
        if not bnds:
            continue
        phones_plan = wrec["plan_phones"]
        if len(bnds) != len(phones_plan):
            continue
        wav = np.asarray(wrec["wav"], dtype=np.float64)
        fe = wrec["feats"]
        log_env = np.asarray(fe.log_env, dtype=np.float64)
        f0_hz = np.asarray(fe.f0_hz, dtype=np.float64)
        voiced = np.asarray(fe.voiced, dtype=bool)
        bap6 = np.asarray(wrec["bap6"], dtype=np.float64)
        n_fr = len(log_env)
        vm_u = voiced & (f0_hz > 45.0)
        utt_log_ref = float(np.median(np.mean(log_env[vm_u, 1:257], axis=1))) if np.any(vm_u) else ref_log_amp
        mel64_utt = log_env_to_mel_dct(log_env - utt_log_ref, n_dim=N_MEL_DIM, sr=SR)

        n_p = len(phones_plan)
        for i, (ph, (ps, _pm, pe)) in enumerate(zip(phones_plan, bnds)):
            ps_i = max(0, min(n_fr - 1, int(ps)))
            pe_i = max(ps_i + 1, min(n_fr, int(pe)))
            ipa = strip_allophone_suffix(str(ph["ipa"]))
            allo = str(ph.get("allophone") or ipa)
            pk = _canon_pk("zh", allo)

            seg_w = wav[ps_i * HOP : min(len(wav), pe_i * HOP)]
            purity_ok, _, _ = score_token_purity(ipa, log_env[ps_i:pe_i], voiced[ps_i:pe_i], seg_w, sr=SR, hop=HOP)
            dur_ms = float((pe_i - ps_i) * HOP * 1000.0 / SR)

            prev_ph = phones_plan[i - 1] if i > 0 else None
            next_ph = phones_plan[i + 1] if i + 1 < n_p else None
            p_prev = float(prev_ph["pause_after_ms"]) if prev_ph is not None else 999.0
            p_after = 999.0 if next_ph is None else float(ph["pause_after_ms"])
            prev_pk = "sil" if (prev_ph is None or p_prev >= 25.0) else _canon_pk("zh", str(prev_ph.get("allophone") or prev_ph.get("ipa")))
            next_pk = "sil" if (next_ph is None or p_after >= 25.0) else _canon_pk("zh", str(next_ph.get("allophone") or next_ph.get("ipa")))
            prev_c = int(classify_universal_art_class(prev_pk))
            next_c = int(classify_universal_art_class(next_pk))
            pos_id = 0 if prev_c == 0 else (2 if next_c == 0 else 1)

            f0_seg = f0_hz[ps_i:pe_i]
            vm_seg = voiced[ps_i:pe_i] & (f0_seg > 45.0)
            if np.any(vm_seg):
                st_raw = 12.0 * np.log2(np.where(vm_seg, f0_seg, spk_f0_med) / spk_f0_med)
                if not np.all(vm_seg):
                    iv = np.flatnonzero(vm_seg)
                    st_raw = np.interp(np.arange(len(f0_seg)), iv, st_raw[iv])
                f0_7 = _bin_segment(st_raw, N_PHASE_BINS).astype(np.float16)
                f0_m = float(np.median(12.0 * np.log2(f0_seg[vm_seg] / spk_f0_med)))
            else:
                f0_7 = np.zeros(N_PHASE_BINS, dtype=np.float16)
                f0_m = 0.0

            mel_7 = _bin_segment(mel64_utt[ps_i:pe_i], N_PHASE_BINS).astype(np.float16)
            bap_7 = np.clip(_bin_segment(bap6[ps_i:pe_i], N_PHASE_BINS), 0.004, 0.995).astype(np.float16)
            vp_7 = _bin_segment(voiced[ps_i:pe_i].astype(np.float64), N_PHASE_BINS).astype(np.float16)

            mel64_l.append(mel_7)
            bap_l.append(bap_7)
            vp_l.append(vp_7)
            f0_st_l.append(f0_7)
            f0_med_st_l.append(f0_m)
            dur_ms_l.append(dur_ms)
            purity_l.append(bool(purity_ok))
            pk_l.append(pk)
            ipa_l.append(ipa)
            ptag_l.append(int(normalize_prosody_tag("zh", ph["stress"], ipa)))
            prev_pk_l.append(prev_pk)
            next_pk_l.append(next_pk)
            prev_cls_l.append(prev_c)
            next_cls_l.append(next_c)
            pos_id_l.append(pos_id)
            sw_prev_l.append(bool(prev_ph is not None and p_prev < 20.0 and prev_ph["word_idx"] == ph["word_idx"]))
            sw_next_l.append(bool(next_ph is not None and p_after < 20.0 and next_ph["word_idx"] == ph["word_idx"]))
            pf_l.append(bool(p_after >= 100.0))
            utt_idx_l.append(int(u_idx))
            phone_idx_l.append(int(ph["phone_idx"]))

    np.savez_compressed(
        npz_p,
        mel64=np.stack(mel64_l, axis=0),
        bap=np.stack(bap_l, axis=0),
        vp=np.stack(vp_l, axis=0),
        f0_st=np.stack(f0_st_l, axis=0),
        f0_med_st=np.asarray(f0_med_st_l, dtype=np.float32),
        dur_ms=np.asarray(dur_ms_l, dtype=np.float32),
        purity_ok=np.asarray(purity_l, dtype=bool),
        pk=np.asarray(pk_l, dtype=str),
        base_ipa=np.asarray(ipa_l, dtype=str),
        ptag=np.asarray(ptag_l, dtype=np.int16),
        prev_pk=np.asarray(prev_pk_l, dtype=str),
        next_pk=np.asarray(next_pk_l, dtype=str),
        prev_cls=np.asarray(prev_cls_l, dtype=np.int16),
        next_cls=np.asarray(next_cls_l, dtype=np.int16),
        pos_id=np.asarray(pos_id_l, dtype=np.int16),
        same_word_prev=np.asarray(sw_prev_l, dtype=bool),
        same_word_next=np.asarray(sw_next_l, dtype=bool),
        is_phrase_final=np.asarray(pf_l, dtype=bool),
        utt_idx=np.asarray(utt_idx_l, dtype=np.int32),
        phone_idx=np.asarray(phone_idx_l, dtype=np.int32),
        spk_f0_med_hz=np.asarray(spk_f0_med, dtype=np.float64),
        ref_log_amp=np.asarray(ref_log_amp, dtype=np.float64),
        spk_vfr=np.asarray(spk_vfr, dtype=np.float64),
    )
    meta = {
        "schema": "zh-nat-p9-p3b-coupled-cache-v1",
        "target": tgt,
        "n_utts_used": len(warped_recs),
        "n_tokens": len(dur_ms_l),
        "n_pure_tokens": int(sum(purity_l)),
        "spk_f0_med_hz": round(spk_f0_med, 2),
        "ref_log_amp": round(ref_log_amp, 4),
        "spk_vfr": round(spk_vfr, 4),
        "npz_path": str(npz_p),
    }
    write_json(meta_p, meta)
    log(f"[P9-P3B-Cache-Done] {tgt}: utts={len(warped_recs)} tokens={len(dur_ms_l)} pure={meta['n_pure_tokens']} f0={spk_f0_med:.1f}Hz vfr={spk_vfr:.3f}", flush=True)
    return meta


class CoupledBank:
    """In-memory index over a target's 7-bin coupled `(Mel64, F0_st, Dur, vp, BAP)` exemplars."""

    def __init__(self, npz_path: Path) -> None:
        with np.load(npz_path, allow_pickle=False) as d:
            self.mel64 = np.asarray(d["mel64"], dtype=np.float64)
            self.bap = np.asarray(d["bap"], dtype=np.float64)
            self.vp = np.asarray(d["vp"], dtype=np.float64)
            self.f0_st = np.asarray(d["f0_st"], dtype=np.float64)
            self.f0_med_st = np.asarray(d["f0_med_st"], dtype=np.float64)
            self.dur_ms = np.asarray(d["dur_ms"], dtype=np.float64)
            self.purity_ok = np.asarray(d["purity_ok"], dtype=bool)
            self.pk = np.asarray(d["pk"], dtype=str)
            self.base_ipa = np.asarray(d["base_ipa"], dtype=str)
            self.ptag = np.asarray(d["ptag"], dtype=np.int32)
            self.prev_pk = np.asarray(d["prev_pk"], dtype=str)
            self.next_pk = np.asarray(d["next_pk"], dtype=str)
            self.prev_cls = np.asarray(d["prev_cls"], dtype=np.int32)
            self.next_cls = np.asarray(d["next_cls"], dtype=np.int32)
            self.pos_id = np.asarray(d["pos_id"], dtype=np.int32)
            self.sw_prev = np.asarray(d["same_word_prev"], dtype=bool)
            self.sw_next = np.asarray(d["same_word_next"], dtype=bool)
            self.pf = np.asarray(d["is_phrase_final"], dtype=bool)
            self.utt_idx = np.asarray(d["utt_idx"], dtype=np.int32)
            self.phone_idx = np.asarray(d["phone_idx"], dtype=np.int32)
            self.spk_f0_med_hz = float(d["spk_f0_med_hz"])
            self.ref_log_amp = float(d["ref_log_amp"])
            self.spk_vfr = float(d["spk_vfr"])

        self.by_pk_ptag: dict[tuple[str, int], np.ndarray] = {}
        self.by_pk: dict[str, np.ndarray] = {}
        self.by_ipa: dict[str, np.ndarray] = {}
        g_pk_pt: dict[tuple[str, int], list[int]] = defaultdict(list)
        g_pk: dict[str, list[int]] = defaultdict(list)
        g_ipa: dict[str, list[int]] = defaultdict(list)
        dur_acc_ctx: dict[tuple[str, int, int], list[float]] = defaultdict(list)
        dur_acc_pk: dict[str, list[float]] = defaultdict(list)
        f0_acc: dict[tuple[int, int], list[np.ndarray]] = defaultdict(list)
        f0_acc_pf: dict[tuple[int, int, bool], list[np.ndarray]] = defaultdict(list)

        max_ph_by_utt: dict[int, int] = {}
        for i in range(len(self.dur_ms)):
            u_i = int(self.utt_idx[i])
            ph_i = int(self.phone_idx[i])
            if u_i not in max_ph_by_utt or ph_i > max_ph_by_utt[u_i]:
                max_ph_by_utt[u_i] = ph_i
        rel_pos = np.asarray(
            [float(self.phone_idx[i]) / float(max(1, max_ph_by_utt[int(self.utt_idx[i])])) for i in range(len(self.dur_ms))],
            dtype=np.float64,
        )
        pure_voiced = self.purity_ok & (np.mean(self.vp, axis=1) >= 0.35)
        if np.any(pure_voiced):
            overall_m = float(np.mean(self.f0_med_st[pure_voiced]))
            d3 = []
            for lo_r, hi_r in ((0.0, 0.33), (0.33, 0.67), (0.67, 1.01)):
                m_bin = pure_voiced & (rel_pos >= lo_r) & (rel_pos < hi_r)
                d3.append(float(np.mean(self.f0_med_st[m_bin])) - overall_m if np.any(m_bin) else 0.0)
            self.declin_3 = np.asarray(d3, dtype=np.float64)
        else:
            self.declin_3 = np.zeros(3, dtype=np.float64)
        decl_per_tok = np.interp(rel_pos, [0.167, 0.5, 0.833], self.declin_3)

        for i in range(len(self.dur_ms)):
            pk_i = str(self.pk[i])
            ipa_i = str(self.base_ipa[i])
            pt_i = int(self.ptag[i])
            pos_i = int(self.pos_id[i])
            g_pk_pt[(pk_i, pt_i)].append(i)
            g_pk[pk_i].append(i)
            g_ipa[ipa_i].append(i)
            if self.purity_ok[i]:
                dur_acc_ctx[(pk_i, pt_i, pos_i)].append(float(self.dur_ms[i]))
                dur_acc_pk[pk_i].append(float(self.dur_ms[i]))
                if float(np.mean(self.vp[i])) >= 0.35:
                    f0_acc[(pt_i, pos_i)].append(self.f0_st[i])
                    f0_acc_pf[(pt_i, pos_i, bool(self.pf[i]))].append(self.f0_st[i] - decl_per_tok[i])

        self.by_pk_ptag = {k: np.asarray(v, dtype=np.int32) for k, v in g_pk_pt.items()}
        self.by_pk = {k: np.asarray(v, dtype=np.int32) for k, v in g_pk.items()}
        self.by_ipa = {k: np.asarray(v, dtype=np.int32) for k, v in g_ipa.items()}
        self.dur_med_ctx = {k: float(np.median(v)) for k, v in dur_acc_ctx.items()}
        self.dur_med_pk = {k: float(np.median(v)) for k, v in dur_acc_pk.items()}
        self.f0_tpl = {k: np.mean(np.stack(v, axis=0), axis=0) for k, v in f0_acc.items()}
        self.f0_tpl_pf = {k: np.median(np.stack(v, axis=0), axis=0) for k, v in f0_acc_pf.items()}
        self.global_dur_med = float(np.median(self.dur_ms)) if len(self.dur_ms) else 75.0
        self.global_mel64 = np.median(self.mel64, axis=0)
        self.global_bap = np.median(self.bap, axis=0)

        pure_v_fin = self.purity_ok & (np.mean(self.vp, axis=1) >= 0.45) & (self.ptag >= 1)
        f0_vals = self.f0_st[pure_v_fin].reshape(-1) if np.any(pure_v_fin) else np.zeros(0, dtype=np.float64)
        f0_vals = f0_vals[np.abs(f0_vals) < 12.0]
        if len(f0_vals) >= 20:
            self.spk_f0_mean_st = float(np.mean(f0_vals))
            self.spk_f0_std_st = float(np.clip(np.std(f0_vals), 1.4, 4.5))
        else:
            self.spk_f0_mean_st = 0.0
            self.spk_f0_std_st = 2.5

        self.proto_mel64: dict[str, np.ndarray] = {}
        self.proto_bap: dict[str, np.ndarray] = {}
        self.mel_z = np.zeros(len(self.dur_ms), dtype=np.float64)
        for pk_k, idxs in self.by_pk.items():
            p_idxs = idxs[self.purity_ok[idxs]]
            use_idxs = p_idxs if len(p_idxs) >= 3 else idxs
            proto = np.median(self.mel64[use_idxs], axis=0)
            self.proto_mel64[pk_k] = proto
            self.proto_bap[pk_k] = np.median(self.bap[use_idxs], axis=0)
            dists = np.sqrt(np.mean((self.mel64[idxs, :, 1:32] - proto[None, :, 1:32]) ** 2, axis=(1, 2)))
            med_d = max(float(np.median(dists)), 0.25)
            self.mel_z[idxs] = dists / med_d

    def retrieve(self, pk: str, base_ipa: str, ptag: int) -> np.ndarray:
        exact = self.by_pk_ptag.get((pk, ptag))
        if exact is not None and int(np.sum(self.purity_ok[exact])) >= 3:
            return exact
        merged: list[np.ndarray] = [exact] if exact is not None else []
        pk_all = self.by_pk.get(pk)
        if pk_all is not None:
            merged.append(pk_all)
        elif base_ipa in self.by_ipa:
            merged.append(self.by_ipa[base_ipa])
        if not merged:
            return np.zeros(0, dtype=np.int32)
        return np.unique(np.concatenate(merged))

    def target_dur_ms(self, pk: str, ptag: int, pos_id: int, fallback_ms: float) -> float:
        if (pk, ptag, pos_id) in self.dur_med_ctx:
            return self.dur_med_ctx[(pk, ptag, pos_id)]
        if pk in self.dur_med_pk:
            return self.dur_med_pk[pk]
        return fallback_ms

    def target_f0_tpl(self, ptag: int, pos_id: int) -> np.ndarray:
        if (ptag, pos_id) in self.f0_tpl:
            return self.f0_tpl[(ptag, pos_id)]
        for k_pt, k_pos in self.f0_tpl:
            if k_pt == ptag:
                return self.f0_tpl[(k_pt, k_pos)]
        return np.zeros(N_PHASE_BINS, dtype=np.float64)

    def retrieve_pure(self, pk: str, base_ipa: str, ptag: int) -> np.ndarray:
        exact = self.by_pk_ptag.get((pk, ptag))
        if exact is not None:
            pure = exact[self.purity_ok[exact]]
            if len(pure) >= 3:
                return pure
        pk_all = self.by_pk.get(pk)
        if pk_all is not None:
            pure_pk = pk_all[self.purity_ok[pk_all]]
            if len(pure_pk) >= 3:
                return pure_pk
        return self.retrieve(pk, base_ipa, ptag)

    def target_f0_tpl_pf(self, ptag: int, pos_id: int, is_pf: bool) -> np.ndarray:
        if (ptag, pos_id, bool(is_pf)) in self.f0_tpl_pf:
            return self.f0_tpl_pf[(ptag, pos_id, bool(is_pf))]
        if (ptag, pos_id, not bool(is_pf)) in self.f0_tpl_pf:
            return self.f0_tpl_pf[(ptag, pos_id, not bool(is_pf))]
        return self.target_f0_tpl(ptag, pos_id)

    def declin_offset(self, u_clause: float) -> float:
        return float(np.interp(float(np.clip(u_clause, 0.0, 1.0)), [0.167, 0.5, 0.833], self.declin_3))


def _resample_1d(arr: np.ndarray, n_out: int, *, is_bool: bool = False) -> np.ndarray:
    if len(arr) == 0:
        return np.zeros(n_out, dtype=bool if is_bool else np.float64)
    if len(arr) == n_out:
        return arr.copy()
    src_t = np.linspace(0.0, 1.0, len(arr))
    dst_t = np.linspace(0.0, 1.0, n_out) if n_out > 1 else np.array([0.5])
    if is_bool:
        return np.interp(dst_t, src_t, arr.astype(np.float64)) >= 0.5
    return np.interp(dst_t, src_t, arr.astype(np.float64))


def _resample_fe_f0_voi(r_f0: np.ndarray, r_voi: np.ndarray, nf: int) -> tuple[np.ndarray, np.ndarray]:
    v_out = _resample_1d(r_voi, nf, is_bool=True)
    vm = r_voi & (r_f0 > 40.0)
    if not np.any(vm) or not np.any(v_out):
        return np.zeros(nf, dtype=np.float64), np.zeros(nf, dtype=bool)
    src_x = np.flatnonzero(vm).astype(np.float64) / float(max(1, len(r_f0) - 1))
    dst_x = np.linspace(0.0, 1.0, nf) if nf > 1 else np.array([0.5])
    f0_out = np.interp(dst_x, src_x, r_f0[vm])
    f0_out[~v_out] = 0.0
    return f0_out, v_out


def build_coupled_control(
    bank: CoupledBank,
    text: str,
    *,
    mode: str,
    seed: int = STUDIO_SEED,
) -> tuple[LarynxControl, list[PhoneEvent], np.ndarray, np.ndarray, dict[str, Any]]:
    """Build `(LarynxControl, laid_events, mel_all, speech_mask, info)` using coupled `(Mel64, F0, Dur, vp, BAP)` exemplars."""
    register_default_frontends()
    is_w = mode in W_MODES
    is_x = mode in X_MODES
    is_y = mode in Y_MODES
    use_dur = is_x or is_y or mode in (
        "V2_plus_coupled_dur", "V3_plus_coupled_f0", "V4_plus_vp_gate", "V5_coupled_seam",
        "W2_safe_dur", "W3_f0_hybrid_strict", "W4_f0_speaker_strict", "W5_w4_gentle_vp",
    )
    use_f0 = is_y or mode in (
        "V3_plus_coupled_f0", "V4_plus_vp_gate", "V5_coupled_seam",
        "W3_f0_hybrid_strict", "W4_f0_speaker_strict", "W5_w4_gentle_vp",
        "X2_spk_macro_micro_f0", "X3_spk_f0_blend40", "X4_x3_gentle_vp",
    )
    f0_hybrid = mode == "W3_f0_hybrid_strict"
    use_vp = mode in ("V4_plus_vp_gate", "V5_coupled_seam", "W5_w4_gentle_vp", "X4_x3_gentle_vp", "Y4_y3_nucleus_vp")
    use_seam = mode == "V5_coupled_seam"

    segs = parse_expressive_text(text, emotion_mode="auto", emotion_intensity=0.75, stability=0.55, auto_breath=True)
    fe = get_language_frontend("zh")
    assert fe is not None

    # Gather per-clause PhoneEvents + frontend F0/voi
    timeline_items: list[tuple[str, Any]] = [("sil", 8)]
    for s_idx, seg in enumerate(segs):
        if seg.kind != "speech":
            continue
        _norm, runs = _parse_language_runs(seg.text, allow_english=True)
        for r_idx, (lang, payload) in enumerate(runs):
            if lang != "zh":
                continue
            r_evs, r_f0, r_voi = fe.plan_run(
                payload,
                base_f0_hz=bank.spk_f0_med_hz,
                speed=1.0,
                pause_scale=1.0,
                seed=seed + s_idx * 31 + r_idx,
                clause_pos=(0.0, 1.0),
                is_clause_final=True,
                start_fr=0,
                expressive_seg=seg if seg.intensity > 1e-4 else None,
                stability=0.55,
                continues_after=(r_idx < len(runs) - 1),
            )
            timeline_items.append(("clause", (r_evs, r_f0, r_voi)))
        if s_idx < len(segs) - 1 and float(seg.pause_after_ms) >= 20.0:
            timeline_items.append(("sil", max(1, int(round(float(seg.pause_after_ms) / 5.0)))))
    timeline_items.append(("sil", 14))

    total_joins = 0
    contig_joins = 0
    rendered_blocks: list[tuple[str, dict[str, Any]]] = []

    for kind, data in timeline_items:
        if kind == "sil":
            rendered_blocks.append(("sil", {"nf": int(data)}))
            continue

        r_evs, r_f0, r_voi = data
        nonpause = [i for i, ev in enumerate(r_evs) if not ev.is_pause]
        if not nonpause:
            rendered_blocks.append(("sil", {"nf": len(r_f0)}))
            continue

        vm_c = r_voi & (r_f0 > 40.0)
        if is_y and int(np.sum(vm_c)) >= 6:
            fe_st_v = 12.0 * np.log2(r_f0[vm_c] / bank.spk_f0_med_hz)
            mu_fe = float(np.mean(fe_st_v))
            sd_fe = float(np.std(fe_st_v))
            sc_fe = float(np.clip(bank.spk_f0_std_st / max(sd_fe, 0.8), 0.65, 1.55))
            cal_v = (fe_st_v - mu_fe) * sc_fe + bank.spk_f0_mean_st
            r_f0_cal = np.zeros_like(r_f0, dtype=np.float64)
            r_f0_cal[vm_c] = np.clip(bank.spk_f0_med_hz * (2.0 ** (cal_v / 12.0)), 60.0, 480.0)
        else:
            r_f0_cal = r_f0

        # 1. Context + candidate retrieval + unary costs for each nonpause phone
        cands_idx: list[np.ndarray] = []
        unary_list: list[np.ndarray] = []
        ctx_meta: list[dict[str, Any]] = []
        n_ev = len(r_evs)
        n_np_clause = len(nonpause)
        for k_np, idx in enumerate(nonpause):
            u_clause = float(k_np) / float(max(1, n_np_clause - 1)) if n_np_clause > 1 else 0.5
            ev = r_evs[idx]
            a = max(0, min(len(r_f0), int(ev.start_fr)))
            b = max(a + 1, min(len(r_f0), int(ev.end_fr)))
            base_ipa = strip_allophone_suffix(ev.ipa)
            pk = _canon_pk("zh", ev.allophone or base_ipa)
            ptag = int(normalize_prosody_tag(ev.lang, ev.prosody_tag, base_ipa))

            prev_ev = r_evs[idx - 1] if idx > 0 else None
            next_ev = r_evs[idx + 1] if idx + 1 < n_ev else None
            p_prev = float(ev.pause_prev_ms)
            if prev_ev is not None and not prev_ev.is_pause and (a - int(prev_ev.end_fr)) >= 2:
                p_prev = max(p_prev, float(a - int(prev_ev.end_fr)) * 5.0)
            elif prev_ev is None or prev_ev.is_pause:
                p_prev = max(p_prev, 999.0)
            p_after = float(ev.pause_after_ms)
            if next_ev is None or next_ev.is_pause:
                p_after = max(p_after, 999.0 if next_ev is None else float(next_ev.end_fr - next_ev.start_fr) * 5.0)
            prev_pk = "sil" if (prev_ev is None or prev_ev.is_pause or p_prev >= 25.0) else _canon_pk("zh", prev_ev.allophone or prev_ev.ipa)
            next_pk = "sil" if (next_ev is None or next_ev.is_pause or p_after >= 25.0) else _canon_pk("zh", next_ev.allophone or next_ev.ipa)
            prev_c = int(classify_universal_art_class(prev_pk))
            next_c = int(classify_universal_art_class(next_pk))
            pos_id = 0 if prev_c == 0 else (2 if next_c == 0 else 1)

            fe_dur_ms = float(max(1, b - a)) * 5.0
            spk_dur_med = bank.target_dur_ms(pk, ptag, pos_id, fe_dur_ms)
            ref_dur = spk_dur_med if use_dur else fe_dur_ms
            v_sub = r_voi[a:b] & (r_f0[a:b] > 40.0)
            fe_f0_st = float(12.0 * np.log2(np.median(r_f0[a:b][v_sub]) / bank.spk_f0_med_hz)) if np.any(v_sub) else 0.0
            if is_x:
                tpl = bank.target_f0_tpl_pf(ptag, pos_id, bool(ev.is_phrase_final)) + bank.declin_offset(u_clause)
                pool = bank.retrieve_pure(pk, base_ipa, ptag)
            else:
                tpl = bank.target_f0_tpl(ptag, pos_id)
                pool = bank.retrieve(pk, base_ipa, ptag)
            if mode in ("Y2_y1_f0_cal_micro", "Y3_y1_f0_hybrid_varnorm", "Y3b_f0_hybrid70_varnorm", "Y4_y3_nucleus_vp"):
                ref_f0_st = float(12.0 * np.log2(np.median(r_f0_cal[a:b][v_sub]) / bank.spk_f0_med_hz)) if np.any(v_sub) else float(np.median(tpl))
            else:
                ref_f0_st = float(np.median(tpl)) if use_f0 else fe_f0_st

            if len(pool) == 0:
                cands_idx.append(np.array([-1], dtype=np.int32))
                unary_list.append(np.zeros(1, dtype=np.float64))
            else:
                ptag_pen = 1.8 if is_y else (3.0 if is_x else (3.5 if is_w else 1.4))
                purity_pen = 2.5 if (is_w or is_x) else 1.5
                u = np.where(bank.ptag[pool] == ptag, 0.0, ptag_pen)
                u += np.where(bank.prev_pk[pool] == prev_pk, 0.0, np.where(bank.prev_cls[pool] == prev_c, 0.55, 1.25))
                u += np.where(bank.next_pk[pool] == next_pk, 0.0, np.where(bank.next_cls[pool] == next_c, 0.55, 1.25))
                u += np.where(bank.pos_id[pool] == pos_id, 0.0, 0.45)
                u += np.where(bank.pf[pool] == bool(ev.is_phrase_final), 0.0, 0.45)
                u += 0.25 * ((bank.sw_prev[pool] != bool(ev.same_word_prev)).astype(np.float64) + (bank.sw_next[pool] != bool(ev.same_word_next)).astype(np.float64))
                u += 0.90 * np.abs(np.log(np.maximum(bank.dur_ms[pool], 10.0) / max(ref_dur, 10.0)))
                f0_w = 0.15 if use_f0 else 0.35
                u += f0_w * np.abs(bank.f0_med_st[pool] - ref_f0_st)
                u += np.where(bank.purity_ok[pool], 0.0, purity_pen)
                if is_y:
                    u += 0.55 * np.maximum(0.0, bank.mel_z[pool] - 1.1)
                keep = np.argsort(u)[:K_MAX]
                cands_idx.append(pool[keep])
                unary_list.append(u[keep])

            ctx_meta.append({
                "ev": ev,
                "pk": pk,
                "a": a,
                "b": b,
                "base_ipa": base_ipa,
                "info": lookup_ipa_info(base_ipa),
                "ptag": ptag,
                "pos_id": pos_id,
                "prev_c": prev_c,
                "p_prev": p_prev,
                "fe_dur_ms": fe_dur_ms,
                "spk_dur_med": spk_dur_med,
                "u_clause": u_clause,
            })

        # 2. Viterbi DP with boundary Mel64/F0 join cost + -1.2 contiguity bonus
        n_np = len(nonpause)
        dp: list[np.ndarray] = [unary_list[0].copy()]
        back: list[np.ndarray] = []
        contig_flags: list[np.ndarray] = []
        for m in range(1, n_np):
            idx_p = cands_idx[m - 1]
            idx_c = cands_idx[m]
            kp, kc = len(idx_p), len(idx_c)
            cm = ctx_meta[m]
            pm = ctx_meta[m - 1]
            contiguous_syn = (cm["prev_c"] != 0) and (cm["p_prev"] < 20.0) and (abs(cm["ev"].start_fr - pm["ev"].end_fr) <= 1)

            is_cg = np.zeros((kp, kc), dtype=bool)
            if (not contiguous_syn) or idx_p[0] < 0 or idx_c[0] < 0 or cm["info"].manner in ("stop", "affricate") or pm["info"].voiceless_obstruent:
                trans = np.zeros((kp, kc), dtype=np.float64)
            else:
                p_end = bank.mel64[idx_p, -1, 1:32]
                c_st = bank.mel64[idx_c, 0, 1:32]
                d_mel = np.sqrt(np.mean((p_end[:, None, :] - c_st[None, :, :]) ** 2, axis=2))
                d_e0 = np.abs(bank.mel64[idx_p, -1, :1] - bank.mel64[idx_c, 0, :1].T)
                trans = 0.35 * d_mel + 0.12 * d_e0
                if use_f0 and (not cm["info"].voiceless_obstruent) and (not pm["info"].voiceless_obstruent):
                    trans += 0.15 * np.abs(bank.f0_st[idx_p, -1][:, None] - bank.f0_st[idx_c, 0][None, :])
                is_cg = (bank.utt_idx[idx_p][:, None] == bank.utt_idx[idx_c][None, :]) & (
                    bank.phone_idx[idx_p][:, None] + 1 == bank.phone_idx[idx_c][None, :]
                )
                trans[is_cg] -= 1.2

            tot = dp[m - 1][:, None] + trans + unary_list[m][None, :]
            bp = np.argmin(tot, axis=0)
            dp.append(tot[bp, np.arange(kc)])
            back.append(bp)
            contig_flags.append(is_cg[bp, np.arange(kc)])

        best_pos = [0] * n_np
        best_pos[-1] = int(np.argmin(dp[-1]))
        for m in range(n_np - 2, -1, -1):
            best_pos[m] = int(back[m][best_pos[m + 1]])

        # Emit phones + intra-clause pauses onto block timeline
        ev_map_np = {nonpause[m]: m for m in range(n_np)}
        prev_was_voiced_speech = False
        prev_m_pos = -1
        for i_ev, ev in enumerate(r_evs):
            if ev.is_pause:
                rendered_blocks.append(("sil", {"nf": max(1, int(ev.end_fr) - int(ev.start_fr)), "ev": ev}))
                prev_was_voiced_speech = False
                prev_m_pos = -1
                continue

            m = ev_map_np[i_ev]
            cm = ctx_meta[m]
            cid = int(cands_idx[m][best_pos[m]])
            is_contig = False
            if prev_m_pos >= 0 and m == prev_m_pos + 1 and cm["p_prev"] < 20.0:
                total_joins += 1
                is_contig = bool(contig_flags[m - 1][best_pos[m]])
                if is_contig:
                    contig_joins += 1

            c_mel64 = bank.mel64[cid] if cid >= 0 else bank.global_mel64
            c_bap = bank.bap[cid] if cid >= 0 else bank.global_bap
            c_vp = bank.vp[cid] if cid >= 0 else np.ones(N_PHASE_BINS, dtype=np.float64)
            c_f0_st = bank.f0_st[cid] if cid >= 0 else np.zeros(N_PHASE_BINS, dtype=np.float64)
            c_dur_ms = float(bank.dur_ms[cid]) if cid >= 0 else cm["fe_dur_ms"]

            if use_dur:
                if is_y:
                    dur_eff = 0.55 * c_dur_ms + 0.45 * cm["spk_dur_med"]
                    is_son = cm["info"].manner in ("vowel", "diphthong", "glide", "liquid", "nasal", "tap")
                    lo_ms = max(22.0, 0.72 * cm["fe_dur_ms"]) if is_son else max(20.0, 0.80 * cm["fe_dur_ms"])
                    hi_ms = min(400.0, 1.75 * cm["fe_dur_ms"]) if is_son else min(220.0, 1.45 * cm["fe_dur_ms"])
                    dur_eff = float(np.clip(dur_eff, lo_ms, hi_ms))
                elif is_x:
                    dur_eff = 0.50 * c_dur_ms + 0.50 * cm["spk_dur_med"]
                    is_son = cm["info"].manner in ("vowel", "diphthong", "glide", "liquid", "nasal", "tap")
                    lo_ms = max(25.0, 0.72 * cm["fe_dur_ms"]) if is_son else max(20.0, 0.82 * cm["fe_dur_ms"])
                    hi_ms = min(380.0, 1.65 * cm["fe_dur_ms"]) if is_son else min(220.0, 1.35 * cm["fe_dur_ms"])
                    dur_eff = float(np.clip(dur_eff, lo_ms, hi_ms))
                elif is_w:
                    dur_eff = 0.45 * c_dur_ms + 0.55 * cm["spk_dur_med"]
                    is_son = cm["info"].manner in ("vowel", "diphthong", "glide", "liquid", "nasal", "tap")
                    lo_ms = max(25.0, 0.78 * cm["fe_dur_ms"]) if is_son else max(20.0, 0.85 * cm["fe_dur_ms"])
                    hi_ms = min(380.0, 1.55 * cm["fe_dur_ms"]) if is_son else min(220.0, 1.35 * cm["fe_dur_ms"])
                    dur_eff = float(np.clip(dur_eff, lo_ms, hi_ms))
                else:
                    dur_eff = 0.60 * c_dur_ms + 0.40 * cm["spk_dur_med"]
                    dur_eff = float(np.clip(dur_eff, max(15.0, 0.55 * cm["fe_dur_ms"]), min(420.0, 1.85 * cm["fe_dur_ms"])))
            else:
                dur_eff = cm["fe_dur_ms"]
            nf = max(1, int(round(dur_eff / 5.0)))
            u_ph = np.linspace(0.0, 1.0, nf, dtype=np.float64) if nf > 1 else np.array([0.5], dtype=np.float64)

            if is_y and (not is_contig) and cm["info"].manner in ("stop", "affricate", "fricative") and (cm["pk"] in bank.proto_mel64):
                c_mel64 = 0.80 * c_mel64 + 0.20 * bank.proto_mel64[cm["pk"]]

            if cm["info"].manner in ("stop", "affricate"):
                mel_fr = _interp_phase_bins(c_mel64, u_ph, _BIN_CENTERS_7)
            else:
                mel_fr = np.empty((nf, N_MEL_DIM), dtype=np.float64)
                mel_fr[:, :32] = _interp_phase_bins_cubic(c_mel64[:, :32], u_ph, _BIN_CENTERS_7)
                mel_fr[:, 32:] = _interp_phase_bins(c_mel64[:, 32:], u_ph, _BIN_CENTERS_7)
            bap_fr = np.clip(_interp_phase_bins(c_bap, u_ph, _BIN_CENTERS_7), 0.004, 0.995)

            is_unvoiced_obst = (cm["base_ipa"] in UNIVERSAL_VOICELESS_OBSTRUENTS) or cm["info"].voiceless_obstruent
            fe_f0_fr, fe_voi_fr = _resample_fe_f0_voi((r_f0_cal if is_y else r_f0)[cm["a"] : cm["b"]], r_voi[cm["a"] : cm["b"]], nf)
            if use_f0:
                if is_y:
                    vm_fe = fe_voi_fr & (fe_f0_fr > 40.0)
                    if np.any(vm_fe):
                        iv_fe = np.flatnonzero(vm_fe)
                        fe_st_cal_fr = np.interp(np.arange(nf), iv_fe, 12.0 * np.log2(fe_f0_fr[vm_fe] / bank.spk_f0_med_hz))
                    else:
                        fe_st_cal_fr = np.full(nf, bank.spk_f0_mean_st, dtype=np.float64)
                    c_has_v = (cid >= 0) and (float(np.mean(c_vp)) >= 0.35)
                    c_f0_safe = np.clip(c_f0_st, -9.0, 9.0)
                    if mode == "Y1_v3_medoid_safedur":
                        if c_has_v:
                            tpl = bank.target_f0_tpl(cm["ptag"], cm["pos_id"])
                            st_7 = (0.75 * c_f0_safe + 0.25 * tpl)[:, None]
                            st_fr = _interp_phase_bins_cubic(st_7, u_ph, _BIN_CENTERS_7)[:, 0]
                        else:
                            st_fr = fe_st_cal_fr
                    elif mode == "Y2_y1_f0_cal_micro":
                        if c_has_v and cm["ptag"] >= 1:
                            c_micro = np.clip(c_f0_safe - float(np.median(c_f0_safe)), -3.0, 3.0)
                            micro_fr = _interp_phase_bins_cubic(c_micro[:, None], u_ph, _BIN_CENTERS_7)[:, 0]
                            st_fr = fe_st_cal_fr + 0.65 * micro_fr
                        else:
                            st_fr = fe_st_cal_fr
                    else:
                        if c_has_v:
                            c_st_fr = _interp_phase_bins_cubic(c_f0_safe[:, None], u_ph, _BIN_CENTERS_7)[:, 0]
                            w_c = (0.70 if mode == "Y3b_f0_hybrid70_varnorm" else 0.55) if cm["ptag"] >= 1 else 0.20
                            st_fr = w_c * c_st_fr + (1.0 - w_c) * fe_st_cal_fr
                        else:
                            st_fr = fe_st_cal_fr
                elif is_x:
                    decl_off = bank.declin_offset(cm["u_clause"])
                    tpl_7 = bank.target_f0_tpl_pf(cm["ptag"], cm["pos_id"], bool(ev.is_phrase_final)) + decl_off
                    c_f0_med = float(np.median(c_f0_st))
                    c_micro = np.clip(c_f0_st - c_f0_med, -3.5, 3.5)
                    c_f0_clean = np.clip(np.clip(c_f0_st, c_f0_med - 4.0, c_f0_med + 4.0), -9.0, 9.0)
                    if mode == "X2_spk_macro_micro_f0":
                        st_7 = (tpl_7 + 0.65 * c_micro)[:, None]
                    else:
                        st_7 = (0.60 * tpl_7 + 0.40 * c_f0_clean)[:, None]
                    st_fr = _interp_phase_bins_cubic(st_7, u_ph, _BIN_CENTERS_7)[:, 0]
                elif is_w:
                    c_med = float(np.median(c_f0_st))
                    c_f0_use = np.clip(np.clip(c_f0_st, c_med - 4.0, c_med + 4.0), -10.0, 10.0)
                    if f0_hybrid:
                        c_st_fr = _interp_phase_bins_cubic(c_f0_use[:, None], u_ph, _BIN_CENTERS_7)[:, 0]
                        vm_fe = fe_voi_fr & (fe_f0_fr > 40.0)
                        if np.any(vm_fe):
                            iv_fe = np.flatnonzero(vm_fe)
                            fe_st_pts = 12.0 * np.log2(fe_f0_fr[vm_fe] / bank.spk_f0_med_hz)
                            fe_st_fr = np.interp(np.arange(nf), iv_fe, fe_st_pts)
                        else:
                            fe_st_fr = c_st_fr
                        st_fr = 0.55 * c_st_fr + 0.45 * fe_st_fr
                    else:
                        tpl = bank.target_f0_tpl(cm["ptag"], cm["pos_id"])
                        st_7 = (0.70 * c_f0_use + 0.30 * tpl)[:, None]
                        st_fr = _interp_phase_bins_cubic(st_7, u_ph, _BIN_CENTERS_7)[:, 0]
                else:
                    tpl = bank.target_f0_tpl(cm["ptag"], cm["pos_id"])
                    st_7 = (0.75 * c_f0_st + 0.25 * tpl)[:, None]
                    st_fr = _interp_phase_bins_cubic(st_7, u_ph, _BIN_CENTERS_7)[:, 0]
                f0_fr = np.clip(bank.spk_f0_med_hz * (2.0 ** (st_fr / 12.0)), 60.0, 480.0)
            else:
                f0_fr = fe_f0_fr

            if use_vp:
                vp_fr = _interp_phase_bins(c_vp[:, None], u_ph, _BIN_CENTERS_7)[:, 0]
                if is_unvoiced_obst:
                    voi_fr = np.zeros(nf, dtype=bool)
                elif is_y:
                    if cm["info"].manner in ("stop", "affricate", "fricative") and cm["info"].voiced:
                        voi_fr = vp_fr >= 0.20
                    elif cm["info"].manner in ("vowel", "diphthong"):
                        thresh_v = np.where((u_ph >= 0.22) & (u_ph <= 0.78), 0.12, 0.28)
                        if ev.is_phrase_final:
                            thresh_v = np.where(u_ph > 0.65, 0.38, thresh_v)
                        voi_fr = vp_fr >= thresh_v
                    else:
                        thresh_v = np.full(nf, 0.22, dtype=np.float64)
                        if ev.is_phrase_final:
                            thresh_v = np.where(u_ph > 0.65, 0.35, thresh_v)
                        voi_fr = vp_fr >= thresh_v
                    if cm["info"].manner in ("vowel", "diphthong", "glide", "liquid", "nasal", "tap") and nf >= 3:
                        for f_i in range(1, nf - 1):
                            if (not voi_fr[f_i]) and voi_fr[f_i - 1] and voi_fr[f_i + 1] and vp_fr[f_i] >= 0.12:
                                voi_fr[f_i] = True
                elif is_w or is_x:
                    if cm["info"].manner in ("stop", "affricate", "fricative") and cm["info"].voiced:
                        voi_fr = vp_fr >= 0.20
                    else:
                        thresh_v = np.full(nf, 0.25, dtype=np.float64)
                        if ev.is_phrase_final:
                            tail_k = max(1, nf // 2)
                            thresh_v[-tail_k:] = 0.35
                        voi_fr = vp_fr >= thresh_v
                        if cm["info"].manner in ("vowel", "diphthong", "glide", "liquid", "nasal", "tap") and nf >= 3:
                            for f_i in range(1, nf - 1):
                                if (not voi_fr[f_i]) and voi_fr[f_i - 1] and voi_fr[f_i + 1] and vp_fr[f_i] >= 0.15:
                                    voi_fr[f_i] = True
                else:
                    voi_fr = vp_fr >= 0.42
                    if cm["info"].manner in ("vowel", "diphthong", "glide", "liquid", "nasal", "tap") and nf >= 3:
                        for f_i in range(1, nf - 1):
                            if (not voi_fr[f_i]) and voi_fr[f_i - 1] and voi_fr[f_i + 1] and vp_fr[f_i] >= 0.25:
                                voi_fr[f_i] = True
            else:
                voi_fr = np.zeros(nf, dtype=bool) if is_unvoiced_obst else fe_voi_fr

            f0_fr[~voi_fr] = 0.0
            if is_w and cm["info"].voiced and np.any(voi_fr):
                if cm["info"].manner in ("stop", "affricate", "fricative"):
                    bap_fr[voi_fr, 0] = np.minimum(bap_fr[voi_fr, 0], 0.34)
                    bap_fr[voi_fr, 1] = np.minimum(bap_fr[voi_fr, 1], 0.56)
                else:
                    bap_fr[voi_fr, 0] = np.minimum(bap_fr[voi_fr, 0], 0.26)
                    bap_fr[voi_fr, 1] = np.minimum(bap_fr[voi_fr, 1], 0.48)
            elif is_x and cm["info"].voiced and np.any(voi_fr):
                if cm["info"].manner in ("stop", "affricate", "fricative"):
                    bap_fr[voi_fr, 0] = np.minimum(bap_fr[voi_fr, 0], 0.34)
                    bap_fr[voi_fr, 1] = np.minimum(bap_fr[voi_fr, 1], 0.56)
                else:
                    bap_fr[voi_fr, 0] = np.minimum(bap_fr[voi_fr, 0], 0.30)
                    bap_fr[voi_fr, 1] = np.minimum(bap_fr[voi_fr, 1], 0.52)
            cur_has_voiced = bool(np.any(voi_fr))

            # Apply coupled boundary smoothing on non-contiguous voiced-voiced joins
            if rendered_blocks and rendered_blocks[-1][0] == "ph" and prev_was_voiced_speech and cur_has_voiced and (not is_contig):
                pb = rendered_blocks[-1][1]
                if use_f0 and pb["voi"][-1] and voi_fr[0] and pb["f0"][-1] > 45.0 and f0_fr[0] > 45.0:
                    st_p = 12.0 * math.log2(float(pb["f0"][-1]) / bank.spk_f0_med_hz)
                    st_c = 12.0 * math.log2(float(f0_fr[0]) / bank.spk_f0_med_hz)
                    mid = 0.5 * (st_p + st_c)
                    wts = (0.55, 0.70, 0.85) if is_w else (0.60, 0.80)
                    for k_b, w_k in enumerate(wts):
                        idx_b = -(k_b + 1)
                        if len(pb["f0"]) > k_b and pb["voi"][idx_b] and pb["f0"][idx_b] > 45.0:
                            st_pk = 12.0 * math.log2(float(pb["f0"][idx_b]) / bank.spk_f0_med_hz)
                            pb["f0"][idx_b] = float(bank.spk_f0_med_hz * (2.0 ** ((w_k * st_pk + (1.0 - w_k) * mid) / 12.0)))
                        if nf > k_b and voi_fr[k_b] and f0_fr[k_b] > 45.0:
                            st_ck = 12.0 * math.log2(float(f0_fr[k_b]) / bank.spk_f0_med_hz)
                            f0_fr[k_b] = float(bank.spk_f0_med_hz * (2.0 ** ((w_k * st_ck + (1.0 - w_k) * mid) / 12.0)))
                if use_seam:
                    p_end = pb["mel"][-1].copy()
                    c_beg = mel_fr[0].copy()
                    pb["mel"][-1] = 0.72 * p_end + 0.28 * c_beg
                    mel_fr[0] = 0.28 * p_end + 0.72 * c_beg
                    if len(pb["mel"]) >= 2:
                        pb["mel"][-2] = 0.88 * pb["mel"][-2] + 0.12 * c_beg
                    if nf >= 2:
                        mel_fr[1] = 0.12 * p_end + 0.88 * mel_fr[1]

            rendered_blocks.append(("ph", {"nf": nf, "mel": mel_fr, "bap": bap_fr, "f0": f0_fr, "voi": voi_fr, "ev": ev}))
            prev_was_voiced_speech = cur_has_voiced
            prev_m_pos = m

    # Assemble full LarynxControl
    tot_fr = sum(b[1]["nf"] for b in rendered_blocks)
    f0_all = np.zeros(tot_fr, dtype=np.float64)
    voi_all = np.zeros(tot_fr, dtype=bool)
    bap_all = np.full((tot_fr, N_BAP), 0.99, dtype=np.float64)
    log_env_all = np.full((tot_fr, N_BINS), -16.0, dtype=np.float64)
    speech_mask = np.zeros(tot_fr, dtype=bool)
    mel_speech_idx: list[int] = []
    mel_speech_rows: list[np.ndarray] = []

    cursor = 0
    laid_events: list[PhoneEvent] = []
    for kind, blk in rendered_blocks:
        nf = int(blk["nf"])
        if kind == "ph":
            f0_all[cursor : cursor + nf] = blk["f0"]
            voi_all[cursor : cursor + nf] = blk["voi"]
            bap_all[cursor : cursor + nf] = blk["bap"]
            speech_mask[cursor : cursor + nf] = True
            mel_speech_idx.extend(range(cursor, cursor + nf))
            mel_speech_rows.append(blk["mel"])
            if "ev" in blk:
                laid_events.append(dc_replace(blk["ev"], start_fr=cursor, end_fr=cursor + nf))
        elif "ev" in blk:
            laid_events.append(dc_replace(blk["ev"], start_fr=cursor, end_fr=cursor + nf))
        cursor += nf

    mel_all = np.zeros((tot_fr, N_MEL_DIM), dtype=np.float64)
    if mel_speech_rows:
        mel_mat = np.concatenate(mel_speech_rows, axis=0)
        mel_all[np.asarray(mel_speech_idx, dtype=np.int32)] = mel_mat
        log_env_all[np.asarray(mel_speech_idx, dtype=np.int32)] = np.clip(
            mel_dct_to_log_env(mel_mat, n_bins=N_BINS, sr=SR) + bank.ref_log_amp, -16.0, 6.0
        )

    if is_w or is_x:
        for ev in laid_events:
            if ev.is_pause or abs(float(ev.gain_db)) < 1e-4:
                continue
            a_g = max(0, min(tot_fr, int(ev.start_fr)))
            b_g = max(a_g, min(tot_fr, int(ev.end_fr)))
            if b_g > a_g:
                g_nep = float(np.clip(float(ev.gain_db), -5.0, 5.0)) / 8.685889638065035
                log_env_all[a_g:b_g] = np.clip(log_env_all[a_g:b_g] + 0.16 * g_nep, -16.0, 6.0)

    if (use_seam or is_w or is_x) and tot_fr >= 3:
        fade_nep = 5.0 / 8.685889638065035
        sil = ~speech_mask
        idx_s = 0
        while idx_s < tot_fr:
            if not sil[idx_s]:
                idx_s += 1
                continue
            end_s = idx_s + 1
            while end_s < tot_fr and sil[end_s]:
                end_s += 1
            if (end_s - idx_s) >= 3:
                if idx_s >= 1 and speech_mask[idx_s - 1]:
                    log_env_all[idx_s - 1] = np.clip(log_env_all[idx_s - 1] - fade_nep, -16.0, 6.0)
                if end_s < tot_fr and speech_mask[end_s]:
                    log_env_all[end_s] = np.clip(log_env_all[end_s] - fade_nep, -16.0, 6.0)
            idx_s = end_s

    if mode in ("Y3_y1_f0_hybrid_varnorm", "Y3b_f0_hybrid70_varnorm", "Y4_y3_nucleus_vp"):
        vm_all = voi_all & (f0_all > 45.0)
        if int(np.sum(vm_all)) >= 10:
            st_v = 12.0 * np.log2(f0_all[vm_all] / bank.spk_f0_med_hz)
            mu_v = float(np.mean(st_v))
            sd_v = float(np.std(st_v))
            sc_v = float(np.clip(bank.spk_f0_std_st / max(sd_v, 0.8), 0.90, 1.45))
            st_new = (st_v - mu_v) * sc_v + mu_v
            f0_all[vm_all] = np.clip(bank.spk_f0_med_hz * (2.0 ** (st_new / 12.0)), 60.0, 480.0)

    ctrl = LarynxControl(
        f0_hz=f0_all,
        voiced=voi_all,
        log_env=log_env_all,
        bap=np.clip(bap_all, 0.004, 0.995),
    )
    if is_w and laid_events:
        # Preserve speaker BAP directly by applying nasal/obstruent/coarticulation rules only (skip glottal BAP override)
        IPANasalAntiresonanceRule().apply(laid_events, ctrl)
        IPAObstruentCrispnessRule().apply(laid_events, ctrl)
        IPACoarticulationAndSwitchRule().apply(laid_events, ctrl, bridge_cross_lingual=True)

    info = {
        "dur_s": round(float(tot_fr) * HOP / float(SR), 3),
        "vfr": round(float(np.mean(voi_all & (f0_all > 40.0))), 4) if tot_fr > 0 else 0.0,
        "total_joins": total_joins,
        "contig_joins": contig_joins,
    }
    return ctrl, laid_events, mel_all, speech_mask, info


def synthesize_coupled_utterance(
    bank: CoupledBank,
    text: str,
    *,
    mode: str,
    coherent_phasor: np.ndarray | None,
    seed: int = STUDIO_SEED,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Render one utterance under `V1..V5`, `W1..W5`, `X1..X4`, or `Y1..Y4` using coupled `(Mel64, F0, Dur, vp, BAP)` exemplars."""
    is_w = mode in W_MODES
    is_x = mode in X_MODES
    ctrl, _laid_events, _mel_all, _speech_mask, info = build_coupled_control(bank, text, mode=mode, seed=seed)
    wav = synthesize_larynx_v2(
        ctrl,
        glottal_mode="dynamic_coherent",
        coherent_phasor=coherent_phasor,
        uv_level_boost_db=0.35 if is_w else (0.20 if is_x else 0.0),
        seed=seed,
    )
    return wav, info


def run_eval(
    *,
    f5_dir: Path,
    manifest_path: Path = MANIFEST_PATH,
    cache_dir: Path = P3B_CACHE_DIR,
    f5_banks_dir: Path = F5_BANKS_DIR,
    targets: Sequence[str] | None = None,
    arms: Sequence[str] | None = None,
    out_tag: str = "p9_phase3b_eval",
    skip_asr: bool = False,
    force: bool = False,
    log=print,
) -> dict[str, Any]:
    mf = read_json(manifest_path)
    all_targets = mf["targets"]
    sel_targets = list(targets) if targets else list(all_targets.keys())
    sel_arms = list(arms) if arms else list(ALL_EVAL_ARMS)
    dev10, _ = load_p6_zh_eval_texts()

    f5_mf = read_json(f5_dir / "manifest.json")
    f5_dev_map: dict[tuple[str, str], Path] = {}
    for rec in f5_mf.get("records", []):
        if rec.get("split_kind") == "dev10" and rec.get("sanity_ok", True):
            f5_dev_map[(str(rec["target"]), str(rec["id"]))] = f5_dir / str(rec["wav"])

    rig = _ScoringRig(load_asr=not skip_asr, asr_cache_path=OUT_ROOT / "ladder_asr_cache.json")
    per_target: dict[str, dict[str, Any]] = {}

    for tgt in sel_targets:
        ref_ps = [Path(c["wav"]) for c in all_targets[tgt]["ref_tiers"]["30s"]["clips"]]
        dry_p = f5_banks_dir / f"{tgt}_n500" / f"f5_{tgt}_n500_dry_profile.json"
        coh = VoiceCloneProfile.from_dict(read_json(dry_p)).reconstruct_coherent_phasor() if dry_p.is_file() else None

        bank: CoupledBank | None = None
        per_target[tgt] = {}
        stats_by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)

        for arm in sel_arms:
            items: list[dict[str, Any]] = []
            for i_u, (uid, txt) in enumerate(dev10):
                if arm == "V0_L4_base":
                    wp = P3A_WAV_DIR / "A0_L4_base" / tgt / f"{uid}.wav"
                    if not wp.is_file():
                        wp = OUT_ROOT / "ladder_wavs" / "L4" / f"{tgt}_n500" / f"{uid}.wav"
                elif arm == "B0_L3_base":
                    wp = P3A_WAV_DIR / "B0_L3_base" / tgt / f"{uid}.wav"
                    if not wp.is_file():
                        wp = OUT_ROOT / "ladder_wavs" / "L3" / tgt / f"{uid}.wav"
                else:
                    wp = P3B_WAV_DIR / arm / tgt / f"{uid}.wav"
                    stat_p = P3B_WAV_DIR / arm / tgt / f"{uid}.json"
                    if force or not wp.is_file() or not stat_p.is_file():
                        if bank is None:
                            bank = CoupledBank(cache_dir / f"{tgt}_coupled_n500.npz")
                        wav, meta_u = synthesize_coupled_utterance(
                            bank, txt, mode=arm, coherent_phasor=coh, seed=STUDIO_SEED + i_u
                        )
                        _write_pcm24(wp, wav)
                        write_json(stat_p, meta_u)
                    stats_by_arm[arm].append(read_json(stat_p))
                items.append({"id": uid, "text": txt, "wav": str(wp)})

            log(f"[P9-P3B-Eval] Scoring {tgt} / {arm} @ 30s...", flush=True)
            sc = rig.score_group(items=items, ref_paths=ref_ps, run_asr=(not skip_asr))
            st_list = stats_by_arm.get(arm, [])
            tot_j = sum(int(x.get("total_joins", 0)) for x in st_list)
            cg_j = sum(int(x.get("contig_joins", 0)) for x in st_list)
            per_target[tgt][arm] = {
                "ecapa_mean": sc["ecapa_mean"],
                "ecapa_ci95": sc["ecapa_ci95"],
                "campplus_mean": sc["campplus_mean"],
                "campplus_ci95": sc["campplus_ci95"],
                "cer": sc["cer"],
                "dur_s_mean": round(float(np.mean([x["dur_s"] for x in st_list])), 3) if st_list else None,
                "vfr_mean": round(float(np.mean([x["vfr"] for x in st_list])), 4) if st_list else None,
                "contiguity_rate": round(float(cg_j) / float(max(1, tot_j)), 4) if st_list else None,
            }

    def _agg(split_name: str | None) -> dict[str, dict[str, Any]]:
        tgts = [t for t in sel_targets if split_name is None or all_targets[t]["split"] == split_name]
        if not tgts:
            return {}
        v0e = float(np.mean([per_target[t]["V0_L4_base"]["ecapa_mean"] for t in tgts])) if "V0_L4_base" in sel_arms else None
        v0c = float(np.mean([per_target[t]["V0_L4_base"]["campplus_mean"] for t in tgts])) if "V0_L4_base" in sel_arms else None
        b0e = float(np.mean([per_target[t]["B0_L3_base"]["ecapa_mean"] for t in tgts])) if "B0_L3_base" in sel_arms else None
        b0c = float(np.mean([per_target[t]["B0_L3_base"]["campplus_mean"] for t in tgts])) if "B0_L3_base" in sel_arms else None
        out: dict[str, dict[str, Any]] = {}
        for arm in sel_arms:
            ec = float(np.mean([per_target[t][arm]["ecapa_mean"] for t in tgts]))
            cm = float(np.mean([per_target[t][arm]["campplus_mean"] for t in tgts]))
            cers = [float(per_target[t][arm]["cer"]) for t in tgts if per_target[t][arm].get("cer") is not None]
            cgs = [float(per_target[t][arm]["contiguity_rate"]) for t in tgts if per_target[t][arm].get("contiguity_rate") is not None]
            vfrs = [float(per_target[t][arm]["vfr_mean"]) for t in tgts if per_target[t][arm].get("vfr_mean") is not None]
            durs = [float(per_target[t][arm]["dur_s_mean"]) for t in tgts if per_target[t][arm].get("dur_s_mean") is not None]
            rec_e = ((ec - v0e) / (b0e - v0e)) if (v0e is not None and b0e is not None and abs(b0e - v0e) > 1e-6) else None
            rec_c = ((cm - v0c) / (b0c - v0c)) if (v0c is not None and b0c is not None and abs(b0c - v0c) > 1e-6) else None
            out[arm] = {
                "n_targets": len(tgts),
                "ecapa_mean": round(ec, 4),
                "campplus_mean": round(cm, 4),
                "cer_mean": round(float(np.mean(cers)), 4) if cers else None,
                "delta_ecapa_vs_V0": round(ec - v0e, 4) if v0e is not None else None,
                "delta_cam_vs_V0": round(cm - v0c, 4) if v0c is not None else None,
                "recovery_ecapa": round(rec_e, 4) if rec_e is not None else None,
                "recovery_cam": round(rec_c, 4) if rec_c is not None else None,
                "contiguity_rate": round(float(np.mean(cgs)), 4) if cgs else None,
                "vfr_mean": round(float(np.mean(vfrs)), 4) if vfrs else None,
                "dur_s_mean": round(float(np.mean(durs)), 3) if durs else None,
            }
        return out

    report = {
        "schema": "zh-nat-p9-phase3b-eval-v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "targets": sel_targets,
        "arms": sel_arms,
        "summary": {"dev": _agg("dev"), "heldout": _agg("heldout"), "all": _agg(None)},
        "per_target": per_target,
    }
    GATE_DIR.mkdir(parents=True, exist_ok=True)
    write_json(GATE_DIR / f"{out_tag}.json", report)
    (GATE_DIR / f"{out_tag}.md").write_text(_render_md(report, all_targets), encoding="utf-8")
    log(f"[P9-P3B-Eval] Wrote {GATE_DIR / (out_tag + '.md')}", flush=True)
    return report


def _render_md(report: dict[str, Any], all_targets: dict[str, Any]) -> str:
    lines = [
        "# Stage P9 Phase 3B：0.0 MB 耦合 `(Mel64 + F0 + Dur + vp + BAP)` 阶梯验证报告",
        "",
        f"- 生成时间：`{report['generated_at']}`",
        f"- 目标：`{', '.join(report['targets'])}`",
        "",
        "## 一、汇总（30s 参考，ECAPA + CAM++ + Whisper CER）",
        "",
        "| 实验臂 | ECAPA | ΔE vs V0 | Rec_E | CAM++ | ΔC vs V0 | Rec_C | CER | 连续拼接率 | 浊音占比 | 均长(s) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in report["arms"]:
        r = report["summary"]["all"][arm]
        de = f"{r['delta_ecapa_vs_V0']:+.4f}" if r["delta_ecapa_vs_V0"] is not None else "-"
        dc = f"{r['delta_cam_vs_V0']:+.4f}" if r["delta_cam_vs_V0"] is not None else "-"
        re = f"{r['recovery_ecapa']:+.1%}" if r["recovery_ecapa"] is not None else "-"
        rc = f"{r['recovery_cam']:+.1%}" if r["recovery_cam"] is not None else "-"
        cer = f"{r['cer_mean']:.4f}" if r["cer_mean"] is not None else "-"
        cg = f"{r['contiguity_rate']:.1%}" if r["contiguity_rate"] is not None else "-"
        vfr = f"{r['vfr_mean']:.3f}" if r["vfr_mean"] is not None else "-"
        dur = f"{r['dur_s_mean']:.2f}" if r["dur_s_mean"] is not None else "-"
        lines.append(f"| `{arm}` | {r['ecapa_mean']:.4f} | {de} | {re} | {r['campplus_mean']:.4f} | {dc} | {rc} | {cer} | {cg} | {vfr} | {dur} |")

    if report["summary"].get("dev") and report["summary"].get("heldout"):
        lines += [
            "",
            "### Dev vs Heldout 分割汇总",
            "",
            "| split | 实验臂 | ECAPA | Rec_E | CAM++ | Rec_C | CER | 连续拼接率 | 浊音占比 | 均长(s) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for sp_name in ("dev", "heldout"):
            sp_blk = report["summary"][sp_name]
            for arm in report["arms"]:
                r = sp_blk[arm]
                re = f"{r['recovery_ecapa']:+.1%}" if r["recovery_ecapa"] is not None else "-"
                rc = f"{r['recovery_cam']:+.1%}" if r["recovery_cam"] is not None else "-"
                cer = f"{r['cer_mean']:.4f}" if r["cer_mean"] is not None else "-"
                cg = f"{r['contiguity_rate']:.1%}" if r["contiguity_rate"] is not None else "-"
                vfr = f"{r['vfr_mean']:.3f}" if r["vfr_mean"] is not None else "-"
                dur = f"{r['dur_s_mean']:.2f}" if r["dur_s_mean"] is not None else "-"
                lines.append(f"| `{sp_name}` | `{arm}` | {r['ecapa_mean']:.4f} | {re} | {r['campplus_mean']:.4f} | {rc} | {cer} | {cg} | {vfr} | {dur} |")

    lines += ["", "## 二、逐目标明细", "", "| 目标 | 分割 | 实验臂 | ECAPA | CAM++ | CER | 连续率 | `vfr` | 均长(s) |", "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for t in report["targets"]:
        sp = all_targets[t]["split"]
        for arm in report["arms"]:
            r = report["per_target"][t][arm]
            cer = f"{r['cer']:.4f}" if r.get("cer") is not None else "-"
            cg = f"{r['contiguity_rate']:.1%}" if r.get("contiguity_rate") is not None else "-"
            vfr = f"{r['vfr_mean']:.3f}" if r.get("vfr_mean") is not None else "-"
            dur = f"{r['dur_s_mean']:.2f}" if r.get("dur_s_mean") is not None else "-"
            lines.append(f"| `{t}` | `{sp}` | `{arm}` | {r['ecapa_mean']:.4f} | {r['campplus_mean']:.4f} | {cer} | {cg} | {vfr} | {dur} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Stage P9 Phase 3B coupled bank builder & evaluator")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_c = sub.add_parser("build-cache", help="Build aligned 7-bin Mel64 coupled token cache")
    p_c.add_argument("--f5-dir", type=Path, required=True)
    p_c.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    p_c.add_argument("--targets", type=str, default="all")
    p_c.add_argument("--n-utts", type=int, default=500)
    p_c.add_argument("--workers", type=int, default=8)
    p_c.add_argument("--force", action="store_true")

    p_e = sub.add_parser("eval", help="Evaluate V0-V5 coupled arms vs B0_L3_base")
    p_e.add_argument("--f5-dir", type=Path, required=True)
    p_e.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    p_e.add_argument("--targets", type=str, default="all")
    p_e.add_argument("--arms", type=str, default="all")
    p_e.add_argument("--out-tag", type=str, default="p9_phase3b_eval")
    p_e.add_argument("--skip-asr", action="store_true")
    p_e.add_argument("--force", action="store_true")

    args = parser.parse_args(argv)
    mf = read_json(args.manifest)
    f5_mf = read_json(args.f5_dir / "manifest.json")
    tgts = list(mf["targets"].keys()) if args.targets.strip().lower() == "all" else [t.strip() for t in args.targets.split(",") if t.strip()]

    if args.cmd == "build-cache":
        by_tgt: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rec in f5_mf.get("records", []):
            if rec.get("split_kind", "bank500") == "bank500":
                by_tgt[str(rec["target"])].append(rec)
        for t in tgts:
            f0_h = float(mf["targets"][t].get("f0_med_hz") or 160.0)
            build_coupled_cache_for_target(
                t,
                by_tgt[t],
                f5_dir=args.f5_dir,
                f0_hint=f0_h,
                max_utts=int(args.n_utts),
                workers=int(args.workers),
                force=bool(args.force),
            )
        return 0

    arms = None if args.arms.strip().lower() == "all" else [a.strip() for a in args.arms.split(",") if a.strip()]
    run_eval(
        f5_dir=args.f5_dir,
        manifest_path=args.manifest,
        targets=tgts,
        arms=arms,
        out_tag=args.out_tag,
        skip_asr=bool(args.skip_asr),
        force=bool(args.force),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
