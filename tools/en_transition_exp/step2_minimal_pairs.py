"""Step 2: Minimal-pair acoustic & transition diagnostic for resolve_en_allophone.

Checks whether removing word boundaries produces identical phoneme/stress plans on:
  1. bay blue  vs Babe Lou
  2. Lee glows vs league lows
  3. she played vs sheep laid
  4. my clay   vs Mike lay

Then synthesizes each phrase with fixed voice (target_profile=None), fixed seed=2026,
and fixed vocoder (dynamic_coherent), inspecting:
  - exact KB medoid bucket & Ridge key collisions caused by resolve_en_allophone
  - stop durations, closure dip, release burst (>1.4 kHz), voicing fraction
  - stop -> /l/ transition cepstral jump, /l/ onset voicing & BAP
  - /l/ -> vowel transition cepstral jump & /l/ internal spectral change

Does NOT use ASR spelling as a decision metric and does NOT treat synthetic audio
as real-human ground truth.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from exp_20_pybot_larynx import EXP_DIR, HOP, N_BINS, N_FFT, SR
from exp_20_pybot_larynx.arbiter import NEPER_TO_DB
from exp_20_pybot_larynx.crossling.en_articulation import classify_articulatory_class, resolve_en_allophone
from exp_20_pybot_larynx.crossling.en_frontend_v2 import plan_en_v2
from exp_20_pybot_larynx.crossling.en_stage10_renderer import build_stage10_en_control, is_stage10_en_ready
from exp_20_pybot_larynx.crossling.knowledge_en_stage10 import get_en_stage10_knowledge
from exp_20_pybot_larynx.larynx.synth import log_env_to_cep
from exp_20_pybot_larynx.larynx.synth_v2 import analyze_true_harmonic_env
from exp_20_pybot_larynx.multilingual.knowledge_ipa_native import (
    SF_NATIVE_KO_KB_PATH,
    classify_universal_art_class,
    get_sf_native_multilingual_kb,
    normalize_prosody_tag,
    strip_allophone_suffix,
)
from exp_20_pybot_larynx.multilingual.renderer import synthesize_multilingual_native

OUT_DIR = EXP_DIR / "samples" / "en_transition_exp"
OUT_JSON = OUT_DIR / "step2_minimal_pairs.json"

MINIMAL_PAIRS: list[dict[str, Any]] = [
    {"id": "p1_bl", "onset": "bay blue", "coda": "Babe Lou", "stop_ipa": "b"},
    {"id": "p2_gl", "onset": "Lee glows", "coda": "league lows", "stop_ipa": "ɡ"},
    {"id": "p3_pl", "onset": "she played", "coda": "sheep laid", "stop_ipa": "p"},
    {"id": "p4_kl", "onset": "my clay", "coda": "Mike lay", "stop_ipa": "k"},
]

_FREQS = np.linspace(0.0, 0.5 * SR, N_BINS, dtype=np.float64)
_HF_MASK = _FREQS >= 1400.0


def _seq_without_boundaries(phones: list[dict[str, Any]]) -> list[tuple[str, int | None]]:
    return [(str(p["ipa"]), None if p.get("stress") is None else int(p["stress"])) for p in phones]


def _phone_summary(p: dict[str, Any]) -> dict[str, Any]:
    return {
        "word": p.get("word"),
        "word_idx": p.get("word_idx"),
        "ipa": p.get("ipa"),
        "arpabet": p.get("arpabet"),
        "allophone": p.get("allophone"),
        "stress": p.get("stress"),
        "is_func": bool(p.get("is_func", False)),
        "is_vowel": bool(p.get("is_vowel", False)),
        "is_word_initial": bool(p.get("is_word_initial", False)),
        "is_word_final": bool(p.get("is_word_final", False)),
        "cluster_len": int(p.get("cluster_len", 1)),
    }


def _find_target_quad(items: list[dict[str, Any]], stop_ipa: str) -> tuple[int, int, int, int]:
    """Return `(prev_v_idx, stop_idx, l_idx, next_v_idx)` inside plan/event sequence."""
    for i in range(1, len(items) - 2):
        if items[i]["ipa"] == stop_ipa and items[i + 1]["ipa"] == "l":
            return i - 1, i, i + 1, i + 2
    raise ValueError(f"Could not find ({stop_ipa}, l) in sequence: {[x['ipa'] for x in items]}")


def _kb_hash(arr: np.ndarray) -> str:
    return hashlib.sha1(np.asarray(arr, dtype=np.float32).tobytes()).hexdigest()[:12]


def _measure_transition(
    ctrl_log_env: np.ndarray,
    ctrl_voiced: np.ndarray,
    ctrl_bap: np.ndarray,
    re_log_env: np.ndarray,
    re_voiced: np.ndarray,
    re_bap: np.ndarray,
    spans: list[tuple[int, int, str, str]],
    idxs: tuple[int, int, int, int],
) -> dict[str, Any]:
    """Compute physical acoustics on both raw LarynxControl and vocoder re-analysis."""
    i_pv, i_st, i_l, i_nv = idxs
    pv_a, pv_b, _, _ = spans[i_pv]
    st_a, st_b, _, _ = spans[i_st]
    l_a, l_b, _, _ = spans[i_l]
    nv_a, nv_b, _, _ = spans[i_nv]

    def _calc(log_env: np.ndarray, voiced: np.ndarray, bap: np.ndarray) -> dict[str, Any]:
        cep = log_env_to_cep(log_env, n_cep=24)
        mean_db = np.mean(log_env, axis=1) * NEPER_TO_DB
        hf_db = np.mean(log_env[:, _HF_MASK], axis=1) * NEPER_TO_DB

        pv_db = float(np.mean(mean_db[pv_a:pv_b]))
        st_min_db = float(np.min(mean_db[st_a:st_b]))
        closure_dip_db = float(pv_db - st_min_db)

        st_len = max(1, st_b - st_a)
        k40 = max(1, int(round(0.40 * st_len)))
        st_clos_hf = float(np.mean(hf_db[st_a : st_a + k40]))
        st_tail_hf = float(np.mean(hf_db[st_b - k40 : st_b]))
        release_burst_hf_jump_db = float(st_tail_hf - st_clos_hf)

        st_voice_frac = float(np.mean(voiced[st_a:st_b]))

        # Stop -> /l/ cross-boundary jump and /l/ onset behavior (first 4 frames = 20 ms)
        l_on_b = min(l_b, l_a + 4)
        stop_to_l_cep_jump = float(np.linalg.norm(cep[l_a, 1:24] - cep[st_b - 1, 1:24]))
        l_onset_voice_frac = float(np.mean(voiced[l_a:l_on_b]))
        l_onset_bap02_mean = float(np.mean(bap[l_a:l_on_b, :3]))
        l_onset_db = float(np.mean(mean_db[l_a:l_on_b]))
        st_tail_db = float(np.mean(mean_db[st_b - k40 : st_b]))
        stop_to_l_level_step_db = float(l_onset_db - st_tail_db)

        # /l/ internal & /l/ -> vowel transition
        l_to_v_cep_jump = float(np.linalg.norm(cep[nv_a, 1:24] - cep[l_b - 1, 1:24]))
        l_internal_cep_delta = float(np.linalg.norm(cep[l_b - 1, 1:24] - cep[l_a, 1:24]))
        l_voice_frac = float(np.mean(voiced[l_a:l_b]))
        l_bap02_mean = float(np.mean(bap[l_a:l_b, :3]))

        return {
            "closure_dip_db": round(closure_dip_db, 3),
            "release_burst_hf_jump_db": round(release_burst_hf_jump_db, 3),
            "stop_voice_frac": round(st_voice_frac, 4),
            "stop_to_l_cep_jump": round(stop_to_l_cep_jump, 4),
            "stop_to_l_level_step_db": round(stop_to_l_level_step_db, 3),
            "l_onset_voice_frac": round(l_onset_voice_frac, 4),
            "l_onset_bap02_mean": round(l_onset_bap02_mean, 4),
            "l_to_v_cep_jump": round(l_to_v_cep_jump, 4),
            "l_internal_cep_delta": round(l_internal_cep_delta, 4),
            "l_voice_frac": round(l_voice_frac, 4),
            "l_bap02_mean": round(l_bap02_mean, 4),
        }

    return {
        "durations_ms": {
            "prev_vowel": round(float((pv_b - pv_a) * 5.0), 1),
            "stop": round(float((st_b - st_a) * 5.0), 1),
            "l": round(float((l_b - l_a) * 5.0), 1),
            "next_vowel": round(float((nv_b - nv_a) * 5.0), 1),
        },
        "control": _calc(ctrl_log_env, ctrl_voiced, ctrl_bap),
        "vocoded_reanalysis": _calc(re_log_env, re_voiced, re_bap),
    }


def _inspect_kb_buckets_native(events: list[Any], kb: Any, idx_tuple: tuple[int, int, int, int]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    labels = ("prev_vowel", "stop", "l", "next_vowel")
    for lbl, idx in zip(labels, idx_tuple):
        ev = events[idx]
        prev_ev = events[idx - 1] if idx > 0 else None
        next_ev = events[idx + 1] if idx + 1 < len(events) else None
        prev_pk = "sil" if (prev_ev is None or prev_ev.is_pause or ev.pause_prev_ms >= 25.0) else prev_ev.phone_key
        next_pk = "sil" if (next_ev is None or next_ev.is_pause or ev.pause_after_ms >= 25.0) else next_ev.phone_key
        prev_cls = classify_universal_art_class(prev_pk)
        next_cls = classify_universal_art_class(next_pk)
        base_ipa = strip_allophone_suffix(ev.ipa)
        pk = ev.phone_key or f"{ev.lang}:{ev.allophone or base_ipa}"
        ptag = normalize_prosody_tag(ev.lang, ev.prosody_tag, base_ipa)
        grp, tag = kb.lookup_candidates(prev_cls, pk, next_cls, ptag)
        pns_key = f"{prev_cls}|{pk}|{next_cls}|{ptag}"
        out[lbl] = {
            "ipa": ev.ipa,
            "allophone": ev.allophone,
            "phone_key": pk,
            "is_coda": bool(ev.is_coda),
            "word_pos": int(ev.word_pos),
            "same_word_prev": bool(ev.same_word_prev),
            "same_word_next": bool(ev.same_word_next),
            "prev_cls": int(prev_cls),
            "next_cls": int(next_cls),
            "ptag": int(ptag),
            "medoid_lookup_tag": tag,
            "pns_key": pns_key,
            "ridge_exact_pns_hit": bool(pns_key in kb.w_pns),
            "n_medoids": int(len(grp.cep)) if grp is not None else 0,
            "group_tokens": int(grp.total_tokens) if grp is not None else 0,
            "group_cep_sha1": _kb_hash(grp.cep) if grp is not None else None,
        }
    return out


def _synth_native_pair(text: str, stop_ipa: str, focus_spans: list[tuple[int, int]] | None = None) -> dict[str, Any]:
    plan = plan_en_v2(text, focus_spans=focus_spans)
    runs_override = [("en", plan["units"])] if focus_spans is not None else None
    wav, ctrl, meta = synthesize_multilingual_native(
        text,
        runs_override=runs_override,
        base_policy="sf",
        quality_tier="realtime",
        target_profile=None,
        seed=2026,
        return_events=True,
    )
    events = [ev for ev in meta["events"] if not ev.is_pause]
    ev_items = [{"ipa": ev.ipa, "allophone": ev.allophone} for ev in events]
    idxs = _find_target_quad(ev_items, stop_ipa)
    spans = [(int(ev.start_fr), int(ev.end_fr), ev.ipa, ev.allophone) for ev in events]

    re_env, _re_f0, re_voi, re_bap6 = analyze_true_harmonic_env(wav, sr=SR, hop=HOP, n_fft=N_FFT, bap_scale=0.50)
    n_min = min(len(ctrl.voiced), len(re_voi))
    kb = get_sf_native_multilingual_kb(SF_NATIVE_KO_KB_PATH)
    kb_info = _inspect_kb_buckets_native(events, kb, idxs) if kb is not None else {}

    trans = _measure_transition(
        ctrl.log_env[:n_min],
        ctrl.voiced[:n_min],
        ctrl.bap[:n_min],
        re_env[:n_min],
        re_voi[:n_min],
        re_bap6[:n_min, :5],
        spans,
        idxs,
    )
    return {
        "text": text,
        "focus_spans": focus_spans,
        "base_id": meta.get("base_id"),
        "n_samples": int(len(wav)),
        "phones": [_phone_summary(p) for p in plan["phones"]],
        "kb_buckets": kb_info,
        "transition": trans,
    }


def _synth_stage10_check(text: str, stop_ipa: str, focus_spans: list[tuple[int, int]] | None = None) -> dict[str, Any] | None:
    if not is_stage10_en_ready():
        return None
    from exp_20_pybot_larynx.crossling.en_prosody_stage10 import predict_en_prosody_stage10

    plan = plan_en_v2(text, focus_spans=focus_spans)
    kb10 = get_en_stage10_knowledge()
    assert kb10 is not None
    pro = predict_en_prosody_stage10(plan["units"] if focus_spans else text, base_f0_hz=float(kb10.speaker_f0_med_hz), seed=2026)
    ctrl, _sub = build_stage10_en_control(
        plan["units"] if focus_spans else text,
        base_f0_hz=float(kb10.speaker_f0_med_hz),
        params=SimpleNamespace(speed=1.0, pause_scale=1.0, seed=2026),
        project_to_zh_speaker=False,
    )
    phones = [p for p in pro["phones"]]
    idxs = _find_target_quad(phones, stop_ipa)
    spans = [(int(p["start_fr"]), int(p["end_fr"]), str(p["ipa"]), str(p["allophone"])) for p in phones]

    buckets = {}
    for lbl, idx in zip(("prev_vowel", "stop", "l", "next_vowel"), idxs):
        p = phones[idx]
        prev_p = phones[idx - 1] if idx > 0 else None
        next_p = phones[idx + 1] if idx + 1 < len(phones) else None
        prev_c = 0 if prev_p is None else classify_articulatory_class(str(prev_p.get("allophone") or prev_p["ipa"]))
        next_c = 0 if next_p is None else classify_articulatory_class(str(next_p.get("allophone") or next_p["ipa"]))
        allo = str(p.get("allophone") or resolve_en_allophone(p["ipa"], next_p["ipa"] if next_p else None, bool(next_p and next_p["word_idx"] == p["word_idx"])))
        st = 1 if p["stress"] == 1 else (2 if p["stress"] == 2 else 0)
        grp, tag = kb10.lookup_candidates(prev_c, allo, next_c, st)
        buckets[lbl] = {
            "allophone": allo,
            "key": f"{prev_c}|{allo}|{next_c}|{st}",
            "tag": tag,
            "group_tokens": int(grp.total_tokens) if grp is not None else 0,
            "group_cep_sha1": _kb_hash(grp.cep) if grp is not None else None,
        }
    return {
        "durations_ms": {
            lbl: round(float((spans[i][1] - spans[i][0]) * 5.0), 1)
            for lbl, i in zip(("prev_vowel", "stop", "l", "next_vowel"), idxs)
        },
        "kb_buckets": buckets,
        "stop_voice_frac_ctrl": round(float(np.mean(ctrl.voiced[spans[idxs[1]][0] : spans[idxs[1]][1]])), 4),
        "l_onset_voice_frac_ctrl": round(float(np.mean(ctrl.voiced[spans[idxs[2]][0] : min(spans[idxs[2]][1], spans[idxs[2]][0] + 4)])), 4),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    print("=== STEP 2: MINIMAL-PAIR FRONTEND & ACOUSTIC LOCALIZATION (FIXED sf, seed=2026) ===")
    for pair in MINIMAL_PAIRS:
        pid = pair["id"]
        stop_ipa = pair["stop_ipa"]
        p_on = plan_en_v2(pair["onset"])
        p_cd = plan_en_v2(pair["coda"])

        seq_on = _seq_without_boundaries(p_on["phones"])
        seq_cd = _seq_without_boundaries(p_cd["phones"])
        exact_ipa_match = [x[0] for x in seq_on] == [x[0] for x in seq_cd]
        exact_ipa_stress_match = seq_on == seq_cd

        focus_on = None
        if not exact_ipa_stress_match:
            # Check whether focusing word 0 (undoing EN_FUNCTION_WORDS weak-form / demotion) aligns stress
            w0_span = p_on["words"][0]["text_span"]
            if w0_span is not None:
                focus_on = [tuple(w0_span)]

        raw_on = _synth_native_pair(pair["onset"], stop_ipa, focus_spans=None)
        raw_cd = _synth_native_pair(pair["coda"], stop_ipa, focus_spans=None)
        matched_on = _synth_native_pair(pair["onset"], stop_ipa, focus_spans=focus_on) if focus_on else None

        s10_on = _synth_stage10_check(pair["onset"], stop_ipa, focus_spans=focus_on)
        s10_cd = _synth_stage10_check(pair["coda"], stop_ipa, focus_spans=None)

        entry = {
            "id": pid,
            "onset_text": pair["onset"],
            "coda_text": pair["coda"],
            "stop_ipa": stop_ipa,
            "seq_onset_raw": seq_on,
            "seq_coda_raw": seq_cd,
            "exact_ipa_match_raw": exact_ipa_match,
            "exact_ipa_stress_match_raw": exact_ipa_stress_match,
            "focus_spans_used_for_match": focus_on,
            "native_sf": {
                "onset_raw": raw_on,
                "coda_raw": raw_cd,
                "onset_stress_matched": matched_on,
            },
            "stage10_ljspeech_check": {
                "onset": s10_on,
                "coda": s10_cd,
            },
        }
        results.append(entry)

        ref_on = matched_on if matched_on is not None else raw_on
        sb_on = ref_on["kb_buckets"]["stop"]
        sb_cd = raw_cd["kb_buckets"]["stop"]
        tr_on = ref_on["transition"]
        tr_cd = raw_cd["transition"]
        print(f"\n[{pid}] '{pair['onset']}' vs '{pair['coda']}' | raw_ipa_eq={exact_ipa_match}, raw_ipa_stress_eq={exact_ipa_stress_match}")
        if not exact_ipa_stress_match:
            print(f"  raw onset seq={seq_on} vs coda seq={seq_cd} (focus-matched onset run included)")
        print(
            f"  stop KB bucket: onset={sb_on['pns_key']} ({sb_on['medoid_lookup_tag']}, sha={sb_on['group_cep_sha1']}, ridge={sb_on['ridge_exact_pns_hit']})"
            f" | coda={sb_cd['pns_key']} ({sb_cd['medoid_lookup_tag']}, sha={sb_cd['group_cep_sha1']}, ridge={sb_cd['ridge_exact_pns_hit']})"
        )
        print(
            f"  durs(ms) pv/st/l/nv: onset={tr_on['durations_ms']['prev_vowel']}/{tr_on['durations_ms']['stop']}/{tr_on['durations_ms']['l']}/{tr_on['durations_ms']['next_vowel']}"
            f" | coda={tr_cd['durations_ms']['prev_vowel']}/{tr_cd['durations_ms']['stop']}/{tr_cd['durations_ms']['l']}/{tr_cd['durations_ms']['next_vowel']}"
        )
        c_on, c_cd = tr_on["control"], tr_cd["control"]
        print(
            f"  ctrl stop: clos_dip={c_on['closure_dip_db']} vs {c_cd['closure_dip_db']} dB"
            f" | burst_hf={c_on['release_burst_hf_jump_db']} vs {c_cd['release_burst_hf_jump_db']} dB"
            f" | st_voi={c_on['stop_voice_frac']} vs {c_cd['stop_voice_frac']}"
        )
        print(
            f"  ctrl st->l: cep_jump={c_on['stop_to_l_cep_jump']} vs {c_cd['stop_to_l_cep_jump']}"
            f" | l_on_voi={c_on['l_onset_voice_frac']} vs {c_cd['l_onset_voice_frac']}"
            f" | l_on_bap={c_on['l_onset_bap02_mean']} vs {c_cd['l_onset_bap02_mean']}"
            f" | l->v_jump={c_on['l_to_v_cep_jump']} vs {c_cd['l_to_v_cep_jump']}"
        )

    payload = {
        "script": "tools/en_transition_exp/step2_minimal_pairs.py",
        "fixed_config": {
            "base_policy": "sf",
            "quality_tier": "realtime",
            "target_profile": None,
            "seed": 2026,
            "vocoder": "dynamic_coherent",
        },
        "pairs": results,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved: {OUT_JSON}")


if __name__ == "__main__":
    main()
