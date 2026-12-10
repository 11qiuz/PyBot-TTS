"""Stage 13 Native Zero-Mapping Multilingual Renderer (`zh` + `en` + pluggable languages).

Core design:
  - Pluggable `LanguageFrontend` modules (`zh`, `en`, and user-registered `ja`, `ko`, ...)
    emit unified `PhoneEvent` + F0 + voiced trajectories into ONE shared utterance timeline.
  - One cross-lingual Viterbi DP (`build_multilingual_native_control`) selects native tokens
    directly from the speaker's unified multilingual IPA bank (`knowledge_sf_native_stage13.npz`)
    with ZERO cross-speaker projection or multi-bank spectral patching.
  - One universal 4-rule IPA physical stack (`apply_multilingual_native_rules`) shapes glottal
    anti-buzz excitation, nasal zeros + VN coarticulation, obstruent crispness, and cep[0:18]
    intra/cross-lingual seam coarticulation.
  - Optional single-exit `apply_clone_to_control` when targeting an external voice (`BZNSYP`).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import re
from typing import Any, Sequence
import zlib

import numpy as np
from scipy.fft import dct
from scipy.signal import lfilter

from exp_20_pybot_larynx import HOP, N_BAP, N_BINS, SR
from exp_20_pybot_larynx.acoustics.knowledge import normalize_of
from exp_20_pybot_larynx.arbiter import (
    NEPER_TO_DB,
    OBSTRUENT_MANNERS,
    classify_onset_manner,
)
from exp_20_pybot_larynx.clone import (
    VoiceCloneProfile,
    apply_clone_to_control,
    load_base_speaker_profile,
)
from exp_20_pybot_larynx.crossling.en_prosody_stage10 import (
    PROSODY_EN_STAGE10_PATH,
    ProsodyEnStage10Model,
    get_en_prosody_stage10_model,
    predict_en_prosody_stage10,
)
from exp_20_pybot_larynx.crossling.en_stage10_renderer import (
    SF_ZH_PROFILE_PATH,
    _compute_expressive_drive,
    load_sf_bilingual_consistency,
)
from exp_20_pybot_larynx.expressive import (
    EMOTION_PROFILES,
    ExpressiveSegment,
    apply_emotion_to_control,
    apply_emotion_to_zh_prosody,
    build_breath_control,
    build_laugh_control,
    build_pause_control,
    build_sigh_control,
    parse_expressive_text,
)
from exp_20_pybot_larynx.frontend.prosody_rules import (
    _CF0_VOICED_ST,
    _CF0_VOICELESS_ST,
    _F0_AR1_SIGMA,
    _catmull_rom_5pt,
    _catmull_rom_7pt,
    _safe_plan_v13,
)
from exp_20_pybot_larynx.frontend.prosody_stage7 import predict_prosody_stage7
from exp_20_pybot_larynx.larynx.synth import LarynxControl
from exp_20_pybot_larynx.larynx.synth_v2 import synthesize_larynx_v2
from exp_20_pybot_larynx.multilingual.ja_frontend import JapaneseFrontend, is_ja_frontend_ready
from exp_20_pybot_larynx.multilingual.ko_frontend import KoreanFrontend, is_ko_frontend_ready
from exp_20_pybot_larynx.multilingual.knowledge_ipa_native import (
    MultilingualIPAKnowledge,
    SF_NATIVE_JA_KB_PATH,
    SF_NATIVE_KB_PATH,
    build_multilingual_native_control,
    extract_target_timbre_prior,
    get_default_multilingual_kb,
    get_multilingual_kb,
    get_sf_native_multilingual_kb,
)
from exp_20_pybot_larynx.multilingual.native_rules import apply_multilingual_native_rules
from exp_20_pybot_larynx.multilingual.vowel_hiatus import prepare_english_hiatus, preserve_english_hiatus
from exp_20_pybot_larynx.multilingual.schema import (
    PhoneEvent,
    get_language_frontend,
    lookup_ipa_info,
    normalize_prosody_tag,
    register_language_frontend,
)
from exp_v5_arch import crossling_frontend as cf

_PUNCT_AFTER_RE = re.compile(r"^[，,、。\.！!？\?；;：:…—\"'\u201d\u2019\u300d\u300f\uff09\u3011\]) ]+")
_LANG_TAG_RE = re.compile(r"\[lang:([a-zA-Z]{2,4})\](.*?)\[/lang\]", re.DOTALL)
_SHORT_LANG_TAG_RE = re.compile(r"\[(zh|en|ja|ko)\](.*?)\[/\1\]", re.DOTALL | re.IGNORECASE)
_KANA_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\u31f0-\u31ff\uff66-\uff9f]")
_HANGUL_RE = re.compile(r"[\uac00-\ud7af\u1100-\u11ff\u3130-\u318f]")
_JA_CLAUSE_SPLIT_RE = re.compile(r"([^，,、。！？!?；;]+[，,、。！？!?；;]*)")
_EN_WORD_RUN_RE = re.compile(r"([A-Za-z][A-Za-z0-9'\-]*(?:\s+[A-Za-z][A-Za-z0-9'\-]*)*)")
_GLIDES_ZH = frozenset({"j", "w", "ɥ"})
_NASALS_ZH = frozenset({"n", "ŋ"})
_SF_PHASOR_CACHE: np.ndarray | None = None
_SF_PHASOR_LOADED: bool = False
_BASE_PHASOR_CACHE: dict[str, np.ndarray | None] = {}
MALE_EN_P4_KB_PATH = Path(__file__).resolve().parent / "knowledge_male_en_p4.npz"
MALE_EN_P4_DRY_PROFILE_PATH = Path(__file__).resolve().parent / "male_en_p4_dry_profile.json"
SF_EN_P4_KB_PATH = Path(__file__).resolve().parent / "knowledge_sf_en_p4.npz"
SF_EN_P4_DRY_PROFILE_PATH = Path(__file__).resolve().parent / "sf_en_p4_dry_profile.json"
_DB_TO_NEPER = 1.0 / NEPER_TO_DB
_SEAM_DCT18 = dct(np.eye(N_BINS, dtype=np.float64), type=2, norm="ortho", axis=1)[:, :18]


@dataclass(frozen=True)
class SeamParams:
    """Parameters for Stage 13 cross-lingual run-level equalization & seam bridging."""

    enabled: bool = True
    run_level_eq: bool = True
    run_level_max_boost_db: float = 4.8
    run_level_max_cut_db: float = 5.0
    run_level_uv_ratio: float = 0.40
    run_level_taper_frames: int = 10
    seam_window_ms: float = 140.0
    f0_anchor_strength: float = 0.92
    f0_max_shift_st: float = 5.0
    f0_search_ms: float = 120.0
    voiced_level_blend: float = 0.85
    cep_bridge_k: int = 18
    cep_bridge_half_w: int = 4
    cep_bridge_blend: float = 0.65


DEFAULT_SEAM_PARAMS = SeamParams()


def slew_limit_voiced_f0(
    f0_hz: np.ndarray,
    voiced: np.ndarray,
    *,
    max_step_st: float = 0.65,
    n_iter: int = 12,
) -> None:
    """Relax only single-frame voiced F0 jumps exceeding `max_step_st` while preserving global range."""
    if max_step_st <= 0.0 or n_iter <= 0 or len(f0_hz) < 3:
        return
    vm = np.asarray(voiced, dtype=bool) & (np.asarray(f0_hz, dtype=np.float64) > 40.0)
    if not np.any(vm):
        return
    vi = vm.astype(np.int8)
    dv = np.diff(np.pad(vi, (1, 1)))
    for s, e in zip(np.flatnonzero(dv == 1), np.flatnonzero(dv == -1)):
        if (e - s) < 3:
            continue
        lf0 = 12.0 * np.log2(f0_hz[s:e] / 200.0)
        for _ in range(int(n_iter)):
            diffs = np.diff(lf0)
            bad = np.abs(diffs) > max_step_st
            if not np.any(bad):
                break
            excess = np.where(bad, diffs - np.sign(diffs) * max_step_st, 0.0)
            corr = np.zeros_like(lf0)
            corr[:-1] += 0.45 * excess
            corr[1:] -= 0.45 * excess
            lf0 = lf0 + corr
        f0_hz[s:e] = np.clip(200.0 * (2.0 ** (lf0 / 12.0)), 60.0, 480.0)


def get_sf_coherent_phasor() -> np.ndarray | None:
    """Load SF speaker harmonic glottal phase spectrum once."""
    global _SF_PHASOR_CACHE, _SF_PHASOR_LOADED
    if not _SF_PHASOR_LOADED:
        _SF_PHASOR_LOADED = True
        if SF_ZH_PROFILE_PATH.is_file():
            prof = VoiceCloneProfile.from_json(SF_ZH_PROFILE_PATH.read_text(encoding="utf-8"))
            _SF_PHASOR_CACHE = prof.reconstruct_coherent_phasor()
    return _SF_PHASOR_CACHE


def _is_male_en_p4_kb(kb: MultilingualIPAKnowledge | None) -> bool:
    """Return True when `kb` is the cached pure-English P4 male acoustic bank."""
    return bool(kb is not None and MALE_EN_P4_KB_PATH.is_file() and kb is get_sf_native_multilingual_kb(MALE_EN_P4_KB_PATH))


def _is_sf_en_p4_kb(kb: MultilingualIPAKnowledge | None) -> bool:
    """Return True when `kb` is the cached pure-English P5 female acoustic bank."""
    return bool(kb is not None and SF_EN_P4_KB_PATH.is_file() and kb is get_sf_native_multilingual_kb(SF_EN_P4_KB_PATH))


def get_coherent_phasor_for_base(
    base_id: str = "sf",
    *,
    hq_packs_dir: Path | str | None = None,
    use_male_en_p4: bool = False,
    use_sf_en_p4: bool = False,
) -> np.ndarray | None:
    """Load cached harmonic glottal phase spectrum for a base speaker ID (`sf`, `male`, `zhen_*`)."""
    low = str(base_id or "sf").strip().lower()
    if low in ("", "sf", "sf_female", "sf_female_s15", "female"):
        if use_sf_en_p4 and SF_EN_P4_DRY_PROFILE_PATH.is_file():
            if "sf_en_p4" not in _BASE_PHASOR_CACHE:
                prof = VoiceCloneProfile.from_json(SF_EN_P4_DRY_PROFILE_PATH.read_text(encoding="utf-8"))
                _BASE_PHASOR_CACHE["sf_en_p4"] = prof.reconstruct_coherent_phasor()
            return _BASE_PHASOR_CACHE["sf_en_p4"]
        return get_sf_coherent_phasor()
    canon = "male" if low in ("male", "male_s16") else str(base_id).strip()
    if canon == "male" and use_male_en_p4 and MALE_EN_P4_DRY_PROFILE_PATH.is_file():
        if "male_en_p4" not in _BASE_PHASOR_CACHE:
            prof = VoiceCloneProfile.from_json(MALE_EN_P4_DRY_PROFILE_PATH.read_text(encoding="utf-8"))
            _BASE_PHASOR_CACHE["male_en_p4"] = prof.reconstruct_coherent_phasor()
        return _BASE_PHASOR_CACHE["male_en_p4"]
    cache_key = canon if hq_packs_dir is None else f"{canon}::{hq_packs_dir}"
    if cache_key in _BASE_PHASOR_CACHE:
        return _BASE_PHASOR_CACHE[cache_key]

    phasor: np.ndarray | None = None
    if canon == "male":
        male_zh_p = Path(__file__).resolve().parent / "male_s16_zh_profile.json"
        if male_zh_p.is_file():
            prof = VoiceCloneProfile.from_json(male_zh_p.read_text(encoding="utf-8"))
            phasor = prof.reconstruct_coherent_phasor()
    if phasor is None:
        from exp_20_pybot_larynx.multilingual.base_selector import get_default_base_router

        try:
            want_hq = canon.startswith("zhen_") or (hq_packs_dir is not None)
            prof = get_default_base_router(
                hq_packs_dir=hq_packs_dir, include_hq_packs=want_hq
            ).load_base_source_profile(canon, lang="zh")
            if prof is not None:
                phasor = prof.reconstruct_coherent_phasor()
        except KeyError:
            phasor = None
    if phasor is None:
        phasor = get_sf_coherent_phasor()
    _BASE_PHASOR_CACHE[cache_key] = phasor
    return phasor


def _infer_route_lang(text: str, runs_override: Sequence[Any] | None = None) -> str:
    """Determine router language (`ja`/`ko` isolate 4-lang bases; `en`/`zh` allow 4-register ZH+EN)."""
    if runs_override is not None:
        langs: list[str] = []
        for r in runs_override:
            lg = str(getattr(r, "lang", "") or (r.get("lang", "") if isinstance(r, dict) else "")).strip().lower()
            if lg:
                langs.append(lg)
        if "ja" in langs:
            return "ja"
        if "ko" in langs:
            return "ko"
        if langs and all(lg == "en" for lg in langs):
            return "en"
        return "zh"

    txt = str(text or "")
    low = txt.lower()
    if "[ja]" in low or "[lang:ja]" in low or _KANA_RE.search(txt):
        return "ja"
    if "[ko]" in low or "[lang:ko]" in low or _HANGUL_RE.search(txt):
        return "ko"
    if not re.search(r"[\u4e00-\u9fff]", txt) and re.search(r"[a-zA-Z]", txt):
        return "en"
    return "zh"


def _is_multiregister_policy(pol_low: str) -> bool:
    """Return True only when caller explicitly opts into M11 4-register ZH+EN packs."""
    return (
        pol_low == "auto_multiregister"
        or pol_low in ("bass", "baritone", "alto", "bright")
        or pol_low.startswith("zhen_")
    )


def _is_pure_zh_utterance(
    raw_txt: str,
    r_ov: Sequence[Any] | None = None,
    r_lang: str | None = None,
) -> bool:
    """Return True if the utterance contains only Mandarin speech (ignoring inline bracket tags)."""
    if r_ov is not None:
        return bool(r_ov) and all(str(lg).strip().lower() == "zh" for lg, _ in r_ov)
    eff_lang = str(r_lang if r_lang is not None else _infer_route_lang(raw_txt, runs_override=r_ov)).strip().lower()
    if eff_lang != "zh":
        return False
    stripped = re.sub(r"\[[^\]]*\]", "", str(raw_txt or ""))
    if re.search(r"[A-Za-z]", stripped) or _KANA_RE.search(stripped) or _HANGUL_RE.search(stripped):
        return False
    return True


def _unpack_base_choice(
    choice: tuple[Any, ...],
) -> tuple[str, str, str, dict[str, float], dict[str, dict[str, float]], MultilingualIPAKnowledge, str | None]:
    """Accept both 7-tuple (`..., fallback_reason`) and legacy 6-tuple monkeypatched `_resolve_base_choice`."""
    if len(choice) == 6:
        b, sp, rsn, d, gd, kb_obj = choice
        return b, sp, rsn, d, gd, kb_obj, None
    b, sp, rsn, d, gd, kb_obj, fb = choice[:7]
    return b, sp, rsn, d, gd, kb_obj, fb


def _apply_base_meta(
    meta: dict[str, Any],
    *,
    base_id: str,
    base_spec_id: str,
    base_policy: str,
    route_reason: str,
    route_dists: dict[str, float],
    route_gdists: dict[str, dict[str, float]],
    fallback_reason: str | None = None,
) -> None:
    """Populate canonical base routing metadata fields in-place."""
    meta["base_id"] = base_id
    meta["base_spec_id"] = base_spec_id
    meta["base_policy"] = str(base_policy)
    meta["base_route_reason"] = route_reason
    meta["base_distances"] = route_dists
    meta["base_group_distances"] = route_gdists
    meta["base_fallback_reason"] = fallback_reason


def _resolve_base_choice(
    *,
    base_policy: str = "sf",
    target_profile: VoiceCloneProfile | None = None,
    knowledge: MultilingualIPAKnowledge | None = None,
    kb_path: Path | str | None = None,
    route_lang: str = "zh",
    hq_packs_dir: Path | str | None = None,
) -> tuple[str, str, str, dict[str, float], dict[str, dict[str, float]], MultilingualIPAKnowledge, str | None]:
    """Resolve active base ID, router diagnostics, `MultilingualIPAKnowledge`, and optional fallback reason."""
    pol_raw = str(base_policy or "sf").strip()
    pol_low = pol_raw.lower()

    if knowledge is not None or kb_path is not None:
        kb = knowledge or get_sf_native_multilingual_kb(kb_path)  # type: ignore[arg-type]
        if kb is None:
            raise FileNotFoundError(f"Native multilingual KB not found at {kb_path or SF_NATIVE_KB_PATH}")
        if pol_low in ("male", "male_s16") or (
            pol_low == "auto" and abs(float(kb.speaker_f0_med_hz) - 141.9) < 25.0
        ):
            return "male", "male_s16", "explicit_knowledge", {}, {}, kb, None
        if pol_low in ("", "sf", "sf_female", "sf_female_s15", "female", "auto"):
            return "sf", "sf_female_s15", "explicit_knowledge", {}, {}, kb, None
        return pol_raw, pol_raw, "explicit_knowledge", {}, {}, kb, None

    if pol_low in ("", "sf", "sf_female", "sf_female_s15", "female"):
        if route_lang == "en" and SF_EN_P4_KB_PATH.is_file():
            kb = get_sf_native_multilingual_kb(SF_EN_P4_KB_PATH)
        else:
            kb = get_default_multilingual_kb()
        if kb is None:
            raise FileNotFoundError(f"Native multilingual KB not found at {SF_NATIVE_KB_PATH}")
        return "sf", "sf_female_s15", "policy_explicit", {}, {}, kb, None

    from exp_20_pybot_larynx.multilingual.base_selector import canonical_base_id, get_default_base_router

    want_hq = _is_multiregister_policy(pol_low) or (hq_packs_dir is not None)
    router = get_default_base_router(hq_packs_dir=hq_packs_dir, include_hq_packs=want_hq)
    decision = router.select(
        target_profile,
        base_policy=pol_raw,
        lang=route_lang,
        require_available=True,
    )
    resolved_id = canonical_base_id(decision.base_id)
    if resolved_id == "male" and route_lang == "en" and MALE_EN_P4_KB_PATH.is_file():
        kb = get_sf_native_multilingual_kb(MALE_EN_P4_KB_PATH)
    elif resolved_id == "sf" and route_lang == "en" and SF_EN_P4_KB_PATH.is_file():
        kb = get_sf_native_multilingual_kb(SF_EN_P4_KB_PATH)
    else:
        kb = get_multilingual_kb(resolved_id, hq_packs_dir=hq_packs_dir) or get_sf_native_multilingual_kb(decision.kb_path)
    if kb is None:
        raise FileNotFoundError(f"Native multilingual KB not found for base {decision.base_id!r} at {decision.kb_path}")
    return (
        resolved_id,
        decision.base_id,
        decision.reason,
        dict(decision.distances),
        dict(decision.group_distances),
        kb,
        decision.fallback_reason,
    )


def _silence_control(n_frames: int) -> LarynxControl:
    n_fr = max(0, int(n_frames))
    return LarynxControl(
        f0_hz=np.zeros(n_fr, dtype=np.float64),
        voiced=np.zeros(n_fr, dtype=bool),
        log_env=np.full((n_fr, N_BINS), -16.0, dtype=np.float64),
        bap=np.full((n_fr, N_BAP), 0.99, dtype=np.float64),
        glottal_tilt_db_per_oct=np.zeros(n_fr, dtype=np.float64),
        jitter_frac=np.full(n_fr, 0.0055, dtype=np.float64),
        shimmer_frac=np.full(n_fr, 0.025, dtype=np.float64),
        n_samples=n_fr * HOP,
        rd=np.ones(n_fr, dtype=np.float64),
    )


def _extract_zh_subtext(norm_text: str, run_units: list[dict[str, Any]]) -> str:
    spans = [u.get("text_span") for u in run_units if isinstance(u.get("text_span"), list) and len(u["text_span"]) == 2]
    if spans and len(spans) == len(run_units):
        s0 = max(0, int(spans[0][0]))
        s1 = min(len(norm_text), int(spans[-1][1]))
        m = _PUNCT_AFTER_RE.match(norm_text[s1:])
        extra = m.group(0).strip() if m else ""
        sub = (norm_text[s0:s1] + extra).strip()
        if sub:
            return sub
    return "".join(str(u.get("hanzi") or u.get("token") or "") for u in run_units)


def _split_final_frames(f_ipas: tuple[str, ...], n_fi: int) -> list[int]:
    """Allocate frame counts across 1, 2, or 3 IPA segments inside one Mandarin final."""
    if len(f_ipas) <= 1 or n_fi <= len(f_ipas):
        out = [1] * max(1, len(f_ipas))
        diff = n_fi - sum(out)
        if out:
            out[0] = max(1, out[0] + diff)
        return out

    if len(f_ipas) == 2:
        p0, p1 = f_ipas
        if p0 in _GLIDES_ZH:
            g = max(2, min(n_fi - 2, int(round(0.24 * n_fi))))
            return [g, max(1, n_fi - g)]
        if p1 in _NASALS_ZH:
            c = max(2, min(n_fi - 2, int(round(0.38 * n_fi))))
            return [max(1, n_fi - c), c]
        off = max(2, min(n_fi - 2, int(round(0.42 * n_fi))))
        return [max(1, n_fi - off), off]

    # 3-phone final: medial glide + nucleus vowel + nasal/offglide
    g = max(1, int(round(0.20 * n_fi)))
    c = max(1, int(round(0.32 * n_fi)))
    while g + c > n_fi - 2 and (g > 1 or c > 1):
        if c > g and c > 1:
            c -= 1
        elif g > 1:
            g -= 1
        else:
            break
    return [g, max(1, n_fi - g - c), c]


class MandarinFrontend:
    """Mandarin (`zh`) LanguageFrontend plugin producing IPA PhoneEvents."""

    lang: str = "zh"

    def plan_run(
        self,
        text_or_units: Any,
        *,
        base_f0_hz: float,
        speed: float = 1.0,
        pause_scale: float = 1.0,
        seed: int = 2026,
        clause_pos: tuple[float, float] = (0.0, 1.0),
        is_clause_final: bool = True,
        start_fr: int = 0,
        expressive_seg: ExpressiveSegment | None = None,
        stability: float = 0.55,
        continues_after: bool = False,
    ) -> tuple[list[PhoneEvent], np.ndarray, np.ndarray]:
        if isinstance(text_or_units, str):
            zh_text = text_or_units
        elif isinstance(text_or_units, tuple) and len(text_or_units) == 2:
            zh_text = _extract_zh_subtext(str(text_or_units[0]), list(text_or_units[1]))
        else:
            zh_text = "".join(str(u.get("hanzi") or u.get("token") or "") for u in text_or_units)

        class _F0Holder:
            def __init__(self, f0: float) -> None:
                self.speaker_f0_med_hz = f0

        pro = predict_prosody_stage7(zh_text, _F0Holder(base_f0_hz), style="auto", continues_after=continues_after)
        focus_lvls = [0] * len(pro["units"])
        if expressive_seg is not None:
            pro, focus_lvls = apply_emotion_to_zh_prosody(pro, expressive_seg, stability=stability, seed=seed)

        raw_units = pro["units"]
        n_u = len(raw_units)
        eff_speed = max(0.60, min(1.60, float(speed)))
        eff_pause = max(0.40, min(2.00, float(pause_scale)))

        events: list[PhoneEvent] = []
        f0_chunks: list[np.ndarray] = []
        voi_chunks: list[np.ndarray] = []
        cur_fr = int(start_fr)
        prev_voiced_end_hz: float | None = None
        prev_pause_ms = 0.0

        for idx, u in enumerate(raw_units):
            o, f = normalize_of(str(u.get("onset", "")), str(u.get("final", "")))
            tone = int(u.get("tone") or 1)
            dur_ms = max(60.0, float(u.get("duration_ms", 180.0)) / eff_speed)
            n_syl = max(3, int(round(dur_ms / 5.0)))
            o_ipas = cf.PINYIN_ONSET_TO_IPA.get(o, ()) if o else ()
            f_ipas = cf.PINYIN_FINAL_TO_IPA.get(f, ("ə",))

            if o_ipas:
                raw_on_ms = max(15.0, float(u.get("onset_ms", 50.0)) / eff_speed)
                n_on = max(1, min(n_syl - len(f_ipas), int(round(raw_on_ms / 5.0))))
            else:
                n_on = 0

            n_fi = max(len(f_ipas), n_syl - n_on)
            n_syl = n_on + n_fi
            manner = classify_onset_manner(o) if o else "zero"

            u_fi = np.linspace(0.0, 1.0, n_fi) if n_fi > 1 else np.array([0.5], dtype=np.float64)
            if "f0_7pt_st" in u:
                fi_st = _catmull_rom_7pt(u_fi, np.asarray(u["f0_7pt_st"], dtype=np.float64))
            else:
                fi_st = _catmull_rom_5pt(u_fi, np.asarray(u["f0_5pt_st"], dtype=np.float64))

            if o and n_fi >= 3:
                k_cf0 = min(5, n_fi)
                decay = np.exp(-np.arange(k_cf0, dtype=np.float64) * 5.0 / 12.0)
                if manner in ("stop_asp", "affr_asp", "fric"):
                    fi_st[:k_cf0] += _CF0_VOICELESS_ST * decay
                elif manner in ("nasal", "liquid"):
                    fi_st[:k_cf0] += _CF0_VOICED_ST * decay
                elif manner in ("stop_unasp", "affr_unasp"):
                    fi_st[:k_cf0] += 0.25 * _CF0_VOICELESS_ST * decay

            fi_hz = np.clip(base_f0_hz * (2.0 ** (fi_st / 12.0)), 65.0, 440.0)
            f0_seg = np.empty(n_syl, dtype=np.float64)
            f0_seg[n_on:] = fi_hz
            if n_on > 0:
                if manner in ("nasal", "liquid") and prev_voiced_end_hz is not None:
                    f0_seg[:n_on] = np.linspace(0.65 * prev_voiced_end_hz + 0.35 * fi_hz[0], fi_hz[0], n_on, endpoint=False)
                else:
                    f0_seg[:n_on] = fi_hz[0]

            voi_seg = np.ones(n_syl, dtype=bool)
            if o and manner in OBSTRUENT_MANNERS and n_on > 0:
                uv_f = float(u.get("onset_uv_frac", 0.78))
                uv_n = max(1, min(n_on, int(round(uv_f * n_on))))
                voi_seg[:uv_n] = False
                f0_seg[:uv_n] = 0.0

            brk = int(u.get("prosodic_break", 0))
            t_uv = 0 if brk < 3 else (1 if brk == 3 else 2)
            if t_uv > 0 and n_fi >= 8:
                t_uv = min(t_uv, n_fi - 6)
                voi_seg[-t_uv:] = False
                f0_seg[-t_uv:] = 0.0

            if prev_voiced_end_hz is not None:
                if voi_seg[0] and n_on == 0 and f0_seg[0] > 50.0:
                    k_sm = min(4, n_syl)
                    w = np.linspace(0.30, 0.0, k_sm)
                    f0_seg[:k_sm] = (1.0 - w) * f0_seg[:k_sm] + w * prev_voiced_end_hz
                elif n_on < n_syl and manner in OBSTRUENT_MANNERS:
                    k_sm = min(3, n_syl - n_on)
                    w = np.linspace(0.10, 0.0, k_sm)
                    f0_seg[n_on : n_on + k_sm] = (1.0 - w) * f0_seg[n_on : n_on + k_sm] + w * prev_voiced_end_hz

            raw_p = float(u.get("pause_after_ms", 0.0))
            p_ms = (raw_p * eff_pause) if idx < n_u - 1 else 0.0
            gain_db = float(u.get("gain_db", 0.0)) + (1.2 if focus_lvls[idx] > 0 else 0.0)

            syl_phones: list[tuple[str, int, int, bool]] = []
            offset = 0
            if o_ipas:
                syl_phones.append((o_ipas[0], cur_fr, cur_fr + n_on, False))
                offset = n_on
            fi_alloc = _split_final_frames(f_ipas, n_fi)
            f_cursor = cur_fr + offset
            for fi_idx, (f_ipa, f_len) in enumerate(zip(f_ipas, fi_alloc)):
                is_v = f_ipa not in _GLIDES_ZH and f_ipa not in _NASALS_ZH
                syl_phones.append((f_ipa, f_cursor, f_cursor + f_len, is_v))
                f_cursor += f_len

            word_id = f"zh_{idx}_{o}_{f}"
            n_sp = len(syl_phones)
            for p_k, (ipa_s, sa, sb, is_v) in enumerate(syl_phones):
                wpos = 0 if n_sp == 1 else (1 if p_k == 0 else (3 if p_k == n_sp - 1 else 2))
                is_last_ph = p_k == n_sp - 1
                ptag = normalize_prosody_tag("zh", tone, ipa_s)
                events.append(
                    PhoneEvent(
                        ipa=ipa_s,
                        allophone=ipa_s,
                        lang="zh",
                        phone_key=f"zh:{ipa_s}",
                        prosody_tag=ptag,
                        start_fr=sa,
                        end_fr=sb,
                        word_id=word_id,
                        word_pos=wpos,
                        is_vowel=is_v,
                        is_coda=False,
                        is_func_word=False,
                        is_phrase_final=(is_last_ph and (brk >= 2 or p_ms >= 20.0 or (is_clause_final and idx == n_u - 1))),
                        is_pause=False,
                        pause_prev_ms=prev_pause_ms if p_k == 0 else 0.0,
                        pause_after_ms=p_ms if is_last_ph else 0.0,
                        same_word_prev=p_k > 0,
                        same_word_next=p_k + 1 < n_sp,
                        gain_db=gain_db,
                    )
                )

            f0_chunks.append(f0_seg)
            voi_chunks.append(voi_seg)
            cur_fr += n_syl

            if idx < n_u - 1 and p_ms >= 20.0:
                n_p = max(1, int(round(p_ms / 5.0)))
                events.append(
                    PhoneEvent(
                        ipa="sil", allophone="sil", lang="zh", phone_key="sil", prosody_tag=0,
                        start_fr=cur_fr, end_fr=cur_fr + n_p, is_pause=True,
                        pause_prev_ms=p_ms, pause_after_ms=p_ms,
                    )
                )
                f0_chunks.append(np.zeros(n_p, dtype=np.float64))
                voi_chunks.append(np.zeros(n_p, dtype=bool))
                cur_fr += n_p
                prev_voiced_end_hz = None
                prev_pause_ms = p_ms
            else:
                prev_voiced_end_hz = float(f0_seg[-1]) if voi_seg[-1] and f0_seg[-1] > 50.0 else None
                prev_pause_ms = 0.0

        f0_all = np.concatenate(f0_chunks) if f0_chunks else np.zeros(0, dtype=np.float64)
        voi_all = np.concatenate(voi_chunks) if voi_chunks else np.zeros(0, dtype=bool)
        if _F0_AR1_SIGMA > 0.0 and len(f0_all) > 4:
            rng_u = np.random.default_rng(zlib.crc32(f"s13_zh|{int(seed)}|{n_u}".encode("utf-8")) & 0xFFFFFFFF)
            rho = 0.72
            eps = rng_u.normal(0.0, _F0_AR1_SIGMA * np.sqrt(1.0 - rho * rho), size=len(f0_all))
            ar1 = lfilter((1.0,), (1.0, -rho), eps)
            vm = voi_all & (f0_all > 50.0)
            f0_all[vm] = np.clip(f0_all[vm] * (2.0 ** (np.clip(ar1[vm], -0.45, 0.45) / 12.0)), 65.0, 440.0)
        return events, f0_all, voi_all


class EnglishFrontend:
    """English (`en`) LanguageFrontend plugin producing IPA PhoneEvents via conversational prosody."""

    lang: str = "en"

    def __init__(self, prosody_model: ProsodyEnStage10Model | None = None) -> None:
        self._prosody_model = prosody_model

    def plan_run(
        self,
        text_or_units: Any,
        *,
        base_f0_hz: float,
        speed: float = 1.0,
        pause_scale: float = 1.0,
        seed: int = 2026,
        clause_pos: tuple[float, float] = (0.0, 1.0),
        is_clause_final: bool = True,
        start_fr: int = 0,
        is_question: bool | None = None,
        embedded_in_zh: bool = False,
        expressive_drive: float | None = None,
        range_scale: float = 1.0,
        expressive_seg: ExpressiveSegment | None = None,
    ) -> tuple[list[PhoneEvent], np.ndarray, np.ndarray]:
        mdl = self._prosody_model or get_en_prosody_stage10_model(PROSODY_EN_STAGE10_PATH)
        # Anchor English F0 gently relative to speaker Mandarin baseline (~+2% natural EN lift)
        eff_base = float(np.clip(base_f0_hz * (1.02 if embedded_in_zh else 1.03), 65.0, 440.0))
        eff_rate = float(np.clip(speed * (1.04 if embedded_in_zh else 1.12), 0.60, 1.60))
        eff_range_scale = range_scale * (1.05 if not embedded_in_zh else 1.0)
        focus_spans = None

        if expressive_seg is not None:
            focus_spans = expressive_seg.focus_spans or None
            if expressive_seg.intensity > 1e-4:
                e_prof = EMOTION_PROFILES.get(expressive_seg.emotion, EMOTION_PROFILES["neutral"])
                sc = float(expressive_seg.intensity)
                eff_base = float(np.clip(eff_base * (2.0 ** ((float(e_prof["f0_shift_st"]) * sc) / 12.0)), 65.0, 460.0))
                eff_range_scale = float(np.clip(eff_range_scale * (1.0 + (float(e_prof["f0_range_scale"]) - 1.0) * sc), 0.45, 1.50))
                eff_rate = float(np.clip(eff_rate * (1.0 + (float(e_prof["speed_scale"]) - 1.0) * sc), 0.60, 1.60))

        pro = predict_en_prosody_stage10(
            text_or_units,
            base_f0_hz=eff_base,
            rate=eff_rate,
            pause_scale=pause_scale,
            range_scale=eff_range_scale,
            clause_pos=clause_pos,
            is_clause_final=is_clause_final,
            is_question=is_question,
            focus_spans=focus_spans,
            include_pauses=True,
            seed=seed,
            model=mdl,
            embedded_in_zh=embedded_in_zh,
            expressive_drive=expressive_drive,
        )
        n_fr = int(pro["n_frames"])
        if n_fr <= 0:
            return [], np.zeros(0, dtype=np.float64), np.zeros(0, dtype=bool)

        f0_hz = np.asarray(pro["f0_hz"], dtype=np.float64).copy()
        voiced = f0_hz > 40.0
        phones = pro["phones"]
        spans = pro["phone_spans"]
        events: list[PhoneEvent] = []
        offset = int(start_fr)
        prev_pause_ms = 0.0

        for idx_s, sp in enumerate(spans):
            a = int(sp["start_fr"])
            b = int(sp["end_fr"])
            if sp.get("is_pause", False) or int(sp.get("phone_idx", -1)) < 0:
                events.append(
                    PhoneEvent(
                        ipa="sil", allophone="sil", lang="en", phone_key="sil", prosody_tag=0,
                        start_fr=offset + a, end_fr=offset + b, is_pause=True,
                        pause_prev_ms=(b - a) * 5.0, pause_after_ms=(b - a) * 5.0,
                    )
                )
                voiced[a:b] = False
                f0_hz[a:b] = 0.0
                prev_pause_ms = (b - a) * 5.0
                continue

            pi = int(sp["phone_idx"])
            ph = phones[pi]
            ipa = str(ph.get("ipa", "ə"))
            allo_raw = str(ph.get("allophone") or ipa)
            is_coda = allo_raw.endswith("_coda")
            info = lookup_ipa_info(ipa)
            if info.voiceless_obstruent:
                voiced[a:b] = False
                f0_hz[a:b] = 0.0

            n_w_ph = int(ph.get("word_n_phones", 1))
            if n_w_ph <= 1:
                wpos = 0
            elif ph.get("is_word_initial", False):
                wpos = 1
            elif ph.get("is_word_final", False):
                wpos = 3
            else:
                wpos = 2

            p_after = float(ph.get("pause_after_ms", 0.0))
            ptag = normalize_prosody_tag("en", ph.get("stress", 0), ipa)
            is_func = bool(ph.get("is_func", False))
            is_p_fin = bool(ph.get("is_phrase_final", False))
            is_v = bool(ph.get("is_vowel", info.manner in ("vowel", "diphthong")))
            g_db = float(ph.get("gain_db", 0.0))
            if is_func and (not is_p_fin) and ptag == 0:
                g_db -= 1.5
            elif ptag == 1 and is_v and (not is_func):
                g_db += 0.8
            prev_same = pi > 0 and phones[pi - 1].get("word_idx") == ph.get("word_idx") and prev_pause_ms < 20.0
            next_same = pi + 1 < len(phones) and phones[pi + 1].get("word_idx") == ph.get("word_idx") and p_after < 20.0

            events.append(
                PhoneEvent(
                    ipa=ipa,
                    allophone=allo_raw,
                    lang="en",
                    phone_key=f"en:{allo_raw}",
                    prosody_tag=ptag,
                    start_fr=offset + a,
                    end_fr=offset + b,
                    word_id=f"en_{ph.get('word_idx', pi)}_{ph.get('word', '')}",
                    word_pos=wpos,
                    is_vowel=is_v,
                    is_coda=is_coda,
                    is_func_word=is_func,
                    is_phrase_final=is_p_fin,
                    is_pause=False,
                    pause_prev_ms=prev_pause_ms,
                    pause_after_ms=p_after,
                    same_word_prev=prev_same,
                    same_word_next=next_same,
                    gain_db=g_db,
                )
            )
            prev_pause_ms = 0.0

        slew_limit_voiced_f0(f0_hz, voiced, max_step_st=0.65, n_iter=12)
        return events, f0_hz, voiced


def register_default_frontends() -> None:
    """Ensure built-in `zh`, `en`, and ready `ja`/`ko` frontends are registered without clobbering user overrides."""
    if get_language_frontend("zh") is None:
        register_language_frontend("zh", MandarinFrontend())
    if get_language_frontend("en") is None:
        register_language_frontend("en", EnglishFrontend())
    if get_language_frontend("ja") is None and is_ja_frontend_ready():
        register_language_frontend("ja", JapaneseFrontend())
    if get_language_frontend("ko") is None and is_ko_frontend_ready():
        register_language_frontend("ko", KoreanFrontend())


register_default_frontends()


def _normalize_short_lang_tags(text: str) -> str:
    return _SHORT_LANG_TAG_RE.sub(lambda m: f"[lang:{m.group(1).lower()}]{m.group(2)}[/lang]", str(text or ""))


def _parse_language_runs(text: str, allow_english: bool = True) -> tuple[str, list[tuple[str, Any]]]:
    """Split a clean text clause into ordered `(lang, payload)` runs supporting `[lang:xx]` & kana."""
    norm_tags = _normalize_short_lang_tags(text)
    tagged_matches = list(_LANG_TAG_RE.finditer(norm_tags))
    if tagged_matches:
        runs: list[tuple[str, Any]] = []
        cursor = 0
        for m in tagged_matches:
            if m.start() > cursor:
                prefix = norm_tags[cursor : m.start()].strip()
                if prefix:
                    _norm, sub_runs = _parse_language_runs(prefix, allow_english=allow_english)
                    runs.extend(sub_runs)
            lang_code = m.group(1).strip().lower()
            inner = m.group(2).strip()
            if inner:
                runs.append((lang_code, inner))
            cursor = m.end()
        if cursor < len(norm_tags):
            tail = norm_tags[cursor:].strip()
            if tail:
                _norm, sub_runs = _parse_language_runs(tail, allow_english=allow_english)
                runs.extend(sub_runs)
        return text, runs

    if _KANA_RE.search(norm_tags):
        runs_ja: list[tuple[str, Any]] = []
        clauses = _JA_CLAUSE_SPLIT_RE.findall(norm_tags) or [norm_tags]
        for cl in clauses:
            cl_s = cl.strip()
            if not cl_s:
                continue
            if _KANA_RE.search(cl_s):
                if allow_english and re.search(r"[A-Za-z]", cl_s):
                    pos = 0
                    for wm in _EN_WORD_RUN_RE.finditer(cl_s):
                        if wm.start() > pos:
                            sub_j = cl_s[pos : wm.start()].strip()
                            if sub_j:
                                runs_ja.append(("ja", sub_j))
                        runs_ja.append(("en", wm.group(1).strip()))
                        pos = wm.end()
                    if pos < len(cl_s):
                        sub_j = cl_s[pos:].strip()
                        if sub_j:
                            runs_ja.append(("ja", sub_j))
                else:
                    runs_ja.append(("ja", cl_s))
            else:
                _sn, sub_r = _parse_language_runs(cl_s, allow_english=allow_english)
                runs_ja.extend(sub_r)
        if runs_ja:
            return norm_tags, runs_ja

    if _HANGUL_RE.search(norm_tags):
        runs_ko: list[tuple[str, Any]] = []
        clauses = _JA_CLAUSE_SPLIT_RE.findall(norm_tags) or [norm_tags]
        for cl in clauses:
            cl_s = cl.strip()
            if not cl_s:
                continue
            if _HANGUL_RE.search(cl_s):
                has_hanzi = bool(re.search(r"[\u3400-\u9fff]", cl_s))
                has_eng = bool(allow_english and re.search(r"[A-Za-z]", cl_s))
                if not has_hanzi and not has_eng:
                    runs_ko.append(("ko", cl_s))
                else:
                    pos = 0
                    for km in re.finditer(r"[\uac00-\ud7af\u1100-\u11ff\u3130-\u318f]+(?:\s+[\uac00-\ud7af\u1100-\u11ff\u3130-\u318f]+)*[,.?!;:\u2026，、。！？；：]*", cl_s):
                        if km.start() > pos:
                            pre = cl_s[pos : km.start()].strip()
                            if pre:
                                if allow_english and re.search(r"[A-Za-z]", pre) and not re.search(r"[\u3400-\u9fff]", pre):
                                    runs_ko.append(("en", pre))
                                else:
                                    _sn, sub_r = _parse_language_runs(pre, allow_english=allow_english)
                                    runs_ko.extend(sub_r)
                        ko_seg = km.group(0).strip()
                        if ko_seg:
                            runs_ko.append(("ko", ko_seg))
                        pos = km.end()
                    if pos < len(cl_s):
                        tail = cl_s[pos:].strip()
                        if tail:
                            if allow_english and re.search(r"[A-Za-z]", tail) and not re.search(r"[\u3400-\u9fff]", tail):
                                runs_ko.append(("en", tail))
                            else:
                                _sn, sub_r = _parse_language_runs(tail, allow_english=allow_english)
                                runs_ko.extend(sub_r)
            else:
                _sn, sub_r = _parse_language_runs(cl_s, allow_english=allow_english)
                runs_ko.extend(sub_r)
        if runs_ko:
            return norm_tags, runs_ko

    try:
        from pybot_webui.splitter import normalize_text_for_larynx
        norm_seg = normalize_text_for_larynx(text, allow_english=allow_english)
    except Exception:
        norm_seg = text.strip()

    if not norm_seg:
        return "", []
    if not re.search(r"[A-Za-z0-9\uff10-\uff19\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]", norm_seg):
        return norm_seg, []

    ir = _safe_plan_v13(norm_seg)
    all_units = list(ir.get("units") or [])
    if not all_units:
        # Pure ASCII / fallback English if _safe_plan_v13 returned empty
        if allow_english and re.search(r"[A-Za-z]", norm_seg):
            return norm_seg, [("en", norm_seg)]
        return norm_seg, []

    runs: list[tuple[str, Any]] = []
    cur_lang: str | None = None
    cur_list: list[dict[str, Any]] = []
    for u in all_units:
        lang = "en" if u.get("lang") == "en" else "zh"
        if cur_lang is None or lang == cur_lang:
            cur_lang = lang
            cur_list.append(u)
        else:
            runs.append((cur_lang, (norm_seg, cur_list) if cur_lang == "zh" else cur_list))
            cur_lang = lang
            cur_list = [u]
    if cur_list and cur_lang is not None:
        runs.append((cur_lang, (norm_seg, cur_list) if cur_lang == "zh" else cur_list))
    return norm_seg, runs


def _concat_controls(chunks: list[tuple[LarynxControl, float]]) -> LarynxControl:
    parts: list[LarynxControl] = []
    prev_pause_ms = 999.0
    for idx, (ctrl, pause_ms) in enumerate(chunks):
        c = LarynxControl(
            f0_hz=ctrl.f0_hz.copy(),
            voiced=ctrl.voiced.copy(),
            log_env=ctrl.log_env.copy(),
            bap=ctrl.bap.copy(),
            glottal_tilt_db_per_oct=ctrl.glottal_tilt_db_per_oct.copy(),
            jitter_frac=ctrl.jitter_frac.copy(),
            shimmer_frac=ctrl.shimmer_frac.copy(),
            n_samples=len(ctrl.voiced) * HOP,
            rd=ctrl.rd.copy(),
        )
        n = len(c.voiced)
        if n > 0 and prev_pause_ms >= 20.0:
            fade = np.linspace(0.0, 1.0, min(4, n), endpoint=True)
            ramp = -8.0 * (1.0 - fade) / 8.685889638065035
            c.log_env[: len(fade)] = np.clip(c.log_env[: len(fade)] + ramp[:, None], -16.0, 2.5)
        if n > 0 and pause_ms >= 20.0:
            fade = np.linspace(1.0, 0.0, min(5, n), endpoint=True)
            ramp = -9.0 * (1.0 - fade) / 8.685889638065035
            c.log_env[-len(fade) :] = np.clip(c.log_env[-len(fade) :] + ramp[:, None], -16.0, 2.5)
        parts.append(c)
        if pause_ms >= 20.0:
            n_p = max(1, int(round(pause_ms / 5.0)))
            parts.append(_silence_control(n_p))
            prev_pause_ms = pause_ms
        else:
            prev_pause_ms = 0.0 if idx < len(chunks) - 1 else 999.0

    f0_hz = np.concatenate([p.f0_hz for p in parts])
    voiced = np.concatenate([p.voiced for p in parts])
    log_env = np.concatenate([p.log_env for p in parts], axis=0)
    bap = np.concatenate([p.bap for p in parts], axis=0)
    tilt = np.concatenate([p.glottal_tilt_db_per_oct for p in parts])
    jit = np.concatenate([p.jitter_frac for p in parts])
    shim = np.concatenate([p.shimmer_frac for p in parts])
    rd = np.concatenate([p.rd for p in parts])
    return LarynxControl(
        f0_hz=f0_hz,
        voiced=voiced,
        log_env=log_env,
        bap=bap,
        glottal_tilt_db_per_oct=tilt,
        jitter_frac=jit,
        shimmer_frac=shim,
        n_samples=len(f0_hz) * HOP,
        rd=rd,
    )


def _anchor_f0_seam(f0_hz: np.ndarray, voiced: np.ndarray, events: Sequence[PhoneEvent]) -> None:
    """Smooth pitch register across zero-pause cross-lingual switches."""
    n_fr = len(f0_hz)
    for i in range(len(events) - 1):
        e0, e1 = events[i], events[i + 1]
        if e0.is_pause or e1.is_pause or e0.lang == e1.lang:
            continue
        if float(e1.pause_prev_ms) >= 20.0 or int(e1.start_fr) - int(e0.end_fr) > 3:
            continue
        left_a = max(0, int(e0.end_fr) - 18)
        right_b = min(n_fr, int(e1.start_fr) + 32)
        lv = np.flatnonzero(voiced[left_a : int(e0.end_fr)] & (f0_hz[left_a : int(e0.end_fr)] > 40.0))
        rv = np.flatnonzero(voiced[int(e1.start_fr) : right_b] & (f0_hz[int(e1.start_fr) : right_b] > 40.0))
        if len(lv) < 3 or len(rv) < 3:
            continue
        ref = float(np.median(np.log2(f0_hz[left_a + lv[-min(10, len(lv)) :]])))
        ons = float(np.median(np.log2(f0_hz[int(e1.start_fr) + rv[: min(10, len(rv))]])))
        off_st = float(np.clip(0.75 * 12.0 * (ref - ons), -5.0, 5.0))
        start = int(int(e1.start_fr) + rv[0])
        span = min(32, n_fr - start)
        if span <= 1:
            continue
        el = np.arange(span, dtype=np.float64)
        w = 0.5 + 0.5 * np.cos(math.pi * np.maximum(0.0, el - 6.0) / 26.0)
        act = voiced[start : start + span] & (f0_hz[start : start + span] > 40.0)
        frames = start + np.flatnonzero(act)
        f0_hz[frames] = np.clip(f0_hz[frames] * np.exp2(off_st * w[act] / 12.0), 62.0, 460.0)


def _apply_voiced_en_switch_softness(ctrl: LarynxControl, events: Sequence[PhoneEvent], sf_cons: dict[str, Any] | None) -> None:
    """Carry tiny measured SF speaker-intrinsic EN/ZH LTAS nuance only when safe (<= 0.35 np)."""
    if not sf_cons:
        return
    dv = sf_cons.get("delta_voiced_ltas_en_minus_zh_nep")
    if dv is None:
        return
    dv_arr = np.clip(np.asarray(dv, dtype=np.float64), -0.35, 0.35)
    if dv_arr.shape != (N_BINS,):
        return
    n_fr = len(ctrl.f0_hz)
    has_zh = any((not e.is_pause) and e.lang == "zh" for e in events)
    has_en = any((not e.is_pause) and e.lang == "en" for e in events)
    if not (has_zh and has_en):
        return
    for e in events:
        if e.is_pause or e.lang != "en":
            continue
        a = max(0, min(n_fr, int(e.start_fr)))
        b = max(a, min(n_fr, int(e.end_fr)))
        vm = ctrl.voiced[a:b] & (ctrl.f0_hz[a:b] > 40.0)
        if np.any(vm):
            ctrl.log_env[a:b][vm] = np.clip(ctrl.log_env[a:b][vm] + 0.25 * dv_arr[None, :], -16.0, 2.5)


def _equalize_language_run_levels(
    ctrl: LarynxControl,
    events: Sequence[PhoneEvent],
    sp: SeamParams,
) -> None:
    """Equalize voiced loudness across mixed-language runs within one utterance."""
    if not sp.run_level_eq:
        return
    non_pause = [e for e in events if not e.is_pause]
    langs = {e.lang for e in non_pause}
    if len(langs) < 2:
        return

    n_fr = len(ctrl.f0_hz)
    if n_fr < 4:
        return
    v_all = ctrl.voiced & (ctrl.f0_hz > 40.0)
    frm_db = 10.0 * np.log10(np.mean(np.exp(2.0 * ctrl.log_env), axis=1) + 1e-18)

    voiced_by_lang: dict[str, list[float]] = {}
    for e in non_pause:
        a = max(0, min(n_fr, int(e.start_fr)))
        b = max(a, min(n_fr, int(e.end_fr)))
        vm = v_all[a:b]
        if np.any(vm):
            voiced_by_lang.setdefault(e.lang, []).extend(frm_db[a:b][vm].tolist())

    if len(voiced_by_lang) < 2:
        return

    def _voiced_lvl(vals: Sequence[float] | np.ndarray) -> float:
        arr = np.asarray(vals, dtype=np.float64)
        return float(0.55 * np.median(arr) + 0.45 * np.percentile(arr, 75))

    primary_lang = max(
        sorted(voiced_by_lang.keys()),
        key=lambda lg: (len(voiced_by_lang[lg]), 1 if lg == "zh" else 0),
    )
    primary_med_db = _voiced_lvl(voiced_by_lang[primary_lang])
    lang_med_db = {lg: _voiced_lvl(vals) for lg, vals in voiced_by_lang.items()}

    # Build contiguous runs of same language across events
    runs: list[tuple[str, int, int, bool, bool]] = []
    cur_lang: str | None = None
    cur_a = 0
    cur_b = 0
    left_touch = False
    for idx, e in enumerate(events):
        if e.is_pause:
            if cur_lang is not None:
                runs.append((cur_lang, cur_a, cur_b, left_touch, False))
                cur_lang = None
            continue
        ea = max(0, min(n_fr, int(e.start_fr)))
        eb = max(ea, min(n_fr, int(e.end_fr)))
        if cur_lang is None:
            cur_lang = e.lang
            cur_a = ea
            cur_b = eb
            left_touch = idx > 0 and (not events[idx - 1].is_pause) and float(e.pause_prev_ms) < 20.0
        elif e.lang == cur_lang and ea - cur_b <= 3 and float(e.pause_prev_ms) < 20.0:
            cur_b = max(cur_b, eb)
        else:
            right_touch = ea - cur_b <= 3 and float(e.pause_prev_ms) < 20.0
            runs.append((cur_lang, cur_a, cur_b, left_touch, right_touch))
            cur_lang = e.lang
            cur_a = ea
            cur_b = eb
            left_touch = right_touch
    if cur_lang is not None:
        runs.append((cur_lang, cur_a, cur_b, left_touch, False))

    for r_lang, ra, rb, lt, rt in runs:
        if r_lang == primary_lang or rb <= ra:
            continue
        vm = v_all[ra:rb]
        if int(np.sum(vm)) >= 4:
            r_med_db = _voiced_lvl(frm_db[ra:rb][vm])
        else:
            r_med_db = lang_med_db.get(r_lang, primary_med_db)
        delta_db = float(
            np.clip(
                0.88 * (primary_med_db - r_med_db),
                -sp.run_level_max_cut_db,
                sp.run_level_max_boost_db,
            )
        )
        if abs(delta_db) < 0.2:
            continue
        delta_nep = delta_db * _DB_TO_NEPER
        r_len = rb - ra
        w = np.ones(r_len, dtype=np.float64)
        tap = min(int(sp.run_level_taper_frames), max(1, r_len // 3))
        if lt and tap > 1:
            tap_l = min(3, tap) if (delta_db > 0.0 and not bool(v_all[ra])) else tap
            if tap_l > 1:
                u = np.linspace(0.0, 1.0, tap_l)
                w[:tap_l] *= 0.5 * (1.0 - np.cos(math.pi * u))
        if rt and tap > 1:
            tap_r = min(3, tap) if (delta_db > 0.0 and not bool(v_all[rb - 1])) else tap
            if tap_r > 1:
                u = np.linspace(1.0, 0.0, tap_r)
                w[-tap_r:] *= 0.5 * (1.0 - np.cos(math.pi * u))
        eff_uv_ratio = max(float(sp.run_level_uv_ratio), 0.78) if delta_db > 0.0 else float(sp.run_level_uv_ratio)
        w_eff = w * np.where(v_all[ra:rb], 1.0, eff_uv_ratio)
        ctrl.log_env[ra:rb] = np.clip(ctrl.log_env[ra:rb] + delta_nep * w_eff[:, None], -16.0, 2.5)


def _bridge_language_seam(
    ctrl: LarynxControl,
    events: Sequence[PhoneEvent],
    sp: SeamParams,
) -> None:
    """Bidirectional F0 anchoring, voiced boundary level smoothing, and cep[1:k] S-curve bridging."""
    non_pause = [e for e in events if not e.is_pause]
    if len({e.lang for e in non_pause}) < 2:
        return
    n_fr = len(ctrl.f0_hz)
    if n_fr < 6:
        return

    win_fr = max(4, int(round(sp.seam_window_ms / 5.0)))
    search_fr = max(6, int(round(sp.f0_search_ms / 5.0)))
    v_all = ctrl.voiced & (ctrl.f0_hz > 40.0)
    k_cep = min(int(sp.cep_bridge_k), _SEAM_DCT18.shape[1])
    dct_mat = _SEAM_DCT18[:, 1:k_cep]  # exclude cep[0] (handled by voiced level smoothing)

    base_env = np.asarray(ctrl.log_env, dtype=np.float64).copy()
    d_env = np.zeros_like(base_env)

    for idx in range(len(non_pause) - 1):
        e0, e1 = non_pause[idx], non_pause[idx + 1]
        if e0.lang == e1.lang:
            continue
        gap_fr = int(e1.start_fr) - int(e0.end_fr)
        if gap_fr >= 8 or float(e1.pause_prev_ms) >= 40.0:
            continue

        bnd_fr = max(1, min(n_fr - 1, int(round(0.5 * (float(e0.end_fr) + float(e1.start_fr))))))
        l_lo = max(0, bnd_fr - search_fr)
        r_hi = min(n_fr, bnd_fr + search_fr)
        lv = l_lo + np.flatnonzero(v_all[l_lo:bnd_fr])
        rv = bnd_fr + np.flatnonzero(v_all[bnd_fr:r_hi])

        # 1. Asymmetric plateau-cosine F0 anchoring anchored at actual voiced edges
        if len(lv) >= 3 and len(rv) >= 3 and sp.f0_anchor_strength > 0.0:
            med_l = float(np.median(np.log2(ctrl.f0_hz[lv[-min(12, len(lv)) :]])))
            med_r = float(np.median(np.log2(ctrl.f0_hz[rv[: min(12, len(rv))]])))
            edge_l = float(np.median(np.log2(ctrl.f0_hz[lv[-min(3, len(lv)) :]])))
            edge_r = float(np.median(np.log2(ctrl.f0_hz[rv[: min(3, len(rv))]])))
            ref_l = 0.55 * med_l + 0.45 * edge_l
            ref_r = 0.55 * med_r + 0.45 * edge_r
            gap_st = 12.0 * (ref_r - ref_l)
            dl_st = float(np.clip(0.25 * sp.f0_anchor_strength * gap_st, -sp.f0_max_shift_st, sp.f0_max_shift_st))
            dr_st = float(np.clip(-0.75 * sp.f0_anchor_strength * gap_st, -sp.f0_max_shift_st, sp.f0_max_shift_st))

            l_anchor = int(lv[-1])
            l_span = max(12, int(round(0.72 * win_fr)))
            l_hold = 3.0
            l_start = max(0, l_anchor - l_span + 1)
            lv_win = l_start + np.flatnonzero(v_all[l_start : l_anchor + 1])
            if len(lv_win):
                dist = (l_anchor - lv_win).astype(np.float64)
                u = np.clip((dist - l_hold) / max(1.0, float(l_span - l_hold)), 0.0, 1.0)
                w_l = 0.5 * (1.0 + np.cos(math.pi * u))
                ctrl.f0_hz[lv_win] = np.clip(ctrl.f0_hz[lv_win] * np.exp2(dl_st * w_l / 12.0), 62.0, 460.0)

            r_anchor = int(rv[0])
            r_span = max(16, win_fr)
            r_hold = 6.0
            r_end = min(n_fr, r_anchor + r_span)
            rv_win = r_anchor + np.flatnonzero(v_all[r_anchor:r_end])
            if len(rv_win):
                dist = (rv_win - r_anchor).astype(np.float64)
                u = np.clip((dist - r_hold) / max(1.0, float(r_span - r_hold)), 0.0, 1.0)
                w_r = 0.5 * (1.0 + np.cos(math.pi * u))
                ctrl.f0_hz[rv_win] = np.clip(ctrl.f0_hz[rv_win] * np.exp2(dr_st * w_r / 12.0), 62.0, 460.0)

        # 2. Voiced boundary level smoothing (only when voiced segments meet across the seam)
        if len(lv) >= 2 and len(rv) >= 2 and (int(rv[0]) - int(lv[-1]) <= 6) and sp.voiced_level_blend > 0.0:
            frm_db = 10.0 * np.log10(np.mean(np.exp(2.0 * base_env), axis=1) + 1e-18)
            lvl_l = float(np.median(frm_db[lv[-min(12, len(lv)) :]]))
            lvl_r = float(np.median(frm_db[rv[: min(12, len(rv))]]))
            lvl_mid = 0.5 * (lvl_l + lvl_r)
            lvl_span = max(14, int(round(0.85 * win_fr)))
            lvl_hold = 6.0

            l_anchor = int(lv[-1])
            l_start = max(0, l_anchor - lvl_span + 1)
            lv_win = l_start + np.flatnonzero(v_all[l_start : l_anchor + 1])
            if len(lv_win):
                dist = (l_anchor - lv_win).astype(np.float64)
                u = np.clip((dist - lvl_hold) / max(1.0, float(lvl_span - lvl_hold)), 0.0, 1.0)
                w_l = float(sp.voiced_level_blend) * 0.5 * (1.0 + np.cos(math.pi * u))
                d_db_l = np.clip((lvl_mid - frm_db[lv_win]) * w_l, -9.0, 9.0)
                d_env[lv_win] += (d_db_l * _DB_TO_NEPER)[:, None]

            r_anchor = int(rv[0])
            r_end = min(n_fr, r_anchor + lvl_span)
            rv_win = r_anchor + np.flatnonzero(v_all[r_anchor:r_end])
            if len(rv_win):
                dist = (rv_win - r_anchor).astype(np.float64)
                u = np.clip((dist - lvl_hold) / max(1.0, float(lvl_span - lvl_hold)), 0.0, 1.0)
                w_r = float(sp.voiced_level_blend) * 0.5 * (1.0 + np.cos(math.pi * u))
                d_db_r = np.clip((lvl_mid - frm_db[rv_win]) * w_r, -9.0, 9.0)
                d_env[rv_win] += (d_db_r * _DB_TO_NEPER)[:, None]

        # 3. Spectral cep[1:k] S-curve transition (skip any seam touching a voiceless obstruent, stop, or affricate)
        cur_info = lookup_ipa_info(e0.ipa)
        nxt_info = lookup_ipa_info(e1.ipa)
        if (
            (not cur_info.voiceless_obstruent)
            and (not nxt_info.voiceless_obstruent)
            and cur_info.manner not in ("stop", "affricate")
            and nxt_info.manner not in ("stop", "affricate")
            and sp.cep_bridge_blend > 0.0
        ):
            hw = max(2, int(sp.cep_bridge_half_w))
            i0 = max(1, bnd_fr - hw)
            i1 = min(n_fr - 1, bnd_fr + hw)
            if i1 > i0 + 1:
                span_env = np.vstack([
                    base_env[i0 - 1 : i0],
                    base_env[i0:i1],
                    base_env[i1 : i1 + 1],
                ])
                span_cep = span_env @ dct_mat
                m = i1 - i0
                u_s = np.linspace(1.0 / (m + 1), m / (m + 1), m)
                alpha = 0.5 * (1.0 - np.cos(math.pi * u_s))[:, None]
                target_cep = (1.0 - alpha) * span_cep[0:1] + alpha * span_cep[-1:]
                d_cep = float(sp.cep_bridge_blend) * (target_cep - span_cep[1:-1])
                d_env[i0:i1] += d_cep @ dct_mat.T

    if np.any(d_env != 0.0):
        ctrl.log_env = np.clip(base_env + d_env, -16.0, 2.5)


def _resample_run_f0_to_events(
    r_f0: np.ndarray,
    r_voi: np.ndarray,
    old_local_evs: Sequence[PhoneEvent],
    new_local_evs: Sequence[PhoneEvent],
) -> tuple[np.ndarray, np.ndarray]:
    """Resample `(r_f0, r_voi)` piece-wise per phone from old local frames to new adjusted frames."""
    if not old_local_evs or len(old_local_evs) != len(new_local_evs):
        return r_f0, r_voi
    n_old = len(r_f0)
    n_new = max(1, int(new_local_evs[-1].end_fr))
    out_f0 = np.zeros(n_new, dtype=np.float64)
    out_voi = np.zeros(n_new, dtype=bool)
    for eo, en in zip(old_local_evs, new_local_evs):
        oa = max(0, min(n_old, int(eo.start_fr)))
        ob = max(oa, min(n_old, int(eo.end_fr)))
        na = max(0, min(n_new, int(en.start_fr)))
        nb = max(na, min(n_new, int(en.end_fr)))
        if nb <= na or ob <= oa:
            continue
        f_sub = r_f0[oa:ob]
        v_sub = r_voi[oa:ob]
        len_o = ob - oa
        len_n = nb - na
        if len_o == len_n:
            out_f0[na:nb] = f_sub
            out_voi[na:nb] = v_sub
            continue
        u_grid = np.linspace(0.0, float(max(0, len_o - 1)), len_n)
        nn_idx = np.clip(np.round(u_grid).astype(np.intp), 0, len_o - 1)
        out_voi[na:nb] = v_sub[nn_idx]
        vm_sub = v_sub & (f_sub > 40.0)
        if np.any(vm_sub):
            vi = np.flatnonzero(vm_sub).astype(np.float64)
            log_vals = np.log2(f_sub[vm_sub])
            interp_vals = np.interp(u_grid, vi, log_vals)
            out_f0[na:nb] = np.where(out_voi[na:nb], np.clip(np.exp2(interp_vals), 55.0, 480.0), 0.0)
    out_f0[~out_voi] = 0.0
    return out_f0, out_voi


def build_multilingual_native_utterance(
    text: str,
    *,
    knowledge: MultilingualIPAKnowledge | None = None,
    kb_path: Path | str | None = None,
    runs_override: Sequence[tuple[str, Any]] | None = None,
    params: Any | None = None,
    speed: float = 1.0,
    pause_scale: float = 1.0,
    pitch_range: float = 1.0,
    emotion_mode: str = "auto",
    emotion_intensity: float = 0.75,
    stability: float = 0.55,
    auto_breath: bool = True,
    seam_params: SeamParams | None = None,
    base_policy: str = "sf",
    target_profile: VoiceCloneProfile | None = None,
    habit_strength: float = 0.0,
    deep_habit: bool = False,
    quality_tier: str = "realtime",
    prior_weight: float | None = None,
    beam_width: int = 8,
    hq_packs_dir: Path | str | None = None,
    return_events: bool = False,
    seed: int = 2026,
    clone_f0: bool | None = None,
    clone_rate: bool | None = None,
    src_profile_override: VoiceCloneProfile | None = None,
) -> tuple[LarynxControl, dict[str, Any]]:
    """Build one unified Stage 13 Native LarynxControl via a single cross-lingual Viterbi pass."""
    eff_tier = str(quality_tier or "realtime").strip().lower()
    if eff_tier not in ("realtime", "hq"):
        raise ValueError(f"Unsupported quality_tier={quality_tier!r}; expected 'realtime' or 'hq'.")
    register_default_frontends()
    route_lang = _infer_route_lang(text, runs_override=runs_override)
    resolved_base, base_spec_id, route_reason, route_dists, route_gdists, kb, base_fallback_reason = _unpack_base_choice(
        _resolve_base_choice(
            base_policy=base_policy,
            target_profile=target_profile,
            knowledge=knowledge,
            kb_path=kb_path,
            route_lang=route_lang,
            hq_packs_dir=hq_packs_dir,
        )
    )

    tgt_timbre_prior = (
        extract_target_timbre_prior(target_profile)
        if (eff_tier == "hq" and target_profile is not None)
        else None
    )

    eff_clone_f0 = (
        bool(clone_f0)
        if clone_f0 is not None
        else (bool(getattr(params, "clone_f0", True)) if params is not None else True)
    )
    eff_clone_rate = (
        clone_rate
        if clone_rate is not None
        else (bool(getattr(params, "clone_rate", False)) if params is not None else None)
    )
    eff_habit_str = float(np.clip(habit_strength, 0.0, 1.0))
    use_habit = bool(target_profile is not None and eff_habit_str > 1e-4)
    need_rate_prof = bool(eff_clone_rate is True and target_profile is not None)
    tgt_habit = None
    habit_plan_metas: list[dict[str, Any]] = []
    if use_habit or need_rate_prof:
        from exp_20_pybot_larynx.clone.xling_profile import load_base_source_profile
    if use_habit:
        from exp_20_pybot_larynx.clone.speaking_habit import (
            apply_deep_habit_to_durations,
            apply_habit_to_plan,
            apply_quantile_f0_cdf,
            habit_from_voice_profile,
        )

        tgt_habit = habit_from_voice_profile(target_profile)

    if params is not None:
        speed = float(getattr(params, "speed", speed))
        pause_scale = float(getattr(params, "pause_scale", pause_scale))
        pitch_range = float(getattr(params, "pitch_range", pitch_range))
        emotion_mode = str(getattr(params, "emotion_mode", emotion_mode))
        emotion_intensity = float(getattr(params, "emotion_intensity", emotion_intensity))
        stability = float(getattr(params, "stability", stability))
        auto_breath = bool(getattr(params, "auto_breath", auto_breath))
        seed = int(getattr(params, "seed", seed))

    base_f0 = float(kb.speaker_f0_med_hz)
    use_male_en_p4 = bool(resolved_base == "male" and route_lang == "en" and _is_male_en_p4_kb(kb))
    use_sf_en_p4 = bool(resolved_base == "sf" and route_lang == "en" and _is_sf_en_p4_kb(kb))
    p_scale = max(0.40, min(2.00, float(pause_scale)))
    sf_cons = load_sf_bilingual_consistency()
    if params is not None:
        vp_drive_proxy = params
    else:
        class _DriveProxy:
            def __init__(self, em: str, ei: float, st: float) -> None:
                self.emotion_mode = em
                self.emotion_intensity = ei
                self.stability = st
        vp_drive_proxy = _DriveProxy(emotion_mode, emotion_intensity, stability)

    # Preserve [lang:xx]...[/lang] and [ja]/[zh]/[en] blocks across parse_expressive_text
    lang_placeholders: dict[str, str] = {}
    masked_text = _normalize_short_lang_tags(text)
    if runs_override is None and "[lang:" in masked_text:
        def _mask_lang(m: re.Match[str]) -> str:
            key = f"LANGTAG{len(lang_placeholders)}END"
            lang_placeholders[key] = m.group(0)
            return key
        masked_text = _LANG_TAG_RE.sub(_mask_lang, masked_text)

    # Direct pre-tokenized runs path (used for ja/ko plugins or unit tests)
    if runs_override is not None:
        segs = [ExpressiveSegment(kind="speech", text=text or "", emotion="neutral", intensity=0.0, pause_after_ms=0.0, auto_breath_before=False)]
    else:
        segs = parse_expressive_text(
            masked_text,
            emotion_mode=emotion_mode,
            emotion_intensity=emotion_intensity,
            stability=stability,
            auto_breath=auto_breath,
        )
        if lang_placeholders:
            for seg in segs:
                if seg.kind == "speech" and seg.text:
                    for k_tok, orig in lang_placeholders.items():
                        seg.text = seg.text.replace(k_tok, orig)
    if not segs:
        raise ValueError("Input text is empty.")

    chunks: list[tuple[LarynxControl, float]] = [(_silence_control(8), 0.0)]
    seg_chunk_events: list[tuple[int, list[PhoneEvent]]] = []
    all_events_log: list[PhoneEvent] = []
    subharm_max = 0.0
    n_by_lang: dict[str, int] = {}
    fallback_stats: list[dict[str, Any]] = []
    rule_stats: list[dict[str, Any]] = []
    detected_emotions: list[str] = []

    for s_idx, seg in enumerate(segs):
        if seg.kind == "pause":
            chunks.append((build_pause_control(seg.duration_ms * p_scale), 0.0))
            continue
        if seg.kind in ("breath", "gasp"):
            chunks.append((build_breath_control(base_f0, duration_ms=seg.duration_ms, intensity=seg.intensity, is_gasp=(seg.kind == "gasp")), 0.0))
            continue
        if seg.kind == "sigh":
            chunks.append((build_sigh_control(base_f0, duration_ms=seg.duration_ms, intensity=seg.intensity), 0.0))
            continue
        if seg.kind in ("laugh", "chuckle"):
            chunks.append((build_laugh_control(base_f0, duration_ms=seg.duration_ms, intensity=seg.intensity, soft=(seg.kind == "chuckle")), 0.0))
            continue

        if seg.auto_breath_before:
            chunks.append((build_breath_control(base_f0, duration_ms=170.0, intensity=seg.intensity), 0.0))

        detected_emotions.append(seg.emotion)
        if runs_override is not None:
            runs = list(runs_override)
        else:
            norm_seg, runs = _parse_language_runs(seg.text, allow_english=True)
        if not runs:
            continue

        seg_pause = seg.pause_after_ms * p_scale if s_idx < len(segs) - 1 else 0.0
        has_zh = any(lang == "zh" for lang, _ in runs)
        seg_q = str(seg.text).rstrip().endswith(("?", "？"))
        e_drive = float(_compute_expressive_drive(seg, vp_drive_proxy, seg_q, seg.text or ""))
        seg_events: list[PhoneEvent] = []
        seg_f0_parts: list[np.ndarray] = []
        seg_voi_parts: list[np.ndarray] = []
        cur_fr = 0
        total_r = max(1, len(runs))

        for r_idx, (lang, payload) in enumerate(runs):
            fe = get_language_frontend(lang)
            if fe is None:
                raise KeyError(f"Language frontend {lang!r} is not registered.")
            is_last_r = r_idx == len(runs) - 1
            c_pos = (r_idx / float(total_r), (r_idx + 1) / float(total_r))

            extra_kw: dict[str, Any] = {}
            if lang == "zh":
                extra_kw["expressive_seg"] = seg if seg.intensity > 1e-4 else None
                extra_kw["stability"] = stability
                extra_kw["continues_after"] = not is_last_r
            elif lang == "en":
                extra_kw["is_question"] = (is_last_r and seg_q)
                extra_kw["embedded_in_zh"] = has_zh
                extra_kw["expressive_drive"] = e_drive
                extra_kw["range_scale"] = pitch_range
                extra_kw["expressive_seg"] = seg if (seg.intensity > 1e-4 or getattr(seg, "focus_spans", None)) else None
            elif lang == "ja" and isinstance(fe, JapaneseFrontend):
                extra_kw["is_question"] = (is_last_r and seg_q)
                extra_kw["embedded_in_zh"] = has_zh
                extra_kw["expressive_seg"] = seg if seg.intensity > 1e-4 else None
            elif lang == "ko" and isinstance(fe, KoreanFrontend):
                extra_kw["is_question"] = (is_last_r and seg_q)
                extra_kw["embedded_in_zh"] = has_zh
                extra_kw["expressive_seg"] = seg if seg.intensity > 1e-4 else None

            run_speed = speed
            run_pause = p_scale
            src_habit = None
            src_prof_r = None
            if need_rate_prof or (use_habit and tgt_habit is not None):
                if src_profile_override is not None:
                    src_prof_r = src_profile_override
                else:
                    src_prof_r = (
                        load_base_source_profile(
                            resolved_base,
                            lang,
                            hq_packs_dir=hq_packs_dir,
                            use_male_en_p4=use_male_en_p4,
                            use_sf_en_p4=use_sf_en_p4,
                        )
                        if ((use_male_en_p4 or use_sf_en_p4) and lang == "en")
                        else load_base_source_profile(resolved_base, lang, hq_packs_dir=hq_packs_dir)
                    )
                if eff_clone_rate is True and target_profile is not None:
                    rate_ratio = float(
                        np.clip(
                            float(target_profile.syllable_rate_hz) / max(1.0, float(src_prof_r.syllable_rate_hz)),
                            0.80,
                            1.25,
                        )
                    )
                    base_pause = max(40.0, float(getattr(src_prof_r, "mean_pause_ms", 120.0) or 120.0))
                    tgt_pause = float(getattr(target_profile, "mean_pause_ms", base_pause) or base_pause)
                    pause_ratio = float(np.clip(tgt_pause / base_pause, 0.72, 1.45)) if tgt_pause > 10.0 else 1.0
                    run_speed = float(np.clip(speed * rate_ratio, 0.60, 1.60))
                    run_pause = float(np.clip(p_scale * pause_ratio, 0.40, 2.00))
                if use_habit and tgt_habit is not None:
                    src_habit = habit_from_voice_profile(src_prof_r)
                    if eff_clone_rate is None:
                        plan_h_pre = apply_habit_to_plan(
                            src_habit,
                            tgt_habit,
                            lang=lang,
                            strength=eff_habit_str,
                            apply_range_and_declin=False,
                        )
                        run_speed = speed * float(plan_h_pre["speed_scale"])
                        run_pause = p_scale * float(plan_h_pre["pause_scale"])

            r_evs, r_f0, r_voi = fe.plan_run(
                payload,
                base_f0_hz=base_f0,
                speed=run_speed,
                pause_scale=run_pause,
                seed=seed + s_idx * 31 + r_idx,
                clause_pos=c_pos,
                is_clause_final=is_last_r,
                start_fr=cur_fr,
                **extra_kw,
            )
            if use_habit and src_habit is not None and tgt_habit is not None and len(r_f0) > 0:
                deep_dur_meta: dict[str, Any] | None = None
                deep_cdf_meta: dict[str, Any] | None = None
                plan_events_ref = r_evs
                if deep_habit and lang in ("zh", "en") and r_evs:
                    from dataclasses import replace as dc_replace

                    ev_local = [
                        dc_replace(e, start_fr=int(e.start_fr) - cur_fr, end_fr=int(e.end_fr) - cur_fr)
                        for e in r_evs
                    ]
                    if eff_clone_rate is not False:
                        r_evs_adj_local, deep_dur_meta = apply_deep_habit_to_durations(
                            ev_local,
                            src_habit,
                            tgt_habit,
                            lang=lang,
                            strength=eff_habit_str,
                            apply_global_rate=False,
                        )
                        r_f0, r_voi = _resample_run_f0_to_events(r_f0, r_voi, ev_local, r_evs_adj_local)
                    else:
                        r_evs_adj_local = ev_local
                    if eff_clone_f0:
                        r_f0, deep_cdf_meta = apply_quantile_f0_cdf(
                            r_f0,
                            r_voi,
                            src_habit,
                            tgt_habit,
                            lang=lang,
                            strength=eff_habit_str,
                            events=r_evs_adj_local,
                            preserve_median=True,
                        )
                    r_evs = [
                        dc_replace(e, start_fr=int(e.start_fr) + cur_fr, end_fr=int(e.end_fr) + cur_fr)
                        for e in r_evs_adj_local
                    ]
                    plan_events_ref = r_evs_adj_local

                plan_h_post = apply_habit_to_plan(
                    src_habit,
                    tgt_habit,
                    lang=lang,
                    strength=eff_habit_str,
                    f0_hz=r_f0,
                    voiced=r_voi,
                    events=plan_events_ref,
                    apply_range_and_declin=False,
                )
                if plan_h_post.get("f0_hz") is not None:
                    r_f0 = plan_h_post["f0_hz"]
                h_entry: dict[str, Any] = {
                    "lang": lang,
                    "speed_scale": plan_h_post["speed_scale"],
                    "pause_scale": plan_h_post["pause_scale"],
                    "f0_range_ratio": plan_h_post["f0_range_ratio"],
                    "declin_delta_st_per_s": plan_h_post["declin_delta_st_per_s"],
                    "onset_lift_delta_st": plan_h_post["onset_lift_delta_st"],
                    "final_offset_delta_st": plan_h_post["final_offset_delta_st"],
                    "guardrail_clamped": plan_h_post["guardrail_clamped"],
                }
                if deep_dur_meta is not None:
                    h_entry["deep_durations"] = deep_dur_meta
                if deep_cdf_meta is not None:
                    h_entry["deep_f0_cdf"] = deep_cdf_meta
                habit_plan_metas.append(h_entry)
            seg_events.extend(r_evs)
            seg_f0_parts.append(r_f0)
            seg_voi_parts.append(r_voi)
            cur_fr += len(r_f0)
            n_by_lang[lang] = n_by_lang.get(lang, 0) + sum(1 for e in r_evs if not e.is_pause)

        if not seg_f0_parts or cur_fr == 0:
            continue

        seg_f0 = np.concatenate(seg_f0_parts)
        seg_voi = np.concatenate(seg_voi_parts)
        use_new_seam = bool(seam_params is not None and seam_params.enabled)
        if not use_new_seam:
            _anchor_f0_seam(seg_f0, seg_voi, seg_events)

        if eff_tier == "hq" and tgt_timbre_prior is not None:
            # Composed Dev check measured context-expanding Beam DP (pw>=0.05) +0.05 ASR;
            # keep exact-context DP by default (pw=0.0) unless caller explicitly opts into pw > 0.
            eff_pw = 0.0 if prior_weight is None else float(prior_weight)
            ctrl, dp_meta = build_multilingual_native_control(
                seg_events,
                seg_f0,
                seg_voi,
                kb,
                quality_tier="hq",
                target_timbre_prior=tgt_timbre_prior,
                prior_weight=eff_pw,
                beam_width=beam_width,
            )
        else:
            ctrl, dp_meta = build_multilingual_native_control(seg_events, seg_f0, seg_voi, kb)
        _apply_voiced_en_switch_softness(ctrl, seg_events, sf_cons)
        ctrl, r_meta = apply_multilingual_native_rules(
            seg_events,
            ctrl,
            base_f0,
            expressive_drive=e_drive if seg.intensity > 1e-4 else 0.0,
            bridge_cross_lingual=not use_new_seam,
        )
        if use_new_seam and seam_params is not None:
            _equalize_language_run_levels(ctrl, seg_events, seam_params)
            _bridge_language_seam(ctrl, seg_events, seam_params)

        if seg.intensity > 1e-4 and seg.emotion != "neutral":
            ctrl, subh = apply_emotion_to_control(ctrl, seg, stability=stability, seed=seed + s_idx)
            subharm_max = max(subharm_max, float(subh))

        all_events_log.extend(seg_events)
        fallback_stats.append(dp_meta)
        rule_stats.append(r_meta)
        seg_chunk_events.append((len(chunks), list(seg_events)))
        chunks.append((ctrl, seg_pause))

    if len(chunks) <= 1:
        raise ValueError(f"Could not plan any speech events for {text!r}")

    chunks.append((_silence_control(14), 0.0))
    stitched = _concat_controls(chunks)
    out_meta: dict[str, Any] = {
        "mode": "stage13_native_zero_mapping",
        "projections": 0,
        "speaker_f0_med_hz": base_f0,
        "n_phones_by_lang": n_by_lang,
        "n_events": len(all_events_log),
        "detected_emotions": list(dict.fromkeys(detected_emotions)) or ["neutral"],
        "subharm_strength": subharm_max,
        "habit_strength": eff_habit_str if use_habit else 0.0,
        "deep_habit": bool(deep_habit and use_habit),
        "habit_plan": habit_plan_metas,
        "quality_tier": eff_tier,
        "timbre_prior_used": bool(tgt_timbre_prior is not None),
        "dp_stats": fallback_stats,
        "rule_stats": rule_stats,
    }
    _apply_base_meta(
        out_meta,
        base_id=resolved_base,
        base_spec_id=base_spec_id,
        base_policy=str(base_policy),
        route_reason=route_reason,
        route_dists=route_dists,
        route_gdists=route_gdists,
        fallback_reason=base_fallback_reason,
    )
    if return_events:
        from dataclasses import replace as dc_replace

        chunk_starts: list[int] = []
        cursor_fr = 0
        for c_ctrl, c_pause in chunks:
            chunk_starts.append(cursor_fr)
            cursor_fr += len(c_ctrl.voiced)
            if c_pause >= 20.0:
                cursor_fr += max(1, int(round(c_pause / 5.0)))
        global_events: list[PhoneEvent] = []
        for c_idx, evs in seg_chunk_events:
            off = chunk_starts[c_idx]
            for ev in evs:
                global_events.append(dc_replace(ev, start_fr=int(ev.start_fr) + off, end_fr=int(ev.end_fr) + off))
        out_meta["events"] = global_events
    return stitched, out_meta


def synthesize_multilingual_native(
    text: str,
    *,
    knowledge: MultilingualIPAKnowledge | None = None,
    kb_path: Path | str | None = None,
    runs_override: Sequence[tuple[str, Any]] | None = None,
    params: Any | None = None,
    target_profile: VoiceCloneProfile | None = None,
    target_coherent_phasor: np.ndarray | None = None,
    clone_strength: float = 0.90,
    seam_params: SeamParams | None = None,
    xling_clone: bool = False,
    protect_english_hiatus: bool = False,
    target_enroll_lang: str | None = None,
    xling_cfg: Any | None = None,
    base_policy: str = "sf",
    habit_strength: float = 0.0,
    deep_habit: bool = False,
    quality_tier: str = "realtime",
    prior_weight: float | None = None,
    beam_width: int = 8,
    timbre_field: Any | None = None,
    hq_refine_cfg: Any | None = None,
    hq_packs_dir: Path | str | None = None,
    return_events: bool = False,
    seed: int = 2026,
    rms_target_db: float = -19.5,
    clone_f0: bool | None = None,
    clone_rate: bool | None = None,
    clone_preset: str | None = None,
    zh_p7_preset: str | None = None,
) -> tuple[np.ndarray, LarynxControl, dict[str, Any]]:
    """Synthesize native speech. With xling_clone, protect_english_hiatus opts into
    preserving word-internal English vowel transitions before primary stress.
    """
    from dataclasses import replace as _dc_replace

    eff_tier = str(quality_tier or "realtime").strip().lower()
    if eff_tier not in ("realtime", "hq"):
        raise ValueError(f"Unsupported quality_tier={quality_tier!r}; expected 'realtime' or 'hq'.")
    route_lang = _infer_route_lang(text, runs_override=runs_override)

    from exp_20_pybot_larynx.clone.zh_p7_runtime import (
        CLONE_DEFAULT_PRESET,
        CLONE_PRESET_CHOICES,
        apply_glottal_dynamics_to_ctrl,
        apply_zh_p7_spectral_to_control,
        apply_zh_p7_uv_crisp,
        glottal_dynamics_from_profile,
        is_zh_p7_ready,
        load_zh_p7_base_assets,
        select_zh_p7_base,
        soft_limit_crest,
    )
    from exp_20_pybot_larynx.clone.zh_p8_runtime import (
        ZH_P8_PRESET_NAME,
        apply_zh_p8_full_pipeline,
        smooth_voiced_interpulse_cushion,
    )
    from exp_20_pybot_larynx.clone.zh_p8_xling_bridge import (
        apply_xling_zh_en_p8_bridge,
        is_zh_en_codeswitch,
    )

    if clone_preset is not None:
        eff_p7_preset = str(clone_preset).strip().lower()
    elif zh_p7_preset is not None:
        eff_p7_preset = str(zh_p7_preset).strip().lower()
    elif params is not None and hasattr(params, "clone_preset"):
        eff_p7_preset = str(getattr(params, "clone_preset") or CLONE_DEFAULT_PRESET).strip().lower()
    elif params is not None and hasattr(params, "zh_p7_preset"):
        eff_p7_preset = str(getattr(params, "zh_p7_preset") or CLONE_DEFAULT_PRESET).strip().lower()
    else:
        eff_p7_preset = CLONE_DEFAULT_PRESET
    if eff_p7_preset not in CLONE_PRESET_CHOICES:
        eff_p7_preset = CLONE_DEFAULT_PRESET

    use_zh_p7 = bool(
        target_profile is not None
        and xling_clone
        and getattr(target_profile, "p7_data", None) is not None
        and knowledge is None
        and kb_path is None
        and (not _is_multiregister_policy(str(base_policy or "sf").strip().lower()))
        and _is_pure_zh_utterance(text, runs_override, route_lang)
        and eff_p7_preset != "off"
        and is_zh_p7_ready()
    )

    eff_clone_f0 = (
        bool(clone_f0)
        if clone_f0 is not None
        else (bool(getattr(params, "clone_f0", True)) if params is not None else True)
    )
    eff_clone_rate = (
        clone_rate
        if clone_rate is not None
        else (bool(getattr(params, "clone_rate", False)) if params is not None else None)
    )
    eff_habit_str = float(np.clip(habit_strength, 0.0, 1.0))

    p7_route: dict[str, Any] | None = None
    p7_assets: dict[str, Any] | None = None
    p7_synth_kw: dict[str, float] | None = None
    use_zh_p8_xling_bridge = False
    if use_zh_p7:
        assert target_profile is not None
        p7_route = select_zh_p7_base(target_profile, base_policy=base_policy)
        p7_assets = load_zh_p7_base_assets(str(p7_route["bank_name"]))
        resolved_base = str(p7_route["canon_base"])
        base_spec_id = str(p7_route["bank_name"])
        route_reason = "zh_p7_router"
        route_dists = {bk: float(info["total"]) for bk, info in (p7_route.get("distances") or {}).items()}
        route_gdists = dict(p7_route.get("distances") or {})
        kb = p7_assets["kb"]

        params_eff = params
        rate_comp = float(p7_route.get("rate_comp", 1.0) or 1.0)
        if (eff_clone_rate is not True) and abs(rate_comp - 1.0) > 1e-4 and params_eff is not None and hasattr(params_eff, "speed"):
            try:
                params_eff = _dc_replace(params_eff, speed=float(params_eff.speed) * rate_comp)
            except TypeError:
                import copy as _copy

                p_copy = _copy.copy(params_eff)
                setattr(p_copy, "speed", float(params_eff.speed) * rate_comp)
                params_eff = p_copy

        ctrl, meta = build_multilingual_native_utterance(
            text,
            knowledge=kb,
            runs_override=runs_override,
            params=params_eff,
            seam_params=seam_params,
            base_policy=resolved_base,
            target_profile=target_profile,
            habit_strength=eff_habit_str,
            deep_habit=deep_habit,
            quality_tier="realtime",
            prior_weight=prior_weight,
            beam_width=beam_width,
            hq_packs_dir=hq_packs_dir,
            return_events=True,
            seed=seed,
            clone_f0=eff_clone_f0,
            clone_rate=eff_clone_rate,
            src_profile_override=p7_assets["src_prof"],
        )
        use_male_en_p4 = False
        use_sf_en_p4 = False
        _apply_base_meta(
            meta,
            base_id=resolved_base,
            base_spec_id=base_spec_id,
            base_policy=str(base_policy),
            route_reason=route_reason,
            route_dists=route_dists,
            route_gdists=route_gdists,
            fallback_reason=None,
        )
        bank_name_str = str(p7_route["bank_name"])
        clone_stage_str = "p8" if eff_p7_preset == ZH_P8_PRESET_NAME else "p7"
        meta["kb_variant"] = f"zh_p7_{bank_name_str}"
        meta["clone_bank"] = bank_name_str
        meta["clone_preset"] = eff_p7_preset
        meta["clone_stage"] = clone_stage_str
        meta["zh_p7_bank"] = bank_name_str
        meta["zh_p7_preset"] = eff_p7_preset
        meta["quality_tier_requested"] = eff_tier
        meta["quality_tier_forced"] = "realtime" if eff_tier != "realtime" else None
        eff_phasor = p7_assets["base_phasor"]
    else:
        resolved_base, base_spec_id, route_reason, route_dists, route_gdists, kb, base_fallback_reason = _unpack_base_choice(
            _resolve_base_choice(
                base_policy=base_policy,
                target_profile=target_profile,
                knowledge=knowledge,
                kb_path=kb_path,
                route_lang=route_lang,
                hq_packs_dir=hq_packs_dir,
            )
        )

        need_events = bool(return_events or (target_profile is not None and (xling_clone or eff_habit_str > 1e-4)))
        ctrl, meta = build_multilingual_native_utterance(
            text,
            knowledge=kb,
            runs_override=runs_override,
            params=params,
            seam_params=seam_params,
            base_policy=resolved_base,
            target_profile=target_profile,
            habit_strength=eff_habit_str,
            deep_habit=deep_habit,
            quality_tier=eff_tier,
            prior_weight=prior_weight,
            beam_width=beam_width,
            hq_packs_dir=hq_packs_dir,
            return_events=need_events,
            seed=seed,
            clone_f0=eff_clone_f0,
            clone_rate=eff_clone_rate,
        )
        use_male_en_p4 = bool(resolved_base == "male" and route_lang == "en" and _is_male_en_p4_kb(kb))
        use_sf_en_p4 = bool(resolved_base == "sf" and route_lang == "en" and _is_sf_en_p4_kb(kb))
        _apply_base_meta(
            meta,
            base_id=resolved_base,
            base_spec_id=base_spec_id,
            base_policy=str(base_policy),
            route_reason=route_reason,
            route_dists=route_dists,
            route_gdists=route_gdists,
            fallback_reason=base_fallback_reason,
        )
        meta["kb_variant"] = "male_en_p4" if use_male_en_p4 else ("sf_en_p4" if use_sf_en_p4 else "default")
        meta["clone_bank"] = None
        meta["clone_preset"] = eff_p7_preset if target_profile is not None else None
        meta["clone_stage"] = "legacy" if target_profile is not None else None
        meta["zh_p7_bank"] = None
        meta["zh_p7_preset"] = None
        meta["quality_tier_requested"] = eff_tier
        meta["quality_tier_forced"] = None

        eff_phasor = (
            get_coherent_phasor_for_base(
                resolved_base,
                hq_packs_dir=hq_packs_dir,
                use_male_en_p4=use_male_en_p4,
                use_sf_en_p4=use_sf_en_p4,
            )
            if (use_male_en_p4 or use_sf_en_p4)
            else get_coherent_phasor_for_base(resolved_base, hq_packs_dir=hq_packs_dir)
        )

    if target_profile is not None:
        if use_zh_p7 and p7_assets is not None:
            from exp_20_pybot_larynx.clone.xling_profile import apply_xling_clone_to_control

            raw_ctrl_pre_clone = ctrl.copy()
            ctrl, eff_c_ph, clone_meta = apply_xling_clone_to_control(
                ctrl,
                meta["events"],
                target_profile,
                strength=float(clone_strength),
                target_enroll_lang=target_enroll_lang,
                base_coherent_phasor=eff_phasor,
                seam_params=seam_params,
                cfg=xling_cfg,
                base_id=resolved_base,
                habit_strength=eff_habit_str,
                quality_tier="realtime",
                deep_habit=deep_habit,
                clone_f0=eff_clone_f0,
                src_profile_override=p7_assets["src_prof"],
            )
            p7_data = target_profile.p7_data
            assert p7_data is not None
            if eff_p7_preset == ZH_P8_PRESET_NAME:
                ctrl, eff_c_ph, p8_meta, p7_synth_kw = apply_zh_p8_full_pipeline(
                    raw_ctrl_pre_clone,
                    ctrl,
                    meta["events"],
                    p7_assets["src_stats"],
                    p7_data,
                    target_profile,
                    eff_phasor,
                    strength=float(clone_strength),
                    clone_f0=eff_clone_f0,
                    clone_rate=bool(eff_clone_rate),
                    base_id=resolved_base,
                )
                if p8_meta.get("events") is not None:
                    meta["events"] = p8_meta["events"]
                p8_meta_clean = {k: v for k, v in p8_meta.items() if k != "events"}
                clone_meta = {
                    **clone_meta,
                    **p8_meta_clean,
                    "p73c_glottal": p7_synth_kw,
                    "recommended_subharm_strength": float(p7_synth_kw.get("subharm_strength", 0.0)),
                }
            else:
                ctrl, p7a_meta = apply_zh_p7_spectral_to_control(
                    raw_ctrl_pre_clone,
                    ctrl,
                    meta["events"],
                    p7_assets["src_stats"],
                    p7_data,
                    strength=float(clone_strength),
                    clone_f0=eff_clone_f0,
                    preset=eff_p7_preset,
                )
                glot_raw = p7_data.get("glottal") or glottal_dynamics_from_profile(target_profile)
                glot_nosub = {**glot_raw, "subharm_strength": 0.0, "creak_prob": 0.0}
                glot_strength = float(np.clip(float(clone_strength) * (0.85 / 0.90), 0.0, 1.0))
                ctrl, p7_synth_kw = apply_glottal_dynamics_to_ctrl(
                    ctrl,
                    meta["events"],
                    glot_nosub,
                    strength=glot_strength,
                    clone_f0=eff_clone_f0,
                    apply_f0_declin=False,
                    smooth_boundaries=True,
                    stabilize_loudness=True,
                )
                tgt_f0_med = float(glot_nosub.get("f0_med_hz", getattr(target_profile, "f0_median_hz", 160.0)) or 160.0)
                sub_cap = 0.08 if tgt_f0_med < 145.0 else 0.25
                rec_sub = min(
                    sub_cap,
                    max(
                        float(clone_meta.get("recommended_subharm_strength", 0.0) or 0.0),
                        float(p7_synth_kw["subharm_strength"]),
                    ),
                )
                clone_meta = {
                    **clone_meta,
                    **p7a_meta,
                    "p73c_glottal": p7_synth_kw,
                    "recommended_subharm_strength": round(float(np.clip(rec_sub, 0.0, sub_cap)), 4),
                }
            if not return_events:
                meta.pop("events", None)
        elif xling_clone:
            from exp_20_pybot_larynx.clone.xling_profile import apply_xling_clone_to_control

            use_zh_p8_xling_bridge = bool(
                getattr(target_profile, "p7_data", None) is not None
                and eff_p7_preset == ZH_P8_PRESET_NAME
                and knowledge is None
                and kb_path is None
                and (not _is_multiregister_policy(str(base_policy or "sf").strip().lower()))
                and is_zh_en_codeswitch(text, runs_override, route_lang)
                and is_zh_p7_ready()
            )
            raw_ctrl_pre_xling = ctrl.copy() if use_zh_p8_xling_bridge else None

            # The audition and default clone use strength 0.90. Fade the repair at lower strengths.
            use_hiatus = bool(protect_english_hiatus or getattr(xling_cfg, "protect_vowel_hiatus", False))
            hiatus_mix = float(np.clip(clone_strength / 0.90, 0.0, 1.0)) if use_hiatus else 0.0
            source = prepare_english_hiatus(ctrl, meta["events"], mix=hiatus_mix, generalize=True) if hiatus_mix else ctrl
            xling_kw: dict[str, Any] = {
                "strength": float(clone_strength),
                "target_enroll_lang": target_enroll_lang,
                "base_coherent_phasor": eff_phasor,
                "seam_params": seam_params,
                "cfg": xling_cfg,
                "base_id": resolved_base,
                "habit_strength": eff_habit_str,
                "quality_tier": eff_tier,
                "timbre_field": timbre_field,
                "hq_refine_cfg": hq_refine_cfg,
                "hq_packs_dir": hq_packs_dir,
                "deep_habit": deep_habit,
                "clone_f0": eff_clone_f0,
            }
            if use_male_en_p4:
                xling_kw["use_male_en_p4"] = True
            if use_sf_en_p4:
                xling_kw["use_sf_en_p4"] = True
            ctrl, eff_c_ph, clone_meta = apply_xling_clone_to_control(
                source,
                meta["events"],
                target_profile,
                **xling_kw,
            )
            if hiatus_mix:
                ctrl = preserve_english_hiatus(source, ctrl, meta["events"], mix=hiatus_mix, generalize=True)
            if use_zh_p8_xling_bridge:
                assert raw_ctrl_pre_xling is not None and target_profile.p7_data is not None
                ctrl, eff_c_ph, x1_meta, p7_synth_kw = apply_xling_zh_en_p8_bridge(
                    raw_ctrl_pre_xling,
                    ctrl,
                    meta["events"],
                    target_profile.p7_data,
                    target_profile,
                    eff_c_ph,
                    strength=float(clone_strength),
                    clone_f0=eff_clone_f0,
                    clone_rate=bool(eff_clone_rate),
                    base_id=resolved_base,
                )
                meta["zh_p8_xling_bridge"] = bool(x1_meta.get("p8_xling_bridge", False))
                meta["clone_preset"] = eff_p7_preset
                meta["zh_p7_preset"] = eff_p7_preset
                if meta["zh_p8_xling_bridge"]:
                    meta["clone_stage"] = "p8_xling_bridge"
                clone_meta = {
                    **clone_meta,
                    **x1_meta,
                    "recommended_subharm_strength": float(p7_synth_kw.get("subharm_strength", 0.0)),
                }
            if not return_events:
                meta.pop("events", None)
        else:
            # Legacy single-exit cloning path (100% backward-compatible when xling_clone=False & base_id='sf')
            if resolved_base != "sf" or use_sf_en_p4:
                from exp_20_pybot_larynx.clone.xling_profile import load_base_source_profile

                src_lang_leg = "zh" if (route_lang not in ("zh", "en") or (resolved_base == "male" and not use_male_en_p4)) else route_lang
                src_prof = (
                    load_base_source_profile(
                        resolved_base,
                        src_lang_leg,
                        hq_packs_dir=hq_packs_dir,
                        use_male_en_p4=use_male_en_p4,
                        use_sf_en_p4=use_sf_en_p4,
                    )
                    if (use_male_en_p4 or use_sf_en_p4)
                    else load_base_source_profile(resolved_base, src_lang_leg, hq_packs_dir=hq_packs_dir)
                )
            elif SF_ZH_PROFILE_PATH.is_file():
                src_prof = VoiceCloneProfile.from_json(SF_ZH_PROFILE_PATH.read_text(encoding="utf-8"))
            else:
                src_prof = load_base_speaker_profile()
            ctrl, eff_c_ph, clone_meta = apply_clone_to_control(
                ctrl,
                src_prof,
                target_profile,
                strength=float(clone_strength),
                clone_f0=eff_clone_f0,
                clone_glottal=True,
                base_coherent_phasor=eff_phasor,
            )
            if eff_habit_str > 1e-4:
                from exp_20_pybot_larynx.clone.speaking_habit import (
                    apply_habit_to_control,
                    habit_from_voice_profile,
                )

                ctrl, habit_meta = apply_habit_to_control(
                    ctrl,
                    meta.get("events"),
                    habit_from_voice_profile(src_prof),
                    habit_from_voice_profile(target_profile),
                    strength=eff_habit_str,
                    apply_uv_shift=(clone_meta.get("uv_mode") != "v3_6stratum"),
                    deep_mode=bool(deep_habit and route_lang in ("zh", "en")),
                    lang=route_lang,
                )
                clone_meta = {**clone_meta, "speaking_habit": habit_meta}
                rec_h = float(habit_meta.get("recommended_subharm_strength", 0.0) or 0.0)
                if rec_h > float(clone_meta.get("recommended_subharm_strength", 0.0) or 0.0):
                    clone_meta["recommended_subharm_strength"] = round(rec_h, 4)
            if not return_events:
                meta.pop("events", None)
        eff_phasor = eff_c_ph if eff_c_ph is not None else target_coherent_phasor
        meta["projections"] = 1
        meta["clone"] = clone_meta
        if xling_clone or eff_habit_str > 1e-4:
            if use_zh_p7 and p7_assets is not None:
                if eff_p7_preset == ZH_P8_PRESET_NAME and p7_synth_kw is not None:
                    meta["subharm_strength"] = float(p7_synth_kw.get("subharm_strength", 0.0))
                else:
                    tgt_f0_med_c = float(getattr(target_profile, "f0_median_hz", 160.0) or 160.0)
                    sub_cap_c = 0.08 if tgt_f0_med_c < 145.0 else 0.25
                    meta["subharm_strength"] = min(
                        sub_cap_c,
                        max(
                            float(meta.get("subharm_strength", 0.0)),
                            float(clone_meta.get("recommended_subharm_strength", 0.0) or 0.0),
                        ),
                    )
            elif use_zh_p8_xling_bridge and bool(meta.get("zh_p8_xling_bridge")) and p7_synth_kw is not None:
                meta["subharm_strength"] = float(p7_synth_kw.get("subharm_strength", 0.0))
            else:
                meta["subharm_strength"] = max(
                    float(meta.get("subharm_strength", 0.0)),
                    float(clone_meta.get("recommended_subharm_strength", 0.0) or 0.0),
                )

    if params is not None:
        try:
            from pybot_webui.engine import apply_voice_params
            ctrl = apply_voice_params(ctrl, params, seed)
        except Exception:
            pass

    if use_zh_p7 and p7_route is not None:
        ctrl = apply_zh_p7_uv_crisp(ctrl, float(p7_route.get("uv_crisp_np", 0.0) or 0.0))

    v2_kw: dict[str, Any] = {
        "glottal_mode": "dynamic_coherent",
        "coherent_phasor": eff_phasor,
        "uv_level_boost_db": 0.35,
        "subharm_strength": float(meta.get("subharm_strength", 0.0)),
        "seed": seed,
    }
    x1_active = bool(use_zh_p8_xling_bridge and meta.get("zh_p8_xling_bridge"))
    if (use_zh_p7 or x1_active) and p7_synth_kw is not None:
        v2_kw["ap_glottal_mod"] = float(p7_synth_kw["ap_glottal_mod"])
        v2_kw["coh_mix"] = float(p7_synth_kw["coh_mix"])

    y = synthesize_larynx_v2(ctrl, **v2_kw)
    if use_zh_p7 or x1_active:
        if (x1_active or eff_p7_preset == ZH_P8_PRESET_NAME) and bool((meta.get("clone") or {}).get("p8c_deep_bass")):
            y = smooth_voiced_interpulse_cushion(y, ctrl)
        y = soft_limit_crest(y)
    arr = np.asarray(y, dtype=np.float64)
    rms = float(np.sqrt(np.mean(arr * arr) + 1e-18))
    if rms > 1e-7:
        arr = arr * ((10.0 ** (rms_target_db / 20.0)) / rms)
        peak = float(np.max(np.abs(arr)))
        if peak > 0.96:
            arr = arr * (0.96 / peak)
    return arr, ctrl, meta
