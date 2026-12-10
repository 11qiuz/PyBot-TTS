"""Pure-DSP Multilingual Base Speaker Router (`sf_female_s15`, `male_s16`, extensible to N bases)."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.fft import rfftfreq

from exp_20_pybot_larynx import EXP_DIR, N_FFT, SR
from exp_20_pybot_larynx.clone.profile import (
    VoiceCloneProfile,
    _compute_chest_band_rel_np_8,
    load_base_male_speaker_profile,
    load_base_speaker_profile,
    load_voiced_pool,
    log_env_to_mel_dct,
    voiced_pool_path_for,
)
from exp_20_pybot_larynx.multilingual.knowledge_ipa_native import (
    MultilingualIPAKnowledge,
    SF_NATIVE_JA_KB_PATH,
    SF_NATIVE_KB_PATH,
    SF_NATIVE_KO_KB_PATH,
    get_sf_native_multilingual_kb,
)

MULTILINGUAL_DIR = Path(__file__).resolve().parent
HQ_PACKS_DIR = MULTILINGUAL_DIR / "hq_packs"
SF_FEMALE_BASE_ID = "sf_female_s15"
MALE_BASE_ID = "male_s16"
ZHEN_REGISTER_BASE_IDS: tuple[str, ...] = (
    "zhen_male_bass",
    "zhen_male_baritone",
    "zhen_female_alto",
    "zhen_female_bright",
)
_ZHEN_REGISTER_LABELS: dict[str, str] = {
    "zhen_male_bass": "ZH+EN Native Male Bass (~108 Hz, Stage 17)",
    "zhen_male_baritone": "ZH+EN Native Male Baritone (~142 Hz, Stage 17)",
    "zhen_female_alto": "ZH+EN Native Female Alto (~185 Hz, Stage 17)",
    "zhen_female_bright": "ZH+EN Native Female Bright (~238 Hz, Stage 17)",
}

MALE_NATIVE_KB_PATH = MULTILINGUAL_DIR / "knowledge_male_native_stage16.npz"
MALE_NATIVE_SUMMARY_PATH = MULTILINGUAL_DIR / "knowledge_male_native_stage16_summary.json"

_FREQS = rfftfreq(N_FFT, 1.0 / SR)
_SUPPORTED_LANGS = ("zh", "en", "ja", "ko")

# Pure-DSP perceptual group scales & weights for (log_F0, F1-F3, chest_band_rel_8, Mel-DCT[1..12]).
# Prioritizes pitch register and vocal-tract formants over channel-sensitive Mel-DCT tilt (e.g. 16 kHz mic rolloff).
_GROUP_SPECS: tuple[tuple[str, float, float], ...] = (
    ("log_f0", 0.20, 2.80),
    ("formants_log_f13", 0.16, 1.20),
    ("chest_band_rel_8", 0.35, 0.80),
    ("mel_dct_1_12", 2.40, 0.50),
)

# 4-register ZH+EN routing weights: emphasize register F0 + formants over mic-tilt Mel-DCT[1..12].
_MULTIREG_GROUP_SPECS: tuple[tuple[str, float, float], ...] = (
    ("log_f0", 0.16, 3.60),
    ("formants_log_f13", 0.18, 1.10),
    ("chest_band_rel_8", 0.45, 0.40),
    ("mel_dct_1_12", 3.40, 0.25),
)

_CANONICAL_SHORT_IDS: dict[str, str] = {
    "sf": "sf",
    "sf_female": "sf",
    "sf_female_s15": "sf",
    "female": "sf",
    "male": "male",
    "male_s16": "male",
    "zhen_male_bass": "zhen_male_bass",
    "zhen_male_baritone": "zhen_male_baritone",
    "zhen_female_alto": "zhen_female_alto",
    "zhen_female_bright": "zhen_female_bright",
}


def canonical_base_id(base_id: str) -> str:
    """Map full spec IDs (`sf_female_s15`, `male_s16`) to canonical short IDs (`sf`, `male`)."""
    raw = str(base_id or "sf").strip()
    return _CANONICAL_SHORT_IDS.get(raw.lower(), raw)

_POLICY_ALIASES: dict[str, str] = {
    "sf": SF_FEMALE_BASE_ID,
    "sf_female": SF_FEMALE_BASE_ID,
    "sf_female_s15": SF_FEMALE_BASE_ID,
    "female": SF_FEMALE_BASE_ID,
    "male": MALE_BASE_ID,
    "male_s16": MALE_BASE_ID,
    "bass": "zhen_male_bass",
    "zhen_male_bass": "zhen_male_bass",
    "baritone": "zhen_male_baritone",
    "zhen_male_baritone": "zhen_male_baritone",
    "alto": "zhen_female_alto",
    "zhen_female_alto": "zhen_female_alto",
    "bright": "zhen_female_bright",
    "zhen_female_bright": "zhen_female_bright",
}

_ZHEN_REGISTER_FALLBACK_BASE: dict[str, str] = {
    "zhen_male_bass": MALE_BASE_ID,
    "zhen_male_baritone": MALE_BASE_ID,
    "zhen_female_alto": SF_FEMALE_BASE_ID,
    "zhen_female_bright": SF_FEMALE_BASE_ID,
}


def _sf_default_kb_path() -> Path:
    for cand in (SF_NATIVE_KO_KB_PATH, SF_NATIVE_JA_KB_PATH, SF_NATIVE_KB_PATH):
        if cand.is_file():
            return cand
    return SF_NATIVE_KO_KB_PATH


def _default_profile_maps(prefix: str) -> tuple[dict[str, Path], dict[str, Path]]:
    profs = {lg: MULTILINGUAL_DIR / f"{prefix}_{lg}_profile.json" for lg in _SUPPORTED_LANGS}
    pools = {lg: MULTILINGUAL_DIR / f"{prefix}_{lg}_pool.npz" for lg in _SUPPORTED_LANGS}
    return profs, pools


@dataclass
class BaseSpeakerSpec:
    """Registration record for one native multilingual base speaker."""

    base_id: str
    kb_path: Path
    profile_paths: dict[str, Path] = field(default_factory=dict)
    pool_paths: dict[str, Path] = field(default_factory=dict)
    anchor_profile_path: Path | None = None
    anchor_profile: VoiceCloneProfile | None = None
    fallback_profile_loader: Any = None
    label: str = ""
    supported_langs: tuple[str, ...] = _SUPPORTED_LANGS
    _meta_prof_cache: dict[str, VoiceCloneProfile] = field(default_factory=dict, repr=False, compare=False)

    def is_available(self) -> bool:
        """Return True when the acoustic KB `.npz` exists on disk."""
        return Path(self.kb_path).is_file()

    def supports_lang(self, lang: str) -> bool:
        """Return True if this base supports target language `lang`."""
        norm_lang = str(lang or "zh").strip().lower()
        return norm_lang in self.supported_langs

    def load_profile(self, lang: str = "zh", *, include_pool: bool = True) -> VoiceCloneProfile | None:
        """Load language-matched base source profile (optionally skipping `.npz` pool for fast routing)."""
        norm_lang = str(lang or "zh").strip().lower()
        if (not include_pool) and norm_lang in self._meta_prof_cache:
            return self._meta_prof_cache[norm_lang]

        cand_paths: list[tuple[Path, Path | None]] = []
        if norm_lang in self.profile_paths:
            cand_paths.append((self.profile_paths[norm_lang], self.pool_paths.get(norm_lang)))
        if "zh" in self.profile_paths and norm_lang != "zh":
            cand_paths.append((self.profile_paths["zh"], self.pool_paths.get("zh")))
        if self.anchor_profile_path is not None:
            cand_paths.append((self.anchor_profile_path, voiced_pool_path_for(self.anchor_profile_path)))

        for prof_p, pool_p in cand_paths:
            p = Path(prof_p)
            if not p.is_file():
                continue
            prof = VoiceCloneProfile.from_json(p.read_text(encoding="utf-8"))
            if include_pool:
                if pool_p is not None and Path(pool_p).is_file():
                    prof.voiced_pool = load_voiced_pool(pool_p)
                elif voiced_pool_path_for(p).is_file():
                    prof.voiced_pool = load_voiced_pool(voiced_pool_path_for(p))
            else:
                self._meta_prof_cache[norm_lang] = prof
            return prof

        if self.anchor_profile is not None:
            return self.anchor_profile
        if self.fallback_profile_loader is not None:
            return self.fallback_profile_loader()
        return None


@dataclass(frozen=True)
class BaseRouteDecision:
    """Result returned by `MultilingualBaseRouter.select`."""

    base_id: str
    policy: str
    reason: str
    distance: float
    distances: dict[str, float]
    group_distances: dict[str, dict[str, float]]
    kb_path: Path
    profile_paths: dict[str, Path]
    fallback_reason: str | None = None


def extract_base_routing_features(profile: VoiceCloneProfile) -> dict[str, np.ndarray]:
    """Extract pure-DSP routing signature `(log_F0, F1-F3, chest_band_rel_8, Mel-DCT[1..12])`."""
    feats: dict[str, np.ndarray] = {}

    f0 = float(getattr(profile, "f0_median_hz", 0.0) or 0.0)
    if math.isfinite(f0) and f0 > 20.0:
        feats["log_f0"] = np.array([math.log(max(50.0, f0))], dtype=np.float64)

    f1 = float(getattr(profile, "f1_median_hz", 0.0) or 0.0)
    f2 = float(getattr(profile, "f2_median_hz", 0.0) or 0.0)
    f3 = float(getattr(profile, "f3_median_hz", 0.0) or 0.0)
    if all(math.isfinite(x) and x > 50.0 for x in (f1, f2, f3)):
        feats["formants_log_f13"] = np.log(np.clip([f1, f2, f3], 80.0, 6000.0))
    else:
        f14 = list(getattr(profile, "true_f14_hz", []) or [])
        if len(f14) >= 3 and all(math.isfinite(float(x)) and float(x) > 50.0 for x in f14[:3]):
            feats["formants_log_f13"] = np.log(np.clip(f14[:3], 80.0, 6000.0))

    chest = list(getattr(profile, "chest_band_rel_np_8", []) or [])
    if len(chest) == 8 and all(math.isfinite(float(x)) for x in chest):
        feats["chest_band_rel_8"] = np.asarray(chest, dtype=np.float64)
    elif len(getattr(profile, "voiced_ceps_q32", []) or []) > 0:
        env = np.asarray(profile.voiced_env_mean, dtype=np.float64)
        c8 = _compute_chest_band_rel_np_8(env[None, :], _FREQS)
        if len(c8) == 8:
            feats["chest_band_rel_8"] = np.asarray(c8, dtype=np.float64)

    mel32 = list(getattr(profile, "true_env_mel_q32", []) or [])
    if len(mel32) >= 13 and all(math.isfinite(float(x)) for x in mel32[1:13]):
        feats["mel_dct_1_12"] = np.asarray(mel32[1:13], dtype=np.float64)
    elif len(getattr(profile, "voiced_ceps_q32", []) or []) > 0:
        env = np.asarray(profile.voiced_env_mean, dtype=np.float64)
        mel16 = log_env_to_mel_dct(env, n_dim=16, sr=SR)
        feats["mel_dct_1_12"] = np.asarray(mel16[1:13], dtype=np.float64)

    return feats


def compute_base_acoustic_distance(
    target_profile: VoiceCloneProfile,
    base_profile: VoiceCloneProfile,
    *,
    group_specs: tuple[tuple[str, float, float], ...] | None = None,
) -> tuple[float, dict[str, float]]:
    """Compute weighted standardized DSP distance between target and base speaker profiles."""
    t_feats = extract_base_routing_features(target_profile)
    b_feats = extract_base_routing_features(base_profile)

    weighted_sq = 0.0
    total_w = 0.0
    group_dists: dict[str, float] = {}

    for grp_name, scale, weight in (group_specs or _GROUP_SPECS):
        if grp_name not in t_feats or grp_name not in b_feats:
            continue
        diff = (t_feats[grp_name] - b_feats[grp_name]) / float(scale)
        rms_d = float(np.sqrt(np.mean(diff * diff)))
        group_dists[grp_name] = round(rms_d, 6)
        weighted_sq += float(weight) * (rms_d * rms_d)
        total_w += float(weight)

    if total_w <= 0.0:
        return float("inf"), group_dists
    return float(math.sqrt(weighted_sq / total_w)), group_dists


class MultilingualBaseRouter:
    """Extensible N-base speaker router supporting `sf`, `male`, `<base_id>`, and `auto`."""

    def __init__(self, default_base_id: str = SF_FEMALE_BASE_ID) -> None:
        self._bases: dict[str, BaseSpeakerSpec] = {}
        self._default_base_id = str(default_base_id)

    def register_base(self, spec: BaseSpeakerSpec, *, overwrite: bool = True) -> None:
        """Register or update a base speaker specification."""
        if (not overwrite) and spec.base_id in self._bases:
            raise ValueError(f"Base speaker {spec.base_id!r} is already registered")
        self._bases[str(spec.base_id)] = spec

    def unregister_base(self, base_id: str) -> None:
        """Remove a registered base speaker if present."""
        self._bases.pop(str(base_id), None)

    def register_hq_pack_bases(self, hq_packs_dir: Path | str | None = None) -> list[str]:
        """Auto-discover and register any built M11 4-register ZH+EN packs under `hq_packs/`."""
        hq_dir = Path(hq_packs_dir) if hq_packs_dir is not None else HQ_PACKS_DIR
        if not hq_dir.is_dir():
            return []

        registered: list[str] = []
        for reg_id in ZHEN_REGISTER_BASE_IDS:
            kb_cand = hq_dir / f"knowledge_{reg_id}_stage17.npz"
            if not kb_cand.is_file():
                alt = hq_dir / f"{reg_id}.npz"
                if alt.is_file():
                    kb_cand = alt
            if not kb_cand.is_file():
                continue

            profs = {lg: hq_dir / f"{reg_id}_{lg}_profile.json" for lg in ("zh", "en")}
            pools = {lg: hq_dir / f"{reg_id}_{lg}_pool.npz" for lg in ("zh", "en")}
            self.register_base(
                BaseSpeakerSpec(
                    base_id=reg_id,
                    kb_path=kb_cand,
                    profile_paths=profs,
                    pool_paths=pools,
                    anchor_profile_path=profs["zh"],
                    supported_langs=("zh", "en"),
                    label=_ZHEN_REGISTER_LABELS.get(reg_id, reg_id),
                )
            )
            registered.append(reg_id)
        return registered

    def list_bases(self, *, available_only: bool = False) -> list[str]:
        """Return registered base IDs in registration order."""
        if not available_only:
            return list(self._bases.keys())
        return [bid for bid, spec in self._bases.items() if spec.is_available()]

    def get_spec(self, base_id: str) -> BaseSpeakerSpec:
        """Return `BaseSpeakerSpec` for a registered base ID."""
        bid = _POLICY_ALIASES.get(str(base_id).strip().lower(), str(base_id).strip())
        if bid not in self._bases:
            raise KeyError(f"Unknown base speaker {base_id!r}; registered={list(self._bases.keys())}")
        return self._bases[bid]

    def load_base_kb(self, base_id: str) -> MultilingualIPAKnowledge | None:
        """Load the `MultilingualIPAKnowledge` `.npz` for a registered base ID."""
        spec = self.get_spec(base_id)
        if not Path(spec.kb_path).is_file():
            return None
        return get_sf_native_multilingual_kb(spec.kb_path)

    def load_base_source_profile(self, base_id: str, lang: str = "zh") -> VoiceCloneProfile | None:
        """Load the language-matched source `VoiceCloneProfile` for a registered base ID."""
        spec = self.get_spec(base_id)
        return spec.load_profile(lang=lang)

    def select(
        self,
        target_profile: VoiceCloneProfile | None = None,
        *,
        base_policy: str = "auto",
        lang: str = "zh",
        require_available: bool = False,
    ) -> BaseRouteDecision:
        """Select the optimal base under `base_policy` (`sf` | `male` | `auto` | `auto_multiregister` | `<base_id>`)."""
        if not self._bases:
            raise RuntimeError("No base speakers registered in MultilingualBaseRouter")

        pol_raw = str(base_policy or "auto").strip()
        pol_norm = pol_raw.lower()
        is_auto = pol_norm == "auto"
        is_auto_multireg = pol_norm == "auto_multiregister"

        if not (is_auto or is_auto_multireg):
            orig_target_id = _POLICY_ALIASES.get(pol_norm, pol_raw)
            target_id = orig_target_id
            reason = "policy_explicit"
            fallback_reason: str | None = None
            if target_id not in self._bases:
                fallback_id = _ZHEN_REGISTER_FALLBACK_BASE.get(target_id)
                if fallback_id and fallback_id in self._bases:
                    target_id = fallback_id
                    reason = "policy_register_fallback"
                else:
                    raise ValueError(
                        f"Unsupported base_policy={base_policy!r}; expected 'sf', 'male', 'auto', "
                        f"'auto_multiregister', or {list(self._bases.keys())}"
                    )
            spec = self._bases[target_id]
            if require_available and not spec.is_available():
                raise FileNotFoundError(f"Requested base {target_id!r} KB not found at {spec.kb_path}")
            if reason == "policy_register_fallback":
                fallback_reason = (
                    f"Requested {pol_raw!r} ({orig_target_id}) unavailable (hq_packs missing); "
                    f"fell back to {spec.base_id!r}"
                )
            return BaseRouteDecision(
                base_id=spec.base_id,
                policy=pol_norm,
                reason=reason,
                distance=0.0,
                distances={},
                group_distances={},
                kb_path=spec.kb_path,
                profile_paths=dict(spec.profile_paths),
                fallback_reason=fallback_reason,
            )

        policy_out = "auto_multiregister" if is_auto_multireg else "auto"
        norm_lang = str(lang or "zh").strip().lower()
        candidates = [
            spec
            for spec in self._bases.values()
            if spec.supports_lang(norm_lang) and ((not require_available) or spec.is_available())
        ]
        if not candidates:
            fallback_id = self._default_base_id if self._default_base_id in self._bases else next(iter(self._bases))
            spec = self._bases[fallback_id]
            return BaseRouteDecision(
                base_id=spec.base_id,
                policy=policy_out,
                reason="fallback_no_available_kb",
                distance=0.0,
                distances={},
                group_distances={},
                kb_path=spec.kb_path,
                profile_paths=dict(spec.profile_paths),
            )

        if target_profile is None:
            cand_ids = {s.base_id for s in candidates}
            def_id = self._default_base_id if self._default_base_id in cand_ids else candidates[0].base_id
            spec = self._bases[def_id]
            return BaseRouteDecision(
                base_id=spec.base_id,
                policy=policy_out,
                reason="fallback_default_no_target",
                distance=0.0,
                distances={},
                group_distances={},
                kb_path=spec.kb_path,
                profile_paths=dict(spec.profile_paths),
            )

        use_multireg = False
        if is_auto_multireg and norm_lang in ("zh", "en"):
            zhen_cands = [s for s in candidates if s.base_id in ZHEN_REGISTER_BASE_IDS]
            if len(zhen_cands) >= 2:
                candidates = zhen_cands
                use_multireg = True
        if not use_multireg:
            primary_cands = [s for s in candidates if s.base_id not in ZHEN_REGISTER_BASE_IDS]
            if primary_cands:
                candidates = primary_cands

        distances: dict[str, float] = {}
        group_distances: dict[str, dict[str, float]] = {}
        best_spec: BaseSpeakerSpec | None = None
        best_dist = float("inf")
        active_specs = _MULTIREG_GROUP_SPECS if use_multireg else _GROUP_SPECS

        for spec in candidates:
            base_prof = spec.load_profile(lang=lang, include_pool=False)
            if base_prof is None:
                continue
            dist, g_dists = compute_base_acoustic_distance(
                target_profile,
                base_prof,
                group_specs=active_specs,
            )
            distances[spec.base_id] = round(dist, 6)
            group_distances[spec.base_id] = g_dists
            if dist < best_dist:
                best_dist = dist
                best_spec = spec

        if best_spec is None:
            cand_ids = {s.base_id for s in candidates}
            def_id = self._default_base_id if self._default_base_id in cand_ids else candidates[0].base_id
            spec = self._bases[def_id]
            return BaseRouteDecision(
                base_id=spec.base_id,
                policy=policy_out,
                reason="fallback_no_base_profiles",
                distance=0.0,
                distances=distances,
                group_distances=group_distances,
                kb_path=spec.kb_path,
                profile_paths=dict(spec.profile_paths),
            )

        return BaseRouteDecision(
            base_id=best_spec.base_id,
            policy=policy_out,
            reason="auto_nearest",
            distance=round(best_dist, 6),
            distances=distances,
            group_distances=group_distances,
            kb_path=best_spec.kb_path,
            profile_paths=dict(best_spec.profile_paths),
        )


def build_default_base_router(
    hq_packs_dir: Path | str | None = None,
    *,
    include_hq_packs: bool = False,
) -> MultilingualBaseRouter:
    """Construct default router pre-registered with `sf_female_s15`, `male_s16`, and opt-in `hq_packs/`."""
    router = MultilingualBaseRouter(default_base_id=SF_FEMALE_BASE_ID)

    sf_profs, sf_pools = _default_profile_maps("sf_s13")
    router.register_base(
        BaseSpeakerSpec(
            base_id=SF_FEMALE_BASE_ID,
            kb_path=_sf_default_kb_path(),
            profile_paths=sf_profs,
            pool_paths=sf_pools,
            anchor_profile_path=sf_profs["zh"],
            fallback_profile_loader=load_base_speaker_profile,
            label="SF Bilingual Female (Stage 15)",
        )
    )

    male_profs, male_pools = _default_profile_maps("male_s16")
    router.register_base(
        BaseSpeakerSpec(
            base_id=MALE_BASE_ID,
            kb_path=MALE_NATIVE_KB_PATH,
            profile_paths=male_profs,
            pool_paths=male_pools,
            anchor_profile_path=male_profs["zh"],
            fallback_profile_loader=load_base_male_speaker_profile,
            label="Broadcast North Baritone Male (SSB1863, Stage 16)",
        )
    )
    if include_hq_packs or (hq_packs_dir is not None):
        router.register_hq_pack_bases(hq_packs_dir=hq_packs_dir)
    return router


_DEFAULT_ROUTERS: dict[bool, MultilingualBaseRouter] = {}


def get_default_base_router(
    hq_packs_dir: Path | str | None = None,
    *,
    include_hq_packs: bool = False,
) -> MultilingualBaseRouter:
    """Return cached default `MultilingualBaseRouter` (or fresh router scoped to `hq_packs_dir`)."""
    if hq_packs_dir is not None:
        return build_default_base_router(hq_packs_dir=hq_packs_dir, include_hq_packs=True)
    key = bool(include_hq_packs)
    cached = _DEFAULT_ROUTERS.get(key)
    if cached is None:
        cached = build_default_base_router(include_hq_packs=key)
        _DEFAULT_ROUTERS[key] = cached
    return cached


def clear_base_router_cache() -> None:
    """Clear cached default routers (useful after building new base artifacts)."""
    _DEFAULT_ROUTERS.clear()
