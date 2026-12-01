"""Output-supervised Mandarin Phone+State Spectral Calibration (0.0 MB ML weights).

Reduces the spectral reconstruction gap toward the same-utterance C0 oracle
for both the studio male base (``native_zh_male_calibration.npz``) and cloned
Chinese target voices (``<profile_id>_cal.npz``) using closed-form RBF+Phone
Ridge regression stored in ``allow_pickle=False`` NPZ archives.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.distance import cdist

from exp_20_pybot_larynx import N_BAP, N_FFT, SR
from exp_20_pybot_larynx.acoustics.knowledge_stage7 import (
    classify_final_group,
    classify_onset_place,
    normalize_of,
)
from exp_20_pybot_larynx.arbiter import SyllableSpan
from exp_20_pybot_larynx.clone.arctic_spectral_calibration import (
    acoustic_features,
    centered,
    log_level,
)
from exp_20_pybot_larynx.larynx.synth import LarynxControl, cep_to_log_env, log_env_to_cep

ZH_ONSETS: tuple[str, ...] = (
    "", "b", "p", "m", "f", "d", "t", "n", "l",
    "z", "c", "s", "zh", "ch", "sh", "r", "j", "q", "x", "g", "k", "h",
)
ZH_FINALS: tuple[str, ...] = (
    "a", "ai", "an", "ang", "ao", "e", "ei", "en", "eng", "er",
    "i", "ia", "ian", "iang", "iao", "ie", "in", "ing", "iong", "iou", "ir", "iz",
    "o", "ong", "ou", "u", "ua", "uai", "uan", "uang", "uei", "uen", "ueng", "uo",
    "v", "van", "ve", "vn",
)
ZH_FINAL_GROUPS: tuple[str, ...] = (
    "SIL", "i_front", "u_round", "v_front_round", "a_open_central",
)
ZH_ONSET_PLACES: tuple[str, ...] = (
    "SIL", "zero", "bilabial", "labiodental", "alveolar",
    "dental", "retroflex", "palatal", "velar",
)

_ONSET_MAP = {k: i for i, k in enumerate(ZH_ONSETS)}
_FINAL_MAP = {k: i for i, k in enumerate(ZH_FINALS)}
_FG_MAP = {k: i for i, k in enumerate(ZH_FINAL_GROUPS)}
_PLACE_MAP = {k: i for i, k in enumerate(ZH_ONSET_PLACES)}

# Layout of phone context vector: onset(22) + final(38) + tone(5) + prev_fg(5) + next_pl(9) + phase(3) + is_on(1) + dur(1)
PHONE_FEAT_DIM = (
    len(ZH_ONSETS)
    + len(ZH_FINALS)
    + 5
    + len(ZH_FINAL_GROUPS)
    + len(ZH_ONSET_PLACES)
    + 3
    + 1
    + 1
)


@dataclass(frozen=True)
class ZhCalibrationConfig:
    """Hyperparameters controlling the closed-form ZhOutputCalibrator Ridge fit."""

    mode: str = "joint"  # "state" | "joint"
    n_centers: int = 96
    lam_scale: float = 0.0025
    phone_lam_scale: float = 0.012
    n_cep: int = 64
    max_delta_neper: float = 1.35
    max_level_neper: float = 0.55
    max_bap_delta: float = 0.22


def extract_zh_phone_frame_features(
    ctrl: LarynxControl,
    zh_spans: list[SyllableSpan] | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build `(T, PHONE_FEAT_DIM)` frame features and `(T,)` speech mask from `zh_spans`."""
    n_fr = len(ctrl.voiced)
    feats = np.zeros((n_fr, PHONE_FEAT_DIM), dtype=np.float64)
    speech_mask = np.zeros(n_fr, dtype=bool)
    if not zh_spans or n_fr == 0:
        return feats, speech_mask

    off_on = 0
    off_fin = off_on + len(ZH_ONSETS)
    off_tone = off_fin + len(ZH_FINALS)
    off_pfg = off_tone + 5
    off_npl = off_pfg + len(ZH_FINAL_GROUPS)
    off_ph = off_npl + len(ZH_ONSET_PLACES)
    off_ison = off_ph + 3
    off_dur = off_ison + 1

    spans = sorted(zh_spans, key=lambda s: int(s.start_fr))
    n_s = len(spans)
    for i, s in enumerate(spans):
        a = max(0, min(n_fr, int(s.start_fr)))
        b = max(a, min(n_fr, int(s.end_fr)))
        if b <= a:
            continue
        sp = max(a, min(b, int(s.split_fr)))
        speech_mask[a:b] = True

        o_norm, f_norm = normalize_of(str(s.onset), str(s.final))
        oi = _ONSET_MAP.get(o_norm, 0)
        fi = _FINAL_MAP.get(f_norm)
        ti = max(0, min(4, int(s.tone or 1) - 1))

        if i == 0 or (a - int(spans[i - 1].end_fr)) >= 3 or float(spans[i - 1].pause_after_ms) >= 25.0:
            pfg = "SIL"
        else:
            _, prev_f = normalize_of(str(spans[i - 1].onset), str(spans[i - 1].final))
            pfg = classify_final_group(prev_f)

        if i == n_s - 1 or (int(spans[i + 1].start_fr) - b) >= 3 or float(s.pause_after_ms) >= 25.0:
            npl = "SIL"
        else:
            nxt_o, _ = normalize_of(str(spans[i + 1].onset), str(spans[i + 1].final))
            npl = classify_onset_place(nxt_o)

        pfgi = _FG_MAP.get(pfg, 0)
        npli = _PLACE_MAP.get(npl, 0)
        dur_feat = float(np.clip(np.log(max(1, b - a)) - 2.8, -2.0, 2.0))

        feats[a:b, off_on + oi] = 1.0
        if fi is not None:
            feats[a:b, off_fin + fi] = 1.0
        feats[a:b, off_tone + ti] = 1.0
        feats[a:b, off_pfg + pfgi] = 1.0
        feats[a:b, off_npl + npli] = 1.0
        feats[a:b, off_dur] = dur_feat

        if sp > a:
            feats[a:sp, off_ison] = 1.0
            ph_on = (np.arange(sp - a, dtype=np.float64) + 0.5) / float(sp - a)
            feats[a:sp, off_ph : off_ph + 3] = np.maximum(
                0.0, 1.0 - np.abs(ph_on[:, None] * 2.0 - np.arange(3)[None, :])
            )
        if b > sp:
            ph_fi = (np.arange(b - sp, dtype=np.float64) + 0.5) / float(b - sp)
            feats[sp:b, off_ph : off_ph + 3] = np.maximum(
                0.0, 1.0 - np.abs(ph_fi[:, None] * 2.0 - np.arange(3)[None, :])
            )

    np.nan_to_num(feats, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return feats, speech_mask


def prepare_training_example(
    ctrl: LarynxControl,
    rendered_wav: np.ndarray,
    zh_spans: list[SyllableSpan] | None,
    ref_wav: np.ndarray,
    *,
    objective: str = "output",
    n_cep: int = 64,
    sr: int = SR,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Align rendered utterance to reference recording and extract `(x_state, x_phone, voiced, y_target)`."""
    if objective not in ("output", "envelope"):
        raise ValueError(f"Unsupported objective: {objective}")

    from exp_20_pybot_larynx.clone.probe_arctic_text_calibration import output_shape
    from exp_20_pybot_larynx.clone.probe_english_envelope import alignment_features, frame_map
    from exp_20_pybot_larynx.clone.probe_studio_en_base_floor import measured_controls
    from exp_20_pybot_larynx.clone.verify_clone_melcd import _rms_norm
    from exp_v15_bznsyp_tts.eval_v15 import _dtw_align_path
    from exp_v5_eval.metrics import _mel_filterbank

    real = _rms_norm(np.asarray(ref_wav, dtype=np.float64), target_dbfs=-20.0)
    rend = _rms_norm(np.asarray(rendered_wav, dtype=np.float64), target_dbfs=-20.0)
    target = measured_controls(real)

    inp, active = alignment_features(rend, ctrl)
    ref_f, real_active = alignment_features(real, target)
    a, b = _dtw_align_path(inp, ref_f)
    mapping = frame_map(ctrl, target, a, b)

    x_phone, speech_mask = extract_zh_phone_frame_features(ctrl, zh_spans)
    keep = mapping.valid & active & (speech_mask if zh_spans else True)
    if int(np.sum(keep)) < 8:
        keep = mapping.valid & active
    if not np.any(keep):
        n_bap = ctrl.bap.shape[1]
        return (
            np.zeros((0, 74), dtype=np.float64),
            np.zeros((0, PHONE_FEAT_DIM), dtype=np.float64),
            np.zeros(0, dtype=bool),
            np.zeros((0, n_cep + 1 + n_bap), dtype=np.float64),
        )

    if objective == "envelope":
        delta_env = centered(mapping.sample(target.log_env)) - centered(ctrl.log_env)
    else:
        actual = output_shape(rend, len(ctrl.voiced))
        wanted = mapping.sample(output_shape(real, len(target.voiced)))
        bank = _mel_filterbank(sr, 2048, 40)
        centers = np.fft.rfftfreq(2048, 1.0 / sr)[bank.argmax(1)]
        hz = np.fft.rfftfreq(ctrl.n_fft, 1.0 / sr)
        delta_mel = wanted - actual
        delta_env = np.array([np.interp(hz, centers, row) for row in delta_mel], dtype=np.float64)

    y_cep = log_env_to_cep(delta_env, n_cep=n_cep)
    y_lvl = (mapping.sample(log_level(target.log_env)) - log_level(ctrl.log_env)).ravel()
    y_lvl = y_lvl - float(np.median(y_lvl[keep]))
    y_lvl = np.clip(y_lvl, -0.8, 0.8)[:, None]
    y_bap = np.clip(mapping.sample(target.bap) - ctrl.bap, -0.30, 0.30)

    x_state = acoustic_features(ctrl)
    y_all = np.concatenate([y_cep, y_lvl, y_bap], axis=1)
    idx = np.flatnonzero(keep)
    return (
        x_state[idx].astype(np.float64),
        x_phone[idx].astype(np.float64),
        ctrl.voiced[idx].astype(bool),
        y_all[idx].astype(np.float64),
    )


@dataclass
class _BranchRidgeModel:
    mean: np.ndarray
    scale: np.ndarray
    centers: np.ndarray
    weights: np.ndarray

    @staticmethod
    def design(
        z_state: np.ndarray,
        centers: np.ndarray,
        x_phone: np.ndarray | None = None,
    ) -> np.ndarray:
        if len(centers) > 0:
            dist = cdist(z_state[:, :24], centers, metric="sqeuclidean") / 24.0
            radial = np.exp(-dist / 0.65)
            blocks = [np.ones((len(z_state), 1), dtype=np.float64), z_state, radial]
        else:
            blocks = [np.ones((len(z_state), 1), dtype=np.float64), z_state]
        if x_phone is not None and x_phone.shape[1] > 0:
            blocks.append(x_phone)
        return np.concatenate(blocks, axis=1)

    @classmethod
    def fit(
        cls,
        x_state: np.ndarray,
        x_phone: np.ndarray | None,
        y: np.ndarray,
        config: ZhCalibrationConfig,
        *,
        is_voiced: bool,
    ) -> _BranchRidgeModel:
        d_out = y.shape[1]
        d_state = x_state.shape[1] if x_state.ndim == 2 and x_state.shape[0] > 0 else 74
        d_phone = x_phone.shape[1] if (x_phone is not None and config.mode == "joint") else 0

        if len(x_state) < 8:
            zeros_w = np.zeros((1 + d_state + d_phone, d_out), dtype=np.float64)
            return cls(
                mean=np.zeros(d_state, dtype=np.float64),
                scale=np.ones(d_state, dtype=np.float64),
                centers=np.zeros((0, 24), dtype=np.float64),
                weights=zeros_w,
            )

        mean = x_state.mean(axis=0)
        scale = np.maximum(x_state.std(axis=0), 0.09)
        z = np.clip((x_state - mean) / scale, -4.0, 4.0)

        rng = np.random.default_rng(20261130 + (1 if is_voiced else 0))
        k_c = min(int(config.n_centers), max(8, len(z) // 8))
        if len(z) < 40:
            centers = np.zeros((0, 24), dtype=np.float64)
        else:
            c_idx = rng.choice(len(z), size=k_c, replace=False)
            centers = z[c_idx, :24].copy()
            s_idx = rng.choice(len(z), size=min(8000, len(z)), replace=False)
            sample = z[s_idx, :24]
            for _ in range(5):
                nearest = cdist(sample, centers, metric="sqeuclidean").argmin(axis=1)
                for cid in np.unique(nearest):
                    centers[cid] = sample[nearest == cid].mean(axis=0)

        use_phone = x_phone if config.mode == "joint" else None
        A = cls.design(z, centers, use_phone)
        n_rows, n_cols = A.shape
        n_sr = 1 + d_state + len(centers)

        pen = np.empty(n_cols, dtype=np.float64)
        pen[0] = 1e-5 * float(n_rows)
        base_lam = float(config.lam_scale) * (1.0 if is_voiced else max(2.0, 40.0 / max(1.0, float(n_rows))))
        pen[1:n_sr] = max(1e-6, base_lam) * float(n_rows)
        if n_cols > n_sr:
            ph_lam = float(config.phone_lam_scale) * (1.0 if is_voiced else 4.0)
            pen[n_sr:] = max(1e-6, ph_lam) * float(n_rows)

        ata = A.T @ A + np.diag(pen)
        aty = A.T @ y
        try:
            W = np.linalg.solve(ata, aty)
        except np.linalg.LinAlgError:
            W, *_ = np.linalg.lstsq(ata, aty, rcond=None)
        return cls(mean=mean, scale=scale, centers=centers, weights=W)

    def predict(self, x_state: np.ndarray, x_phone: np.ndarray | None, mode: str) -> np.ndarray:
        z = np.clip((x_state - self.mean) / self.scale, -4.0, 4.0)
        use_ph = x_phone if (mode == "joint" and x_phone is not None) else None
        A = self.design(z, self.centers, use_ph)
        if A.shape[1] != self.weights.shape[0]:
            # Graceful guard if saved branch fell back to zero centers
            if A.shape[1] > self.weights.shape[0]:
                A = A[:, : self.weights.shape[0]]
            else:
                pad = np.zeros((len(A), self.weights.shape[0] - A.shape[1]), dtype=np.float64)
                A = np.concatenate([A, pad], axis=1)
        return A @ self.weights


class ZhOutputCalibrator:
    """Mandarin Phone+State output-supervised residual calibrator stored as allow_pickle=False NPZ."""

    def __init__(
        self,
        *,
        models: tuple[_BranchRidgeModel, _BranchRidgeModel],
        config: ZhCalibrationConfig,
        env_strength: float = 1.0,
        level_strength: float = 0.0,
        bap_strength: float = 0.0,
        n_fft: int = N_FFT,
        sr: int = SR,
        speaker_id: str = "",
        n_enroll: int = 0,
    ) -> None:
        self.models = models
        self.config = config
        self.env_strength = float(env_strength)
        self.level_strength = float(level_strength)
        self.bap_strength = float(bap_strength)
        self.n_fft = int(n_fft)
        self.sr = int(sr)
        self.speaker_id = str(speaker_id)
        self.n_enroll = int(n_enroll)
        self.mode = str(config.mode)

    @classmethod
    def fit_from_prepared(
        cls,
        prepared: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
        *,
        config: ZhCalibrationConfig | None = None,
        env_strength: float = 1.0,
        level_strength: float = 0.0,
        bap_strength: float = 0.0,
        n_fft: int = N_FFT,
        sr: int = SR,
        speaker_id: str = "",
    ) -> ZhOutputCalibrator:
        cfg = config or ZhCalibrationConfig()
        xs_list = [p[0] for p in prepared if len(p[0]) > 0]
        if not xs_list:
            raise ValueError("Cannot fit ZhOutputCalibrator with 0 valid active frames.")
        X_state = np.concatenate([p[0] for p in prepared if len(p[0]) > 0], axis=0)
        X_phone = np.concatenate([p[1] for p in prepared if len(p[0]) > 0], axis=0)
        V = np.concatenate([p[2] for p in prepared if len(p[0]) > 0], axis=0)
        Y = np.concatenate([p[3] for p in prepared if len(p[0]) > 0], axis=0)

        m_uv = _BranchRidgeModel.fit(
            X_state[~V], X_phone[~V] if cfg.mode == "joint" else None, Y[~V], cfg, is_voiced=False
        )
        m_v = _BranchRidgeModel.fit(
            X_state[V], X_phone[V] if cfg.mode == "joint" else None, Y[V], cfg, is_voiced=True
        )
        return cls(
            models=(m_uv, m_v),
            config=cfg,
            env_strength=env_strength,
            level_strength=level_strength,
            bap_strength=bap_strength,
            n_fft=n_fft,
            sr=sr,
            speaker_id=speaker_id,
            n_enroll=len(prepared),
        )

    @classmethod
    def fit(
        cls,
        examples: list[tuple[LarynxControl, np.ndarray, list[SyllableSpan] | None, np.ndarray]],
        *,
        config: ZhCalibrationConfig | None = None,
        objective: str = "output",
        env_strength: float = 1.0,
        level_strength: float = 0.0,
        bap_strength: float = 0.0,
        speaker_id: str = "",
        sr: int = SR,
    ) -> ZhOutputCalibrator:
        cfg = config or ZhCalibrationConfig()
        if not examples:
            raise ValueError("examples must be non-empty")
        n_fft = int(examples[0][0].n_fft)
        prepared = [
            prepare_training_example(
                ctrl, rend_wav, spans, ref_wav, objective=objective, n_cep=cfg.n_cep, sr=sr
            )
            for ctrl, rend_wav, spans, ref_wav in examples
        ]
        return cls.fit_from_prepared(
            prepared,
            config=cfg,
            env_strength=env_strength,
            level_strength=level_strength,
            bap_strength=bap_strength,
            n_fft=n_fft,
            sr=sr,
            speaker_id=speaker_id,
        )

    def apply(
        self,
        ctrl: LarynxControl,
        zh_spans: list[SyllableSpan] | None = None,
        *,
        env_strength: float | None = None,
        level_strength: float | None = None,
        bap_strength: float | None = None,
        scale: float = 1.0,
    ) -> LarynxControl:
        out = ctrl.copy()
        s = float(scale)
        n_fr = len(out.voiced)
        if n_fr == 0 or s <= 0.0 or not np.isfinite(s):
            return out

        eff_env_s = (self.env_strength if env_strength is None else float(env_strength)) * s
        eff_lvl_s = (self.level_strength if level_strength is None else float(level_strength)) * s
        eff_bap_s = (self.bap_strength if bap_strength is None else float(bap_strength)) * s
        if abs(eff_env_s) < 1e-6 and abs(eff_lvl_s) < 1e-6 and abs(eff_bap_s) < 1e-6:
            return out

        level = log_level(out.log_env).ravel()
        active = level > (np.percentile(level, 90) - 4.5)
        x_phone, speech_mask = extract_zh_phone_frame_features(out, zh_spans)
        if zh_spans:
            apply_mask = active & speech_mask
        elif self.config.mode == "joint":
            # Joint mode requires span timing; skip safely if no ZH spans given
            return out
        else:
            apply_mask = active

        if not np.any(apply_mask):
            return out

        x_state = acoustic_features(out)
        n_cep = int(self.config.n_cep)
        n_bap = out.bap.shape[1]
        pred = np.zeros((n_fr, n_cep + 1 + n_bap), dtype=np.float64)

        for flag, mdl in enumerate(self.models):
            use = (out.voiced == bool(flag)) & apply_mask
            if np.any(use):
                p = mdl.predict(
                    x_state[use],
                    x_phone[use] if self.config.mode == "joint" else None,
                    self.config.mode,
                )
                pred[use] = p

        # Smooth corrections across frames while leaving pauses untouched
        if abs(eff_env_s) >= 1e-6:
            raw_cep = pred[:, :n_cep]
            d_env = cep_to_log_env(raw_cep, n_bins=out.log_env.shape[1])
            d_env = gaussian_filter1d(d_env, sigma=0.8, axis=0, mode="nearest")
            d_env = np.clip(d_env, -self.config.max_delta_neper, self.config.max_delta_neper)

            hz = np.fft.rfftfreq(out.n_fft, 1.0 / self.sr)
            hf_taper = np.clip((8200.0 - hz) / 1000.0, 0.0, 1.0)[None, :]
            d_env *= hf_taper

            env_act = out.log_env[apply_mask]
            changed = env_act + eff_env_s * d_env[apply_mask]
            # Preserve frame level cleanly before optional level adjustment
            changed = changed + (log_level(env_act) - log_level(changed))
            out.log_env[apply_mask] = changed

        if abs(eff_lvl_s) >= 1e-6:
            d_lvl = gaussian_filter1d(pred[:, n_cep], sigma=1.2, axis=0, mode="nearest")
            d_lvl = np.clip(d_lvl, -self.config.max_level_neper, self.config.max_level_neper)
            out.log_env[apply_mask] += (eff_lvl_s * d_lvl[apply_mask])[:, None]

        if abs(eff_bap_s) >= 1e-6:
            d_bap = gaussian_filter1d(pred[:, n_cep + 1 : n_cep + 1 + n_bap], sigma=0.8, axis=0, mode="nearest")
            d_bap = np.clip(d_bap, -self.config.max_bap_delta, self.config.max_bap_delta)
            out.bap[apply_mask] = np.clip(out.bap[apply_mask] + eff_bap_s * d_bap[apply_mask], 0.004, 0.985)

        np.nan_to_num(out.log_env, copy=False, nan=-10.0, posinf=5.0, neginf=-12.0)
        return out

    def save(self, path: Path | str) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "format_version": np.array([1], dtype=np.int32),
            "mode": np.array(self.config.mode),
            "n_centers": np.array([self.config.n_centers], dtype=np.int32),
            "lam_scale": np.array([self.config.lam_scale], dtype=np.float64),
            "phone_lam_scale": np.array([self.config.phone_lam_scale], dtype=np.float64),
            "n_cep": np.array([self.config.n_cep], dtype=np.int32),
            "max_delta_neper": np.array([self.config.max_delta_neper], dtype=np.float64),
            "max_level_neper": np.array([self.config.max_level_neper], dtype=np.float64),
            "max_bap_delta": np.array([self.config.max_bap_delta], dtype=np.float64),
            "env_strength": np.array([self.env_strength], dtype=np.float64),
            "level_strength": np.array([self.level_strength], dtype=np.float64),
            "bap_strength": np.array([self.bap_strength], dtype=np.float64),
            "n_fft": np.array([self.n_fft], dtype=np.int32),
            "sr": np.array([self.sr], dtype=np.int32),
            "speaker_id": np.array(self.speaker_id),
            "n_enroll": np.array([self.n_enroll], dtype=np.int32),
        }
        for i, m in enumerate(self.models):
            payload[f"mean_{i}"] = m.mean.astype(np.float64)
            payload[f"scale_{i}"] = m.scale.astype(np.float64)
            payload[f"centers_{i}"] = m.centers.astype(np.float64)
            payload[f"weights_{i}"] = m.weights.astype(np.float32)

        tmp = p.with_suffix(".npz.tmp")
        with open(tmp, "wb") as f:
            np.savez_compressed(f, **payload)
        import os
        os.replace(tmp, p)
        return p

    @classmethod
    def load(cls, path: Path | str) -> ZhOutputCalibrator:
        p = Path(path)
        with np.load(p, allow_pickle=False) as d:
            cfg = ZhCalibrationConfig(
                mode=str(d["mode"].item()),
                n_centers=int(d["n_centers"].item()),
                lam_scale=float(d["lam_scale"].item()),
                phone_lam_scale=float(d["phone_lam_scale"].item()),
                n_cep=int(d["n_cep"].item()),
                max_delta_neper=float(d["max_delta_neper"].item()),
                max_level_neper=float(d["max_level_neper"].item()),
                max_bap_delta=float(d["max_bap_delta"].item()),
            )
            models = tuple(
                _BranchRidgeModel(
                    mean=d[f"mean_{i}"].astype(np.float64),
                    scale=d[f"scale_{i}"].astype(np.float64),
                    centers=d[f"centers_{i}"].astype(np.float64),
                    weights=d[f"weights_{i}"].astype(np.float64),
                )
                for i in range(2)
            )
            return cls(
                models=(models[0], models[1]),
                config=cfg,
                env_strength=float(d["env_strength"].item()),
                level_strength=float(d["level_strength"].item()),
                bap_strength=float(d["bap_strength"].item()),
                n_fft=int(d["n_fft"].item()),
                sr=int(d["sr"].item()),
                speaker_id=str(d["speaker_id"].item()),
                n_enroll=int(d["n_enroll"].item()),
            )
