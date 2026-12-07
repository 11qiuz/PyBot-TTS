# C5 Phase 3 Report — Strict Gate Evaluation (`sf_seam` Stops & `xling_120` EN Ablation)

## 1. Overview & Discipline

C5 Phase 3 executed sequentially under the non-negotiable project constraints:
- **Zero runtime neural networks** (`0.0 MB` ML weights) and **zero persistent `.wav` dumps** on disk (all audio scored in `tempfile.TemporaryDirectory()`).
- **Exact same-seed pairing** and strict pre-committed promotion gates: any arm missing even one gate criterion was rejected rather than relaxed or tuned post-hoc.
- **Zero frozen script edits**: `CURRENT.md §6` SHA256-locked `probe_*` / `verify_*` scripts remained untouched.

## 2. Part A — Embedded English Voiceless Onset Stop Aspiration (`sf_seam`)

### Hypothesis & Implementation Tested
In [renderer.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/renderer.py), `EnglishFrontend.plan_run` (`embedded_in_zh=True` only) expanded word-initial / stressed-onset aspirated `/p, t, k/` stops (`>= 17` frames = `85 ms`), and `_enhance_embedded_en_stop_aspiration` applied a pure-DSP `+4.8 dB` (`1.2–6.0 kHz`) / `-4.0 dB` (`<450 Hz`) spectral burst with `bap >= 0.96` on mixed-language runs (`len(langs) >= 2`).

Smoke verification confirmed `0.0` bit-diff on monolingual `fixed_en_00` and `fixed_zh_00` (`seam_params=DEFAULT_SEAM_PARAMS` vs `None`), and confirmed `sf_seam_00` (`Python`) `en:p` expanded to `85.0 ms` (`17` frames).

### Offline Whisper + ECAPA + SeamMetrics Gate ([part_a.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/c5_phase3/part_a.json), `201.3s`)

| Metric | M12 Baseline | C5 Phase 2 Baseline | Part A Candidate | Gate | Status |
|---|---:|---:|---:|---|---|
| `sf_seam` raw CER (`n=30`) | 0.3026 | 0.2894 | 0.3065 | — | — |
| `sf_seam` simp CER (`n=30`) | 0.1444 | **0.1275** | 0.1283 | `< 0.1275` | **FAIL** |
| `sf_seam` EN word recall | 25/42 (59.5%) | 28/42 (66.7%) | 28/42 (66.7%) | `>= 29/42` | **FAIL** |
| `sf_seam` SpkSim | 0.6413 | 0.6391 | 0.6407 | — | — |
| `seam_level_db_p90` (`n=29`) | 14.997 dB (no-seam) | 13.327 dB | 13.532 dB | `<= 13.8 dB` | PASS |
| `seam_f0_st_p90` (`n=29`) | 1.761 st (no-seam) | 1.240 st | 1.238 st | — | — |
| `fixed_en` WER (`n=10`) | 0.0091 | 0.0091 | 0.0091 | `<= 0.0091` | PASS |
| `fixed_zh` CER (`n=10`) | 0.0286 | 0.0358 | 0.0358 | — | — |
| Monolingual bit-diff (`EN/ZH/JA/KO`) | — | 0.0 | 0.0 | `== 0.0` | PASS |

- **Observed failure mode**: lengthening/boosting burst aspiration turned `Tokyo` (`sf_seam_25`) into `Chokyo` and shifted `Python` (`sf_seam_00`) to `團團` rather than English `Python`.
- **Decision**: Part A failed the gate (`gate_passed = False`) and was immediately reverted from [renderer.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/multilingual/renderer.py) (`+0/-96` lines).

## 3. Part B — Offline Paired Same-Seed `xling_120` EN Ablation (`70` items × `3` arms)

To avoid altering `cfg == DEFAULT_XLING_CLONE_CONFIG` branching for `male` (`ascend_2`) in [xling_profile.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/clone/xling_profile.py), [c5_phase3_verify.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/tools/naturalness/c5_phase3_verify.py) ran strictly offline wrappers with identical seeds (`2026 + idx`) across all 70 `xling_v1.json` English items (`ascend_17` 20, `sparkle` 10, `ascend_2` 20, `bdl` 10, `rms` 10):
- **Arm 0 (`baseline_m12_hq`)**: unmodified M12 HQ + C5 Phase 2 baseline.
- **Arm 1 (`xling_en_hf_bap_guard`)**: pure-DSP post-clone guardrail strictly on `is_cross_lingual=True` + `run_lang="en"` voiced frames: recovers `>3 kHz` damped HF deficit relative to each frame's `300–2500 Hz` anchor (`0.55` ramp over `3.0–5.5 kHz`) and caps voiced BAP at `src.bap + 0.03`.
- **Arm 2 (`xling_en_uv_source_guard`)**: Arm 1 plus `uv_blend=0.65` in `build_xling_adapted_target` for cross-lingual runs while keeping `DEFAULT_XLING_CLONE_CONFIG` intact.

### Measured Results ([part_b.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/c5_phase3/part_b.json), `645.02s`)

| Arm | Overall EN WER (70) | xling EN WER (50) | `ascend_17` WER (20) | `sparkle` WER (10) | `ascend_2` WER (20) | `bdl` WER (10) | `rms` WER (10) | Overall SpkSim | `bdl`/`rms` Bit-Diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `baseline_m12_hq` | 0.1947 | 0.2506 | 0.3589 | 0.0837 | 0.2258 | 0.0650 | 0.0450 | 0.3615 | — |
| `xling_en_hf_bap_guard` | **0.1750** (`-0.0197`) | **0.2231** | 0.3341 (`-0.0247`) | 0.0766 | **0.1852** (`-0.0406`) | 0.0650 | 0.0450 | 0.3610 (`-0.0004`) | `0.0` / `0.0` |
| `xling_en_uv_source_guard` | 0.1858 (`-0.0089`) | 0.2382 | **0.3270** (`-0.0319`) | **0.0760** | 0.2305 (`+0.0046`) | 0.0650 | 0.0450 | 0.3594 (`-0.0020`) | `0.0` / `0.0` |

### Promotion Gate Evaluation
- **`xling_en_hf_bap_guard`**:
  - Overall EN WER drop `0.019686 >= 0.015`: **PASS** (improved `ascend_2` `-0.0406`, `ascend_17` `-0.0247`, `sparkle` `-0.0071`).
  - `ascend_17` WER drop `0.024737 >= 0.025`: **FAIL** (missed by `0.000263`).
  - SpkSim delta `-0.00041 >= -0.004`: **PASS** (`0.3615 -> 0.3610`, with `ascend_17` SpkSim rising `0.3358 -> 0.3450`).
  - `bdl` / `rms` bit-diff `0.0`: **PASS**; `ascend_17` max abs diff `0.188838` confirmed hook engaged.
- **`xling_en_uv_source_guard`**:
  - Overall EN WER drop `0.008885 >= 0.015`: **FAIL** (`uv_blend=0.65` helped `ascend_17` to `0.3270` (`-0.03188`), but slightly degraded `ascend_2` `0.2258 -> 0.2305`).
  - `ascend_17` WER drop `0.03188 >= 0.025`: **PASS**.
  - SpkSim delta `-0.002012 >= -0.004`: **PASS**; `bdl` / `rms` bit-diff `0.0`: **PASS**.
- **Decision (`promoted_winner = null`)**: Under strict pre-committed gating, neither arm cleared all 4 checks simultaneously, so [xling_profile.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/clone/xling_profile.py) was **not modified**. Note as diagnostic evidence for future work that `xling_en_hf_bap_guard` improved overall EN WER by `-0.0197` (driven by `-0.0406` on `ascend_2` and `-0.0247` on `ascend_17`) with virtually zero SpkSim loss (`-0.0004`), whereas broad `uv_blend=0.65` hurt `male` (`ascend_2`).

## 4. Phase 3 Tests & Regression Status
- Offline verifier & ablation harness: [c5_phase3_verify.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/tools/naturalness/c5_phase3_verify.py)
- Unit / invariance guards: [test_c5_phase3_fixes.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/tests/test_c5_phase3_fixes.py)
- Production code state: `renderer.py` and `xling_profile.py` untouched beyond C5 Phase 2.
