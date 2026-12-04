# ZH+EN Upper-Bound Analysis & M10 External Open-Source TTS Benchmark

> **Scope**: 100% ZH+EN evaluation (`JA`/`KO` frozen after M9). Compares PyBot-TTS (`0.0 MB` ML weights, pure NumPy/SciPy DSP) against Kaggle T4 cloud runs of open-source neural TTS systems (`F5-TTS`, `Piper`, plus failed installs `Kokoro-82M` / `OpenVoice V2`) and oracle baselines (`PyBot C0`, `Real Human`) under an identical offline judge harness.

- **Blind Audition Page**: [voice-cue-19-ext-benchmark.html](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/docs/voice-cue-19-ext-benchmark.html) (`12,821,037 B`, `8` blind groups × `38` `-20 dBFS` embedded WAVs, zero spoilers; key stored separately in [blind_key.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/ext_benchmark/blind_key.json))
- **Scored Artifacts**: [m10_benchmark_summary.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/ext_benchmark/m10_benchmark_summary.json), [ext_judge_results.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/ext_benchmark/ext_judge_results.json), [ext_paired_timbre_results.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/ext_benchmark/ext_paired_timbre_results.json)
- **Benchmark Scripts**: [pack_m10_inputs.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/tools/cloud/pack_m10_inputs.py), [run_m10_kaggle.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/tools/cloud/kaggle_m10_ext_tts/run_m10_kaggle.py), [score_m10_outputs.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/tools/bench_external/score_m10_outputs.py), [build_voice_cue_19_ext.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/tools/bench_external/build_voice_cue_19_ext.py)

---

## 1. Experiment Setup & Apples-to-Apples Controls

1. **Frozen Evaluation Suites (`210` prompts per external system)**:
   - **`xling_120`** ([xling_v1.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/eval_sets/xling_v1.json)): `5` speakers (`ascend_17`, `ascend_2`, `bdl`, `rms`, `sparkle`) × (`50` ZH + `70` EN = `120` utterances), testing both same-language and cross-lingual zero-shot voice cloning.
   - **`paired_timbre`** ([split.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/paired_timbre/data/split.json)): `bdl` & `rms` × `20` locked EN sentences = `40` utterances (`12` enrollment clips and `12` strictly disjoint judge reference clips per speaker).
   - **Native Clarity / Code-Switching Subsets**: `fixed_zh` (`10` Mandarin prompts), `fixed_en` (`10` English prompts), and `sf_seam` (`30` mixed ZH+EN code-switching prompts).
2. **Offline Judge Environment**:
   - Speaker identity: `speechbrain/spkrec-ecapa-voxceleb` (192-d L2 cosine similarity). Paired timbre metrics computed via [score_paired_timbre.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/tools/judge/score_paired_timbre.py) (`2,000`-resample paired bootstrap, `seed=2026`).
   - Intelligibility: `faster-whisper/large-v3-turbo` (`int8`, CPU) via [judge_cli.py](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/tools/judge/judge_cli.py), reporting **CER** for `zh` / `mixed` and **WER** for `en`.
   - **Mel-LSD Scope**: Same-clock frame-aligned `Mel-LSD` (`PyBot M9 hq = 6.3109 dB` [`bdl=6.4578`, `rms=6.1639`] vs `M7 realtime = 6.3837 dB` [`bdl=6.5270`, `rms=6.2403`], `paired_delta = -0.0728 dB`, per [summary.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/m8_scaling_locked/paired_timbre/summary.json)) requires identical ARCTIC phoneme timestamps; external neural TTS models generate free-duration waveforms and are therefore compared cleanly on time-invariant ECAPA speaker identity and Whisper CER/WER.
3. **Zero-ML Runtime Integrity**:
   - `exp_20_pybot_larynx/tests/test_runtime_has_no_neural_imports.py` verified **`1 passed`** (`0.0 MB` neural weights in PyBot synthesis runtime; external neural tools remain strictly isolated inside `tools/cloud/` and `tools/bench_external/`).

---

## 2. Kaggle Cloud Execution Status & Sanity Audit

Kaggle runner `qiuz11/pybot-tts-m10-external-open-source-tts-benchmark` executed all `4` external systems in isolated `try/except` blocks on a Linux Tesla T4 container (`m10_ext_out.zip`, `420` generated 24 kHz mono PCM_16 WAVs):

| External System | Tier / Cloning | Kaggle Status | Generated | Root Cause / Execution Note |
|---|---|---|---:|---|
| **`piper`** | Tier 1 CPU (`zh_CN-huayan-medium` + `en_US-lessac-medium`), non-cloning | `install_ok = true` | `210 / 210` | Clean CPU inference (`warmup=1.039s`, `total_wall=32.126s`, `audio=656.95s`). |
| **`f5_tts`** | Tier 3b T4 GPU `fp16` (`F5TTS_v1_Base`), zero-shot cloning | `install_ok = true` | `210 / 210` | Clean CUDA `fp16` inference (`warmup=22.324s`, `total_wall=513.266s`, `audio=735.264s`). |
| **`kokoro`** | Tier 2 CPU (`Kokoro-82M` `v1.1-zh` + `v1.0`), non-cloning | `install_ok = false` | `0 / 210` | Failed on Kaggle: `pip install -q kokoro>=0.9.4 misaki[zh,en] soundfile scipy numpy` exited with code `1`. |
| **`openvoice_v2`** | Tier 3a zero-shot cross-lingual (`MeloTTS` + `OpenVoiceV2`) | `install_ok = false` | `0 / 210` | Failed on Kaggle: `/usr/bin/python3 -m venv --system-site-packages` failed because `python3-venv` is missing in the Kaggle base image. |

> [!NOTE]
> **Sanity-Rate Bug Audit (`run_m10_kaggle.py:154-159`)**: `ext_stats.json` reported `sanity_rate = 0.3095` (`65/210`) for `piper` and `0.7667` (`161/210`) for `f5_tts` because `_to_24k_mono_and_write` evaluated `peak <= 1.0` on the **pre-normalization** `peak` variable before `arr = arr * (0.98 / peak)` scaled peaks down to `0.9800`. Local re-verification with `exp_v5_eval.metrics.check_wav_sanity(..., expected_sr=24000)` confirmed **`210/210 (100%)`** clean audio for both `piper` (duration `0.75–8.12s`, median RMS `-15.43` to `-16.54 dB`, max peak `0.9800`) and `f5_tts` (duration `0.85–8.03s`, median RMS `-18.65` to `-22.63 dB`, max peak `0.9800`), with `0` missing/empty/non-finite WAVs.

---

## 3. Unified M10 Benchmark Comparison (ZH+EN)

### 3.1 Main System Matrix

| System | Type / Cloning | Model+Dep (MB) | Peak VRAM (MB) | Device & Med / P90 RTF | `xling_120` Spk Sim (`zh` / `en`) | `xling_120` ASR (`zh_cer` / `en_wer`) | `fixed_zh` CER | `fixed_en` WER | `sf_seam` CER | `paired_timbre` `target_sim` / `switch_margin` |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| **`Real Human`** | Real Recordings | — | — | — | `0.7404` / `0.7154` (P0 `real`) | `0.1003` / `0.0725` (P0 `real`) | — | — | `0.2876` (P0 `real`) | **`0.8025`** / **`1.4140`** (`1.00`) |
| **`PyBot C0`** | `0.0 MB` ML Vocoder Oracle | `0.0` (ML) | `0.0` | CPU `0.2059` / — (P0) | `0.6868` / `0.6410` (P0 `c0`) | `0.1111` / `0.0803` (P0 `c0`) | — | — | `0.2892` (P0 `c0`) | **`0.7224`** / **`1.2880`** (`1.00`) |
| **`PyBot M9 (HQ)`** | `0.0 MB` ML Zero-Shot DSP | `0.0` (ML) | `0.0` | CPU `0.1097` / `0.1500` (`hq` locked); `0.0500` (`s13_clone` P0) | `0.3532` (`0.3496` / `0.3558`) | `0.1477` (`0.1013` / `0.1808`) | `0.0286` (M5 `zh_10`); `0.022` (WebUI Stage 7) | `0.0091` (M5 `en_10`); `0.009` (WebUI `sparkle`) | `0.2882` (P0 `s13_native`) | `0.2949` / `0.4438` (`0.95`) |
| **`F5-TTS`** (`F5TTS_v1_Base`) | Neural Flow-Matching Zero-Shot | `4,286.27` | `2,478.72` | T4 `cuda_fp16` `0.6603` / `0.9532` | **`0.6116`** (`0.6449` / `0.5878`) | **`0.0663`** (`0.0373` / `0.0870`) | **`0.0210`** | **`0.0000`** | **`0.0324`** | `0.6816` / `1.2191` (`1.00`) |
| **`Piper`** (`huayan`+`lessac`) | Neural VITS/ONNX Non-Cloning | `244.46` | `0.0` | CPU **`0.0613`** / `0.0916` | `0.1344` (`0.2067` / `0.0827`) | `0.0853` (`0.0977` / `0.0765`) | `0.1165` | **`0.0000`** | `0.1326` | `0.0643` / `0.0000` (`0.00`) |
| `Kokoro-82M` / `OpenVoice V2` | Neural (Kaggle install failed) | — / `18.69` | — | Kaggle error (`misaki[zh,en]` / `python3-venv`) | — | — | — | — | — | — |

*Notes on table scopes*:
- `P0 real` / `P0 c0` aggregate all recorded (`n=26 zh`, `n=96 en`, `n=20 mixed`) items from [judge.json](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/exp_20_pybot_larynx/samples/p0_baseline/judge.json) and [xling-ja-progress.md](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/docs/xling-ja-progress.md); `sf_seam` `real`/`c0` (`0.2876`/`0.2892`) reflects conversational code-switching transcription difficulty on `sf_bilingual` heldout recordings, whereas `F5-TTS` (`0.0324`) and `Piper` (`0.1326`) read the clean `30` synthetic `sf_seam` prompts.
- Native `PyBot` M5 intelligibility check (`zh_10 CER = 0.0286`, `en_10 WER = 0.0091`) sits essentially at `F5-TTS`'s clean-text `fixed_zh` (`0.0210`) / `fixed_en` (`0.0000`) ceiling (`0.0286` vs `0.0210`), showing PyBot's native ZH/EN intelligibility deficit occurs mainly during cross-lingual cloning (`en->zh`, `zh->en`) rather than native synthesis.

### 3.2 `paired_timbre` Locked Detail (`bdl` & `rms` × `20` EN Texts, `ext_paired_timbre_results.json`)

| Variant | `target_sim` [95% CI] | `margin` [95% CI] | `switch_margin` [95% CI] | `both_identified` | `bdl` `target_sim` / `margin` | `rms` `target_sim` / `margin` | `Δ target_sim` vs `pybot_m9` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `real_human` | `0.8025` `[0.7741, 0.8244]` | `0.7070` `[0.6733, 0.7360]` | `1.4140` `[1.3465, 1.4720]` | `1.00` | `0.7788` / `0.7038` | `0.8263` / `0.7102` | `+0.5077` `[+0.4863, +0.5303]` |
| **`pybot_c0`** (Oracle) | **`0.7224`** `[0.6920, 0.7485]` | **`0.6440`** `[0.6080, 0.6737]` | **`1.2880`** `[1.2160, 1.3474]` | `1.00` | `0.6950` / `0.6366` | **`0.7497`** / **`0.6514`** | `+0.4275` `[+0.4026, +0.4533]` |
| `ext_f5_tts` (T4 Neural) | `0.6816` `[0.6588, 0.7024]` | `0.6096` `[0.5844, 0.6311]` | `1.2191` `[1.1688, 1.2623]` | `1.00` | `0.6888` / `0.6362` | `0.6744` / `0.5829` | `+0.3867` `[+0.3636, +0.4112]` |
| `pybot_m9` (`m8_hq`) | `0.2949` `[0.2720, 0.3177]` | `0.2219` `[0.1987, 0.2436]` | `0.4438` `[0.3974, 0.4873]` | `0.95` | `0.3671` / `0.3079` | **`0.2227`** / **`0.1359`** | `0.0000` (baseline) |
| `ext_piper` (Non-Cloning) | `0.0643` `[0.0490, 0.0784]` | `0.0000` | `0.0000` | `0.00` | `0.0071` / `-0.1145` | `0.1215` / `+0.1145` | `-0.2306` `[-0.2536, -0.2080]` |

### 3.3 `xling_120` Speaker × Language Breakdown (`PyBot M9` vs `F5-TTS` vs `Piper`)

| Speaker (Type / Base F0) | Lang (`n`) | `PyBot M9` Sim / Err | `F5-TTS` Sim / Err | `Piper` Sim / Err | Diagnostic Observation |
|---|---|---:|---:|---:|---|
| `ascend_17` (Alto Female `192.7 Hz`) | `en` (`20`) | `0.3301` / **`0.3291`** | `0.5716` / `0.1543` | `0.0611` / `0.1359` | **Worst EN WER outlier** — bright `~235 Hz` SF base forced to `192.7 Hz` alto. |
| `ascend_17` (Alto Female `192.7 Hz`) | `zh` (`10`) | `0.3177` / `0.0648` | `0.6945` / `0.0503` | `0.2909` / `0.0806` | ZH CER already within `1.45 pp` of F5-TTS; gap is speaker envelope closeness. |
| `ascend_2` (Bass Male `110.4 Hz`) | `en` (`20`) | **`0.3836`** / `0.1742` | **`0.4074`** / `0.1175` | `0.1365` / `0.0951` | M9 `0.3836` nearly matches `F5-TTS` `0.4074` on cross-lingual bass EN. |
| `ascend_2` (Bass Male `110.4 Hz`) | `zh` (`10`) | `0.4552` / `0.1321` | `0.6553` / `0.0811` | `0.1959` / `0.0584` | Bass register (`male_s16` at `141.9 Hz`) loses sub-glottal depth (`-0.20` sim). |
| `bdl` (Baritone/Tenor Male) | `en` (`10`) | `0.4117` / `0.0900` | `0.7308` / `0.0424` | `0.0427` / `0.0650` | Matches `male_s16` (`141.9 Hz`) pitch well; residual `~0.32` gap is spectral detail. |
| `bdl` (Baritone/Tenor Male) | `zh` (`10`) | `0.2771` / `0.1222` | `0.5348` / `0.0143` | `-0.0328` / `0.1165` | Cross-lingual EN->ZH spectral warping lifts CER (`0.1222` vs `0.0143`). |
| `rms` (Deep Bass Male) | `en` (`10`) | **`0.2276`** / `0.0367` | `0.7412` / `0.0000` | `0.1340` / `0.0083` | **`rms` collapse** (`0.2276` `xling`, `0.2227` PT): `male_s16` (`141.9 Hz`) too bright/high. |
| `rms` (Deep Bass Male) | `zh` (`10`) | **`0.1591`** / `0.1020` | `0.5872` / `0.0268` | `0.1285` / `0.1165` | Same register miss on EN->ZH (`0.1591`). |
| `sparkle` (Bright Female) | `en` (`10`) | `0.4239` / `0.1324` | `0.6847` / `0.0231` | `0.0071` / `0.0000` | Strongest M9 EN female target (`0.4239`); EN stress/rhythm gap hurts WER. |
| `sparkle` (Bright Female) | `zh` (`10`) | `0.5391` / `0.0853` | `0.7526` / `0.0143` | `0.4512` / `0.1165` | Strongest M9 speaker overall (`0.5391`) because SF matches bright female register. |

---

## 4. Engineering Verdict & Exact Bottleneck Diagnosis (Why M11–M13 Exist)

1. **PyBot's Pure-DSP Vocoder Has NO Speaker-Identity Ceiling Deficit (`PyBot C0 0.7224 > F5-TTS 0.6816`)**:
   - On `paired_timbre`, `pybot_c0` achieves `target_sim = 0.7224` and `switch_margin = 1.2880` (`rms = 0.7497`, `bdl = 0.6950`), **outperforming 4.29 GB neural diffusion `F5-TTS` (`0.6816` / `1.2191`)** while staying `0.0 MB` ML.
   - Therefore, PyBot's `0.2949 -> 0.7224` (`+0.4275` ECAPA) deficit is **100% in the text-to-control acoustic/prosodic/timbre predictor**, not in `TrueHarmEnv + larynx_v2` synthesis.
2. **Compute & Footprint Edge**:
   - `PyBot M9` runs at `0.1097` median RTF on CPU with `0.0 MB` ML weights and `0.0 MB` VRAM — **`6.0×` faster in RTF** than `F5-TTS` running on a Tesla T4 GPU (`0.6603` `med_rtf`, `2,478.72 MB` peak VRAM, `4,286.27 MB` disk footprint), and competitive in latency with non-cloning `Piper` (`0.0613` CPU RTF, `244.46 MB`).
3. **Three Concrete Bottlenecks Pinpointed by M10**:
   - **Bottleneck A — Register Mismatch (`M11` 4-Register Native ZH+EN Bases)**: M9's `rms` collapse (`0.2227` PT, `0.1591` ZH) and `ascend_17` EN WER outlier (`0.3291`) come directly from funneling deep bass (`~105 Hz`) into a `141.9 Hz` baritone base and alto female (`~193 Hz`) into a `~235 Hz` bright female base. **M11** splits ZH+EN into 4 register-matched native bases (`zhen_male_bass` ~108 Hz, `zhen_male_baritone` ~142 Hz, `zhen_female_alto` ~185 Hz, `zhen_female_bright` ~238 Hz) while leaving JA/KO frozen.
   - **Bottleneck B — Coarse/Mid Spectral Envelope & Donor Scale (`M12` 200+ Spk `PiecewiseTimbreExperts`)**: As proven in [c0-envelope-groups.md](file:///d:/ZaWu/PyBotTTS/PyBot-TTS/docs/c0-envelope-groups.md), `Mel-DCT[1..7]` + `[8..23]` account for `88.7%` of timbre fidelity, yet M8 used only `N=30` speakers with a single global ridge freezing `Mel[1..7]`. **M12** scales closed-form ridge regression to `200+` speakers with `K=24` articulatory local-linear experts unlocking joint clarity-guarded `Mel[1..7]` + `Mel[8..23]` prediction.
   - **Bottleneck C — Static vs Dynamic Prosody & Unvoiced Texture (`M13` Deep ZH+EN Imitation)**: `F5-TTS` maintains lower cross-lingual `en_wer` (`0.0870` vs `0.1808`) and captures phrasing/rhythm dynamics. **M13** adds 10-quantile log-F0 CDF transport, sonorant-vs-obstruent duration elasticity + EN `syllable_npvi` contrast, and F0/energy-conditioned `bap6` + `rd` glottal openness + unvoiced aspiration shaping under strict ZH tone / EN stress guardrails.

---

## 5. Step 5 Rematch: `PyBot M11–M13 (200+ Spk Cloud HQ Pack)` vs `PyBot M9` vs `F5-TTS` *(Placeholder)*

> [!IMPORTANT]
> **Pending Kaggle `M11+M12` Cloud Scaling Output (`hq_packs.zip`) & Step 5 Locked Evaluation**: Once the `200+` speaker 4-register ZH+EN pack (`zhen_male_{bass,baritone}`, `zhen_female_{alto,bright}`, `local_experts_zhen_200spk.npz`) is pulled from Kaggle and evaluated on the frozen `xling_120` + `paired_timbre` + `fixed_zh/en` + `sf_seam` suites with `deep_habit=True`, this section will record the locked M11–M13 rematch numbers alongside `PyBot M9`, `F5-TTS`, and `PyBot C0`.

| Metric (`xling_120` & `paired_timbre`) | `PyBot M9` | `PyBot M11–M13` (Pending) | `F5-TTS` (T4 FP16) | `PyBot C0` (Oracle) | Target Gap Closed |
|---|---:|---:|---:|---:|---:|
| `paired_timbre` `target_sim` | `0.2949` | *TBD* | `0.6816` | `0.7224` | *TBD* |
| `paired_timbre` `rms` `target_sim` | `0.2227` | *TBD* | `0.6744` | `0.7497` | *TBD* |
| `paired_timbre` `switch_margin` | `0.4438` | *TBD* | `1.2191` | `1.2880` | *TBD* |
| `xling_120` `spk_sim` (`zh` / `en`) | `0.3532` (`0.3496`/`0.3558`) | *TBD* | `0.6116` (`0.6449`/`0.5878`) | `0.6868`/`0.6410` (P0) | *TBD* |
| `xling_120` `zh_cer` / `en_wer` | `0.1013` / `0.1808` | *TBD* | `0.0373` / `0.0870` | `0.1111` / `0.0803` (P0) | *TBD* |
| CPU `med_rtf` / ML Weights (MB) | `0.1097` / `0.0` | *TBD* / `0.0` | `0.6603` (T4) / `4,286.27` | `0.2059` / `0.0` | `0.0 MB` ML invariant |
