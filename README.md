# PyBot-TTS (PyBot-Larynx)

**Zero-neural-weight (`0.0 MB` ML weights)**, pure physics + explicit deterministic acoustic rule engine for **24 kHz** speech synthesis in **Mandarin (`zh`)**, **English (`en`)**, **ZH+EN code-switching**, **expressive speech & inline vocalizations**, **zero-shot voice cloning**, and an **extensible unified IPA multilingual architecture** (Stage 13, ready for `ja`/`ko` language plugins).

> Read [docs/architecture-and-history.md](docs/architecture-and-history.md) for the full technical architecture and a concise retrospective of early phoneme-concatenation experiments (`v2`–`v19`).

---

## Key Capabilities

- **Zero ML / Zero Neural Weights**: All acoustic voicebanks are compressed deterministic NumPy archives (`allow_pickle=False`) paired with classical signal processing (513-bin TrueHarmEnv spectral envelopes + 6-band periodic/aperiodic `dynamic_coherent` glottal excitation).
- **Stage 13 Native Bilingual Engine (`exp_20_pybot_larynx/multilingual/`)** — *zero runtime cross-speaker projection*:
  - The current IPA bank contains 88,284 Mandarin tokens and 48,139 English tokens. The compressed bank occupies 28.21 MiB.
  - **What \"zero\" means here**: the runtime path performs `0` cross-speaker projections and never patches two banks together. The bank itself is prepared offline — all 48,139 English tokens are warped from LJSpeech into the SF voice at build time (`n_en_studio_warped_tokens = 48139` in [the bank summary](exp_20_pybot_larynx/multilingual/knowledge_sf_native_stage13_summary.json)). Earlier drafts called this \"zero-mapping\", which overstated it; the projection is baked in, not absent.
  - Synthesizes ZH, EN, and mid-clause code-switches in **one cross-lingual Viterbi DP pass** with **0 runtime cross-speaker projections** (`0.0%` cross-language fallback rate on studio EN) and **4 universal IPA articulatory rules** (`IPAGlottalAntiBuzzRule`, `IPANasalAntiresonanceRule`, `IPAObstruentCrispnessRule`, `IPACoarticulationAndSwitchRule`).
  - Supports **pluggable `LanguageFrontend` plugins** (`register_language_frontend`) for extending to new languages such as Japanese (`ja`) or Korean (`ko`) without modifying core acoustic selection or vocoder rules.
- **Zero-Shot Voice Cloning & Expressive Control (`exp_20_pybot_larynx/clone/`, `expressive/`)**:
  - Extract a target speaker's spectral envelope tilt, formant scaling (VTLN), coherent glottal phase, and pitch register from seconds of clean reference WAV audio.
  - Inline tags such as `[开心]`, `[激动]`, `[悲伤]`, `[耳语]`, `[笑]`, `[叹气]`, `[吸气]`, `[停顿 400ms]`, and `*focus*`.
- **Local WebUI Voice Studio** uses the Stage 7 Mandarin bank, Stage 10 English when available, and the Stage 14C V8 adapter for reference-voice cloning. The separately callable Stage 13 renderer has its own benchmarks. [Studio paired evaluation](docs/studio-clone-evaluation.md)

---

## Verified Stage 13 Metrics

The six SF recordings (`com_SF_ce996`–`ce1001`) measure bilingual accuracy. Showcase prompts measure speed and voice characteristics. [Stage 13 benchmark](exp_20_pybot_larynx/STAGE13_NATIVE_MULTILINGUAL_REPORT.md)

| Benchmark Metric | Stage 12 (Projected Pivot) | **Stage 13 (Native, 0 runtime projections)** |
|---|---:|---:|
| Held-out Mel-LSD median (dB, lower is better) | `7.918` | **`7.111`** |
| Held-out HNR median (dB, same-band harmonic/residual estimate) | — | **`15.337`** |
| Pure-EN / Mixed / Pure-ZH HNR median (dB) | — | **`14.581` / `15.208` / `14.838`** |
| Cross-speaker runtime projections | `1–2` | **`0`** (`1` optional single-exit clone) |
| Cross-language fallback hits on the `en_studio` prompt | — | **`0`** |
| Showcase synthesis speed (median CPU RTF) | — | **`0.033`** (~30x real-time) |

Reading notes:

- **Mel-LSD is the metric that carries the Stage 12 → 13 claim.** Held-out is `n = 6` utterances; per-utterance values are in the [Stage 13 report](exp_20_pybot_larynx/STAGE13_NATIVE_MULTILINGUAL_REPORT.md), prefer those over the median when judging variance.
- **HNR is not a naturalness score.** It measures harmonic-to-noise ratio inside the harmonic band, and a clean deterministic excitation scores high by construction — a wideband autocorrelation estimate of the same output lands far lower. Do not read `15.337` as \"more human than `14.962`\"; listen to the audio instead.

---

## Quick Start

### 1. Environment

Python **3.10+** with `numpy` and `scipy`:

```bash
pip install -r requirements.txt
```

*(Note: this repository tracks the prebuilt inference voicebanks so you can synthesize immediately after cloning without downloading or re-aligning raw corpora. A full clone is ~314 MB, because those banks live in git history — see [Tracked Voicebanks](#tracked-voicebanks--artifacts).)*

Run everything from the repository root: `legacy/` is resolved relative to it, so the package is not importable from an installed location yet.

### 2. Launch WebUI Studio

Windows:

```bat
run_webui.cmd
```

Cross-platform CLI:

```bash
python webui.py --host 127.0.0.1 --port 7860
```

### 3. Python API (Stage 13 native bilingual)

```python
from pathlib import Path

from exp_20_pybot_larynx import SR
from exp_20_pybot_larynx.multilingual import synthesize_multilingual_native
from exp_v14_fluent_zh_tts.eval_v14 import _write_pcm16_wav

wav, ctrl, meta = synthesize_multilingual_native(
    \"今天用 PyBot 测试 this smooth cross lingual speech，表现非常自然。\",
    seed=2026,
)
_write_pcm16_wav(Path(\"out_stage13.wav\"), wav, SR)
print(meta[\"n_phones_by_lang\"], meta[\"projections\"])  # {'zh': 33, 'en': 27} 0
```

`_write_pcm16_wav` takes a `Path`, not a `str`; passing a string used to fail with `AttributeError`. First call also pays the one-off bank load (~4 s).

---

## Verification Suites

Green on a fresh clone:

```bash
python -m unittest exp_20_pybot_larynx.tests.test_stage13_multilingual exp_20_pybot_larynx.tests.test_stage10_bilingual
python -m unittest pybot_webui.test_webui
```

`26` engine tests pass; `pybot_webui.test_webui` runs `12` with `3` skips. The skips are the voice-cloning legs, which need a real reference recording from BZNSYP that is *not* tracked in git (`legacy/exp_v8_data/corpus/zh/SSB0073/SSB00730001.wav`). Drop that clip in place to run them; nothing else is required.

These need assets that are deliberately gitignored, so they only run if you have built the corpora locally:

```bash
python -m exp_20_pybot_larynx.verify_stage10_bilingual   # needs crossling_data/en_stage10_heldout.pkl
```

CI runs the two green suites on every push (`.github/workflows/ci.yml`). The benchmark numbers in the table above are *not* reproduced by CI — they need the corpora.

---

## Repository Structure

```text
PyBot-TTS/
├── webui.py                 # WebUI CLI entrypoint
├── run_webui.cmd            # Windows one-click launcher
├── pybot_webui/             # Stdlib HTTP server, presets, text splitter & WebUI frontend
├── exp_20_pybot_larynx/     # Active PyBot-Larynx engine (vocoder, Stage 7/10/12/13, clone, expressive)
│   ├── multilingual/        # Stage 13 unified IPA (`zh+en`, `ja`/`ko` plugin-ready)
│   ├── crossling/           # Stage 10-12 EN & cross-lingual prosody / acoustics
│   ├── acoustics/, rules/, frontend/, larynx/, clone/, expressive/, tests/
├── legacy/                  # Archived v2-v15 shared DSP/G2P/index helpers imported on sys.path
└── docs/                    # Architecture overview & concatenation retrospect
```

---

## Tracked Voicebanks & Artifacts

- `exp_20_pybot_larynx/multilingual/knowledge_sf_native_stage13.npz` (`28.21 MiB`) — Stage 13 unified `zh+en` IPA voicebank
- `exp_20_pybot_larynx/acoustics/knowledge_stage7.npz` (`73.94 MB`) — Stage 7 Mandarin `BZNSYP` voicebank
- `exp_20_pybot_larynx/crossling/knowledge_en_stage10.npz` (`17.02 MB`) — Stage 10 English acoustic bank
- `exp_20_pybot_larynx/crossling/knowledge_en_sf_stage12.npz` (`7.72 MB`) — Stage 12 SF-pivoted English bank
- `legacy/exp_v15_bznsyp_tts/bznsyp_speaker_assets.pkl` (`9.34 MB`) — BZNSYP reference glottal & speaker assets

The largest bank (`knowledge_stage7.npz`, 74 MB) is committed as a plain blob, which is why a full clone is ~314 MB (`.git` alone is ~146 MB). Moving these to Git LFS or release assets is planned; until then, shallow-clone if you only want to read the code:

```bash
git clone --depth 1 https://github.com/11qiuz/PyBot-TTS.git
```

---

## Corpus & Licensing

- **Code**: MIT, see [LICENSE](LICENSE).
- **Voicebanks**: not covered by the MIT grant. They are *derived statistics* (spectral envelopes, aperiodicity, speaker profiles) extracted from third-party corpora, and they inherit those corpora's terms:
  - **BZNSYP / DataBaker** (`knowledge_stage7.npz`, `bznsyp_speaker_assets.pkl`, and the SF speaker profile used by Stage 12/13) — released for **non-commercial research use**. Commercial deployment requires a separate licence from the corpus provider.
  - **LJSpeech** (`knowledge_en_stage10.npz`, and the English half of the Stage 13 bank) — public domain.
  - **AISHELL-3** (referenced by some evaluation probes only; no bank is derived from it) — Apache-2.0, attribution kept in `docs/corpus-expansion.md`.
- **Generated audio**: governed by the terms of whichever bank produced it — i.e. research-only as long as a BZNSYP-derived bank is in the path.
- **No raw corpus audio and no reference recordings are redistributed here.** That is why a handful of clone tests skip on a clean clone.

If you need commercial use, replace the BZNSYP-derived banks with your own licensed recordings; the build scripts in `acoustics/`, `crossling/` and `multilingual/` are the entry points.
