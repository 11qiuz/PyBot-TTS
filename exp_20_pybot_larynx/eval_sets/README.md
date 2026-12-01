# Frozen Evaluation Sets (`eval_sets/`)

Once frozen, manifests in this directory MUST NOT be altered without bumping the version name.

## `xling_v1.json`

- **SHA-256**: `512c483d8120a768fb10060cc3a569f5b829aa5602b4a9a11b7069cc42ecdcf8`
- **Targets**:
  - ASCEND bilingual speakers (×2): 30–60 s pure-`zh` enrollment, up to 10 held-out pure-`zh` + up to 20 held-out pure-`en` real ground-truth clips & transcripts.
  - `bdl`, `rms` (CMU-ARCTIC): first 12 clips enrolled (`en`), remaining 28 held-out, 10 sampled `en` + 10 fixed `zh` synthesis texts.
  - `sparkle` (HSR): 6 individual reference clips (excluding `sparkle_ref_preview.wav`), evaluated leave-one-out on real clips + 10 fixed `zh` & 10 fixed `en` synthesis texts.
  - `sf_seam`: 30 varied `zh+en` code-switch sentences + 20 held-out `sf_bilingual` reference clips (≥ 2.0 s).
