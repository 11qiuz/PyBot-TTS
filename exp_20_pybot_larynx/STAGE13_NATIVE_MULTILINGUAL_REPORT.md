# Stage 13 Native Multilingual Zero-Mapping Report

- **Artifact**: `knowledge_sf_native_stage13.npz` (`28.208 MB`, `ml_weights_mb=0.0`, `allow_pickle=False`)
- **Inventory**: `88284` native ZH tokens (`39` IPAs) + `48139` EN tokens (`+ 48139` studio EN->EN LJSpeech->SF_EN)
- **Static Telemetry**: `max_voiced_bap0=0.28`, `max_voiced_bap1=0.493`, `en_studio_ipa_shared_fallbacks=0`
- **Held-out 6 utterances (`com_SF_ce996..1001`)**: S13 Native Mel-CD median = **7.111 dB** (Stage 12 SF = 7.918 dB), HNR median = **15.337 dB** (Human = 14.962 dB)
- **Native EN Held-out 6 utterances (`en_stage10_heldout`)**: Mel-CD median = **7.831 dB**, `q8_24` = **10.692**, HNR = **14.463 dB**, F0 IQR = **3.986 st**
- **Showcase medians**: Mixed HNR=`15.208 dB`, Pure-EN HNR=`14.581 dB` (`q8_24=10.465`), Pure-ZH HNR=`14.838 dB`, RTF=`0.033`, All Sanity OK=`True`
- **DP lookup tier distribution**: `{'ctx_base': 0.0, 'ctx_p': 0.13, 'ctx_pn': 1.17, 'ctx_pns': 98.44, 'ctx_ps': 0.26, 'fallback': 0.0, 'ipa_shared': 0.0}`

| Utterance | Stage 12 SF Mel-CD (dB) | Stage 13 Native Mel-CD (dB) | Human HNR (dB) | Stage 13 HNR (dB) | RTF |
|---|---:|---:|---:|---:|---:|
| `com_SF_ce996` | 7.633 | 7.114 | 15.262 | 15.154 | 0.6196 |
| `com_SF_ce997` | 8.06 | 7.001 | 14.901 | 14.906 | 0.0344 |
| `com_SF_ce998` | 7.881 | 6.971 | 15.023 | 16.52 | 0.035 |
| `com_SF_ce999` | 7.898 | 7.107 | 15.724 | 16.903 | 0.034 |
| `com_SF_ce1000` | 7.964 | 7.373 | 10.607 | 14.61 | 0.0318 |
| `com_SF_ce1001` | 7.939 | 7.328 | 14.464 | 15.519 | 0.0356 |
