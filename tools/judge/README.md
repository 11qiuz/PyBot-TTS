# Offline Evaluation Judges (`tools/judge/`)

This directory contains **offline evaluation-only** tools (`ECAPA-TDNN` speaker similarity, `faster-whisper` ASR CER/WER, and pure-DSP cross-lingual seam metrics).

**Strict isolation invariant:**
- Nothing under `exp_20_pybot_larynx/`, `pybot_webui/`, or `english_voice.py` may import `tools/judge/` or any neural dependency (`torch`, `torchaudio`, `speechbrain`, `faster_whisper`, `ctranslate2`, `transformers`, `onnxruntime`, `tensorflow`).
- Evaluation packages (`torch`, `torchaudio`, `speechbrain`, `faster-whisper`, `soundfile`) live in the isolated directory `D:\ZaWu\PyBotTTS\.venvs\pybot-eval-site` outside the repository and are never on the runtime `PYTHONPATH`.
- Model caches live under `D:\ZaWu\PyBotTTS\.cache\` (`hf/`, `speechbrain/ecapa/`, `whisper/`).
- `seam_metrics.py` uses only `numpy` and `scipy` and can be imported by both environments.

## 如何运行（`judge_cli.py`）

在 `PyBot-TTS` 仓库根目录用 PowerShell 执行（仅裁判进程注入 `PYTHONPATH`，合成侧不加）：

```powershell
$env:PYTHONPATH = 'D:\ZaWu\PyBotTTS\.venvs\pybot-eval-site'
$env:PYTHONNOUSERSITE = '1'
$env:HF_HOME = 'D:\ZaWu\PyBotTTS\.cache\hf'
$env:HF_HUB_OFFLINE = '1'
D:\Anaconda\python.exe -B tools/judge/judge_cli.py `
  --manifest exp_20_pybot_larynx/samples/p0_baseline/manifest.json `
  --out exp_20_pybot_larynx/samples/p0_baseline/judge.json
```
