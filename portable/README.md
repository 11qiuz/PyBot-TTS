# Windows x64 离线试读

[下载 ZIP](https://github.com/11qiuz/PyBot-TTS/releases/download/v2026.12.18/PyBot-TTS-P8-Windows-x64.zip) · [下载 SHA-256](https://github.com/11qiuz/PyBot-TTS/releases/download/v2026.12.18/PyBot-TTS-P8-Windows-x64.zip.sha256) · [完整使用说明](quickstart.txt)

把整个 ZIP 解压到一个可写的短路径，双击 `Start.cmd`，在本机网页点击「合成语音」。浏览器未自动打开时，复制启动窗口的本机地址。保留启动窗口，结束时按 Ctrl+C。无需另装 Python、显卡环境或模型。

- 选择标准男声或女声直接读。选择「我的参考声线」可使用自己有权使用的 1–30 秒 WAV 建声，建议录音清晰、无配乐。音频只在本机处理。
- 中文克隆走 P8，混读克隆用跨语种桥接，纯英语克隆沿用已有英语转换。默认语言按文字判断。这份包只支持中文、英文和中英混读。原有完整 WebUI 继续从[仓库首页](../README.md)启动。
- 保持停顿为空可保留原读法。设定 5–2000 毫秒时按标点分段，段间插入指定时长的静音。该操作会改变分句读法。显式停顿步长为 5 毫秒。单次不超过 240 字符。
- 结果保存在包内 `output`，包含 24 kHz、24 位 WAV 和同名 JSON。JSON 记录文本、种子、选择的声线、路由、停顿和 WAV 校验值。建声录音不写入输出文件夹。录音参数仅在进程中缓存，复现克隆需保留原参考。
- 本包提供通用合成路径。实验工具和独立研究材料不随发行包分发。

## 本机验证

在下载目录的 PowerShell 中核对输出与发行页附件的 SHA-256，然后解压。

```powershell
Get-FileHash .\PyBot-TTS-P8-Windows-x64.zip -Algorithm SHA256
Get-Content .\PyBot-TTS-P8-Windows-x64.zip.sha256
Expand-Archive .\PyBot-TTS-P8-Windows-x64.zip -DestinationPath .\trial
Set-Location .\trial\PyBot-TTS-P8
.\Start.cmd --text "先别关灯，我还有一句话。" --voice female --seed 14401
.\Start.cmd --text "先别关灯，我还有一句话。" --voice male --gap-ms 300
```

同一运行包与机器上，保持输入条件相同应得到相同的 WAV 哈希。不同数值库与处理器的舍入可能造成差异。文件名带时间和随机后缀，避免重复合成覆盖旧结果，文件名不参与合成。

## 从干净检出构建

使用 Windows x64、CPython 3.13 和 pip。在仓库根目录运行下列命令。只有准备构建材料需要联网。构建器使用明确的[文件清单](runtime-files.txt)，不会复制本机 WebUI 中的用户配置和试听档案。

```powershell
$work = Join-Path $env:TEMP ("PyBot-build-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path $work
Invoke-WebRequest "https://www.python.org/ftp/python/3.13.9/python-3.13.9-embed-amd64.zip" -OutFile "$work\embed.zip"
py -3.13 -m pip download --require-hashes --only-binary=:all: -r portable/requirements.lock -d "$work\wheels"
py -3.13 -B portable/build.py --embed "$work\embed.zip" --wheels "$work\wheels" --out "$work\release"
```

[构建器](build.py)校验官方嵌入运行库和[十个固定依赖](requirements.lock)的 SHA-256。输出到新目录，包括 ZIP、整包校验文件与内置逐文件校验表。发布只需上传 ZIP 和同名 `.sha256`。不要把本机的运行目录重新压缩发布。
