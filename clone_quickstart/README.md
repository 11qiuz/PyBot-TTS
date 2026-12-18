# 普通话克隆快速入口（W79d 试验版）

**这不是 GitHub 克隆后即可使用的发行版。** 这是独立的本机上传界面，启用前需补齐尚未随仓库发布的 W79d 运行资源。它不改原 WebUI 默认值，不预装角色音色，不调用云 API，也不会在缺文件时偷偷退回旧模型。W85b 是字调对照实验，不是另一版可上线的克隆器；本入口使用当前已评估的 W79d 直出路径。

## 已有运行资源时

1. 在仓库根目录用 Python 3.11 或更高版本安装依赖：`python -m pip install -r clone_quickstart/requirements.txt`。
2. 运行 `python -m clone_quickstart --check-assets` 查看缺失文件。
3. 运行 `python -m clone_quickstart`，默认打开 `http://127.0.0.1:8766/`。
4. 选择有权使用的参考 WAV（建议 10–30 秒、一人、少噪声、单声道 16-bit PCM、44.1 或 48 kHz），输入不超过 140 字的中文，点「生成语音」。试听后可下载 WAV。

只在本机监听。参考和生成用的临时文件会在该次合成结束后自动清理。不保存角色档案，默认不记录文本。仅接受完整 3–60 秒 PCM WAV，单文件最多 12 MiB；使用 Python 3.11 时请避免 WAVE_FORMAT_EXTENSIBLE 封装，不接受 MP3 或语音标签。不需要同文参考；建议参考录音中有连贯的普通话。

命令行也走同一后端：

```sh
python -m clone_quickstart --reference reference.wav --text "雨停了，我们出去走走吧。" --out new.wav
```

## Windows 便携包尚未发布

GitHub 自动提供的源码 ZIP 不是便携包。通过干净 Windows 上的离线实测，并确认运行资源可再分发后，才会在 [Releases](https://github.com/11qiuz/PyBot-TTS/releases) 单独提供成品；不预装角色音色。

## 独立发行版还缺哪些

最低预检会检查同级的 `pybot_singer` 源码（含根模块、声学引擎及 `performance`）、仓库内 `exp_20_pybot_larynx/samples/zh_nat_p9/trajectory/{bz,male}/` 下的 `units.npz` 和 `frames.npy`，以及同一轨迹目录的 `phrasing/train-v1.npz`。这些是跨句合成所需的通用依赖，不是要预装的角色音色。声学库与短语表必须来自匹配的版本；不支持用任意同名文件替代。不随本入口附带原始录音、已登记角色音色、盲听包或评分权重。

待发布资源包应只包含有权分发的运行依赖，提供 SHA-256 清单，并在干净安装上用用户自带参考实际生成一个 24 kHz WAV。预检成功只表示已找到已知文件，不能代替端到端测试。在这个验证完成之前，不把本入口称为开箱即用。
