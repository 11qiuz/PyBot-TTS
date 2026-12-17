# W42b–W52d 的本地实验和复核

[研究说明](../../../docs/harmonic_study/README.md) · [试听索引](../../../docs/harmonic_study/listening.md) · [上期工具](../register_study/README.md)

## 只核验压缩包

同目录下的 `verify_bundle.py` 只用 Python 标准库。使用可信脚本副本读取 ZIP，无需解压或运行包内程序。校验外部 SHA-256、内部逐项摘要、W42a 的整包和逐项内容、23 个实验锁、输出表、数值模型以及每段试听的格式、次序、间隔与音频指纹。缓存本体只留在原机，离线检查只能验证它们与清单的关联。

```powershell
$zip = "../Downloads/PyBotTTS-Welt-Harmonics/PyBotTTS-Welt-W52d.zip"
Get-FileHash -Algorithm SHA256 -LiteralPath $zip
python -B tools/naturalness/harmonic_study/verify_bundle.py $zip
```

无同名 .sha256 时，可加 `--sha256` 和另行保存的 64 位摘要。核验后在空目录查看资料。跨阶段文档依赖的旧目录见包内恢复说明。只需试听时直接取 Downloads 的本期子目录。

## 在原工作区从文字生成

以下在 PyBot-TTS 项目根目录使用 PowerShell 7 和原有环境。研究代码依赖本机 R5.2 计划器、底座、W 系列数值模型和 pybot_singer。归档没有内置整套依赖和授权语料。当前普通话合成不需要 ONNX。禁止模块的加载检查仍有效。

```powershell
$repo = (Get-Location).Path
$root = Split-Path -Parent $repo
$env:PYTHONPATH = "$repo;$repo/legacy;$root"
$env:PYTHONUTF8 = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:NUMEXPR_NUM_THREADS = "1"
$env:BLIS_NUM_THREADS = "1"
$env:VECLIB_MAXIMUM_THREADS = "1"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$python = "D:/Anaconda/python.exe"
$study = "tools.naturalness.harmonic_study"
& $python -B -m "$study.say" "你听，雨已经停了。再过一会儿，我们就能看见星星了。" --style moving --seed 6391
```

可指定 `--out` 写入新的 .wav 路径。已存在不同内容时保留原文件。默认写到独立的 renders 子目录。支持普通话句子，受原计划器的发音与文本覆盖限制。可从 Python 调用 `say.generate(text, seed, style)` 复用初始化。返回 24 kHz 单声道浮点样本。

| style | 用途 |
|---|---|
| plan | 原 W28 文字参照 |
| moving | 仅 W51 动态音色。本工具缺省读法，和正式产品默认值独立 |
| heal | 动态加固定校正。会有低频过量的风险 |
| diction | W49b 的分频带、分段力度和温和 t 送气 |
| broad | 在 diction 的朗读段加 14% 分配给韵母和重读，不增加段间停顿 |

## 本机回归

```powershell
& $python -B -m unittest discover -s tools/naturalness/harmonic_study -t . -p "test_*.py"
& $python -B -u -m "$study.recheck" all
& $python -B -m "$study.archive" --check
```

`recheck reports` 复核全部冻结输入和缓存结果，从逐句记录重新汇总，并重新拟合验证数值系数。它不会从头重新合成每个研究条件。`recheck audio` 检查已有的 23 份比较音频，`recheck render` 逐份再生成，另核对句尾“吗”和独立的新句。`all` 顺序执行以上复核。归档检查会逐项比对工作区和 ZIP。原始研究顺序见 [recheck.py](recheck.py) 的 ORDER。

已有冻结锁的阶段不重新登记。需要从空缓存复算时，每个普通实验按原顺序执行 `run --workers 4`，拟合阶段用 `fit`，先决输入包括 [上期缓存](../register_study/README.md)。所有已登记文件都按摘要和所用版本校验，冲突时停止。diction 的初次批次遇到增益上限，只用 `verify`，由 oratory 在新锁内从头复跑。不得将未完记录并入后续表。归档的缓存清单只对应当日快照。

`stage-w52d.json` 保存各实验、工具、数值系数和试听的指纹。`local-cache.sha256` 包括本阶段已有逐句缓存和用到的上期输入。复现依赖本机文件，数值库或行尾转换变化可能影响逐字节一致性。全部正式输入均使用项目已有开放材料或新文字，不使用封存测试集。
