# W80–W85b 的复核与复现

[研究结论](../../../docs/coda_study/README.md) · [共享发声层回归范围](../../../docs/coda_study/scope.md) · [声线验证与合并归档](../similarity_study/README.md)

在 PyBot-TTS 仓库目录运行，保持现有的 Windows、本地语料、编译扩展与建声音频。W79d 的阶段清单和依赖摘要是起点。此前的本地合成材料、旧试听和缓存不在增量包里。仅阅读结果或听音不需要合成环境。支线的生成过程不使用神经网络、真人残差、录音逐帧相位或录音回放。

```powershell
$python = "D:/Anaconda/python.exe"
$env:PYTHONPATH = "$PWD;$PWD/legacy;$(Split-Path -Parent $PWD)"
$env:PYTHONUTF8 = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$c = "tools.naturalness.coda_study"
& $python -B -m unittest "$c.test_factor"
```

## 检查当前已有材料

前十二个模块的 verify 主要核输入锁。report 进一步读取或复测已登记数据并与原结果比对。scenes 的 report 会按原版重做 27 个输出。separation、factor 和 listen85 用 verify 检查结果或试听材料。有些旧模块导入时会提示可选的 ONNX 预测不可用，本组没有启用那条路径。

```powershell
$cases = @("trail","families","transfer","gate","restore","upstream","schedule","randomness","condition","opening","listener","scenes")
foreach ($item in $cases) {
    & $python -B -m "$c.$item" report
    if ($LASTEXITCODE -ne 0) { throw $item }
}
foreach ($item in @("separation","factor","listen85")) {
    & $python -B -m "$c.$item" verify
    if ($LASTEXITCODE -ne 0) { throw $item }
}
```

## 从已就绪的 W79d 环境建立全新实验副本

在未写过这些实验的独立工作副本里先放齐同名方案、代码、先前资料与依赖，保留 W79d 与前序阶段，按下表顺序操作。不要覆盖已封存的结果。脚本以输入内容生成版本号，拒绝已有结果与本次计算不同。运行中断先用原配置和相同 run 命令继续。每个实验先 record 再 run，除最后的试听模块用 publish。上面 12 项后面依次是 separation、factor。只给支持 --workers 的模块传这个选项。

| 组 | 执行模块 | 主要核验 |
|---|---|---|
| W80 | trail、families、transfer | 字尾轨迹、异元音家庭、男声与不同语料迁移 |
| W81 | gate、restore、upstream、schedule | 弱段切断、上游恢复、是否随时长改变 |
| W82 | randomness、condition | 脉冲和气流交叉，以及重新生成时的约束 |
| W83 | opening、listener | ie/i 的频谱展开、127 与 128 回执和原听写 |
| W84 | scenes | 第一个字的字调和「别怕」的整体或韵母长度 |
| W85 | separation、factor、listen85 | 调域收缩位置、两项约束分解、148–151 合辑 |

```powershell
foreach ($item in ($cases + @("separation","factor"))) {
    & $python -B -m "$c.$item" record
    if ($LASTEXITCODE -ne 0) { throw $item }
    & $python -B -m "$c.$item" run
    if ($LASTEXITCODE -ne 0) { throw $item }
}
& $python -B -m "$c.listen85" publish
& $python -B -m "$c.listen85" verify
```

listener 第一次在组合标识读取处中止未产生结果。原代码和锁位于 [attempts](../../../docs/coda_study/attempts/listener.py.txt) 与 [初始锁](../../../docs/coda_study/listener-lock.json)，正式版本使用 [responses 登记](../../../docs/coda_study/responses-protocol.md)。不要在当前工作区上覆盖初版锁。锁中出现的旧代码散列仅在校验这一份失败记录时映射至留存副本。

首字的约束求解测试使用第二种实现。用 SciPy SLSQP 直接求解带总音高约束的一次差分不等式，比较含双侧有声边界、间隔、原有陡峭跳变、正负音区等条件下的解，另测不可行目标。测试通过只能证明数值干预符合约束。听写是否改善要另记。
