# 阶段四｜首轮草稿已被拒绝时，能省去多少计算

本阶段在 RTX 3070 Laptop 8 GB 上运行 Qwen3-0.6B BF16 草稿和同一份 Qwen3-8B-AWQ 目标模型。改动只作用于固定草稿长度的首轮。两模型读完提示词（prefill）后都已返回第一个贪心 token。若两者不同，直接提交 8B 的 token，省去该轮后续草拟、8B 整块验证和 KV 裁剪。开关为 `skip_known_rejection`，默认关闭。[实现](../src/bench_decode.py)

12 条新请求、每条 6 次交错测量中，三组的 216 次生成全部与独立 8B 的完整输出 ID 一致。新投机吞吐 **10.966 token/s**，旧投机 **10.176**，纯 8B **10.264**。新旧吞吐比为 **1.078×**。六轮配对估计的平均请求节省 162.30 ms，95% 区间为 **−0.34 至 324.94 ms**。首轮少做两次模型前向已被时间线证实，整体加速幅度仍受重复波动影响。[原始计时](../results/phase4/timings.jsonl) · [汇总](../results/phase4/summary.json)

## 从阶段三的原始输出核对分母

以完整输出 token ID 序列判定每次试验是否一致。阶段三的 333 条记录对应 333 个唯一试次，311 条一致，22 条分叉。下表为正式留出计时，其他 108 条开发、调参或独立 profiling 记录也已复核。每个独立提示词测 3 次。「全对输入」要求三次都与独立 8B greedy 相同。两列吞吐均使用同一提示词、同一重复中的一致配对，按总输出 token 除以总秒数计算。[完整 23 组方法统计](../results/phase4/audit/methods.csv) · [逐试次与原始行号](../results/phase4/audit/trials.csv)

| 停止条件 | 配置 | 全对输入 | 一致试次 | 完整 ID 一致率 | 分叉 | OOM | 配对 8B tok/s | 方法 tok/s | 相对 8B |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 固定 24 | 纯 8B | 9/9 | 27/27 | 100% | 0 | 0 | 9.488 | 9.488 | 1.000× |
| 固定 24 | BF16 K=1 | 7/9 | 21/27 | 77.8% | 6 | 0 | 9.661 | 10.231 | 1.059× |
| 固定 24 | BF16 K=2 | 7/9 | 21/27 | 77.8% | 6 | 0 | 9.661 | 10.082 | 1.044× |
| 固定 24 | BF16 K=4 | 9/9 | 27/27 | 100% | 0 | 0 | 9.488 | 8.702 | 0.917× |
| 固定 24 | BF16 K=8 | 9/9 | 27/27 | 100% | 0 | 0 | 9.488 | 6.893 | 0.726× |
| 固定 24 | BF16 自适应 | 9/9 | 27/27 | 100% | 0 | 0 | 9.488 | 9.457 | 0.997× |
| 固定 24 | GPTQ INT4 K=2 | 7/9 | 21/27 | 77.8% | 6 | 0 | 9.661 | 8.029 | 0.831× |
| 自然 EOS，上限 48 | 纯 8B | 3/3 | 9/9 | 100% | 0 | 0 | 12.586 | 12.586 | 1.000× |
| 同上 | BF16 K=2 | 3/3 | 9/9 | 100% | 0 | 0 | 12.586 | 15.134 | 1.202× |
| 同上 | BF16 自适应 | 3/3 | 9/9 | 100% | 0 | 0 | 12.586 | 14.289 | 1.135× |
| 同上 | GPTQ INT4 K=2 | 3/3 | 9/9 | 100% | 0 | 0 | 12.586 | 10.307 | 0.819× |

BF16 K=1、K=2 和 INT4 K=2 排除的是同两条问答，长度分别为 125 和 1020 个输入 token。它们在纯 8B 上平均 2.688 秒，其余七条平均 2.484 秒。只看所有配置共有的七条正确输入时，K=4、K=8、自适应的速比分别变为 0.980×、0.799×、1.004×。短问答和长问答同时被排除，且自适应的快慢结论在 1× 附近随样本集合变化。[分层与共同样本](../results/phase4/audit/holdout-strata.csv)

22 次分叉都能复核为同前缀的数值排序变化，18 次来自正式计时，4 次来自独立 profiling。以长问答第 18 个输出为例，相同的 1037-token 前缀上，单步前向选 42411（前二分差 0.015625），块验证选 105206（0.03125），完整前缀无缓存重算选 42411。分别用串行和投机生成的 KV 历史重放单步、整块，仅「投机历史＋整块」选了 105206。短问答第 2 个 token 已为 EOS，其分叉发生在强制继续生成的第 6 位。正式速度只计完整 ID 一致的配对。[逐次诊断](../results/phase4/audit/diagnostics.csv) · [原始长问答分数与缓存长度](../results/phase3/divergences/holdout-holdout-qa-1024-fixed-int4-k2-r1.json)

## 在真实请求上选热点

下表的相对速比均为纯 8B 总耗时除以旧投机总耗时。选点依据是阶段三同口径原始结果。阶段四另做三次无 profiler 交错复测，两列都包含 prefill；各请求的每次完整输出都与对应参考相同。[30 次独立墙钟](../results/phase4/discovery-wall.jsonl) · [阶段三各输入](../results/phase4/audit/holdout-strata.csv)

| 场景 | 阶段三输入 | 输出条件 | 阶段三速比 | 本阶段复测速比 |
| --- | --- | --- | ---: | ---: |
| 提速 | holdout-code-128 | 固定 24，K=2 | 1.263× | 1.128× |
| 持平附近 | holdout-qa-512 | 固定 24，K=2 | 1.009× | 0.986× |
| 减速 | holdout-code-512 | 固定 24，K=2 | 0.945× | 0.984× |
| 短问答 | holdout-qa-128 | 自然 EOS，实际 2，K=2 | 0.662× | 0.657× |
| 策略关闭投机 | holdout-code-512 | 固定 24，自适应 | 0.865× | 0.913× |

短问答规定「蝉鸣代表午后」，问本轮该选哪个时段。草稿的首 token 为「午」（34324），8B 的首 token 为「夜晚」（108036）。8B 在这道题上答错了；三种解码方式都输出 `[108036, 151645]`，第二个 ID 为 EOS。旧版仍让草稿提出第二个 token，8B 验证整块，再把两个 KV 裁回 125。新版保留两份长度 125 的 KV，直接提交 108036，在下一轮将这个已提交、尚未写入缓存的 token 补入两模型。该请求两模型的 forward 各从 3 次降至 2 次，计数含 prefill。[旧版逐轮记录](../results/phase4/timelines/old-slower.json) · [新版逐轮记录](../results/phase4/timelines/new-slower.json)

启用轻量 CUDA Events 独立测三次，旧版短问答首轮 draft＋verify 的中位数为 93.89 ms，占另一组无 profiler 旧版整请求均值 387.77 ms 的 24.2%。同样的首轮拒绝在较长代码请求中为 90.99 ms / 2466.26 ms，占 3.69%。新版两个样本的首轮均未调用 draft 或 verify forward。首 token 匹配、后续轮次以及自适应策略均走原逻辑。[旧 CUDA Events](../results/phase4/events-old.jsonl) · [新 CUDA Events](../results/phase4/events-new.jsonl)

新版 Events 第一次启动在导入脚本时遇到 WSL 文件读取错误 `Errno 61`。重新读取 E 盘源码后，同一入口完成 5 条请求各 3 次的采集，15 次均与参考一致。原日志保留了启动失败与重试结果。[启动与重试日志](../results/phase4/events-new.log)

![同一 125-token 短问答的旧、新 CPU 与 CUDA stream 时间线](../results/phase4/timelines/before-after.png)

图中 CPU 使用主线程墙钟，CUDA 使用当前 stream 的事件边界，包含主机派发空隙；commit 与其内部 rollback 有嵌套。两条带标记捕获只用于定位。原始 Chrome Trace 可在 Perfetto 打开。另用 PyTorch Kineto/CUPTI 采集实际算子和设备 kernel，旧版捕获首轮，新版捕获首个仍有 forward 的第 2 轮。[旧时间线](../results/phase4/timelines/old-slower.chrome.json) · [新时间线](../results/phase4/timelines/new-slower.chrome.json) · [旧 Kineto](../results/phase4/timelines/old-slower-ops.kineto.json.gz) · [新 Kineto](../results/phase4/timelines/new-slower-ops.kineto.json.gz) · [矢量图](../results/phase4/timelines/before-after.svg)

为比较相同轮次，另采新版第 1 轮。旧首轮记录到 4,131 次 GPU kernel、9 次 GPU memcpy、16,468 个 CPU 算子。新首轮仅提交已知 ID，这三项均为 0，记录中仍有 CUDA Events 等采集器调用。新版第 2 轮照常运行，记录到 4,131 次 kernel 和 9 次 GPU memcpy。[新版同首轮 Kineto](../results/phase4/timelines/new-slower-first-ops.kineto.json.gz) · [分类和算子归属](../results/phase4/profile-summary.json)

五条旧请求的 37 个投机验证块每块做一次整向量 `tolist()` 候选 ID 回读。草拟阶段有 66 次标量 ID 回读。在短问答旧首轮的 CUPTI 记录中，8 字节的草稿 ID、16 字节的验证 ID 各传一次，另有两次由 `aten::is_nonzero` 引起的 1 字节 D2H。实际 28 次 KV 裁剪中，1856 个张量与裁剪操作的组合全部保持相同底层存储，期间模型 forward 计数为 0。自适应代码样本在第 3 轮从 K=2 切至 0，余下 22 轮走纯目标路径。草稿 KV 随之释放，权重仍在 GPU，请求内没有重新启用或补算草稿前缀。基于这些观测，本次改动省去整个模型调用。[策略轨迹](../results/phase4/timelines/old-policy.json) · [分阶段取证](../results/phase4/profile-summary.json)

## 同机端到端对照

最终语料为 12 条新写的单轮请求，中文问答、Python 补全和结构化续写各 4 条，实际输入为 76–1092 token。这些提示词在选热点时没有运行模型。三组使用同一 8B 模板和 input IDs，batch=1，关闭 thinking，每步贪心取词，自然遇到 EOS 就停，最多生成 32 个新 token。每条各测 6 次，轮换三组的全部六种顺序，每轮打散输入次序。每个计时前单独预热同一输入至多 3 个输出，随后从空 KV 开始，计入 prefill 与 decode。墙钟前后各做一次 CUDA 同步，计时关闭 trace、profiler 和逐轮 CUDA Events。模型加载、设备切换和预热均在计时范围以外。[完整输入和提示词](../data/phase4/final-inputs.jsonl) · [设计与隔离](../data/phase4/inputs-notes.md) · [顺序和配置](../results/phase4/protocol.json)

目标始终使用本地同一版 AWQ 4-bit、组大小 128、AutoAWQ GEMM/Triton、FP16 计算，沿用阶段三的 AWQ split-K=1。投机两组的目标、BF16 草稿及两份 KV 均位于 `cuda:0`。按实际 tensor storage 计，目标参数和缓冲合计 6,098,479,360 字节，草稿合计 1,192,100,096 字节。在 125-token prefill 后，目标的 72 个 FP16 KV 张量占 18,432,000 字节，草稿的 56 个 BF16 KV 张量占 14,336,000 字节。交错计时的纯 8B 时段将草稿移至 CPU；另在从未加载草稿的全新进程取 8B 显存和 Hugging Face greedy 参考。WSL 记录能确认张量设备与 PyTorch 分配量，无法据此拆分 WDDM 专用显存与共享内存。[设备记录](../results/phase4/loads.jsonl) · [KV 快照](../results/phase4/timelines/old-slower.json) · [环境](../results/phase4/preflight.log)

21 项 CPU 边界测试通过，覆盖首位和中途拒绝、全接受、连续回滚、K=1/2/4/8、EOS、单个剩余位置、纯目标路径和自适应关闭。在阶段三的 18 个真实「提示词、K、停止规则」组合上，旧版重现了 18/18 个历史输出，新版与旧版 18/18 个输出完全相同，其中 15/18 个也与独立目标完全相同。其余三个是短问答固定长度 K=1、K=2 和长问答固定长度 K=2，均对应上文已定位的分叉。[边界测试记录](../results/phase4/tests.log) · [真实逐 ID 回归](../results/phase4/regression.json)

**盲测 12 条全部纳入。** 纯 8B 的计时沿用阶段三每次提交一个 token 的缓存解码路径，独立参考由 Transformers `generate` 产生。每条独立提示词六次重复均生成相同序列。按提示词计，7 条自然遇 EOS，5 条用完 32-token 配额。每组 72 次试验，共提交 1,650 个输出 token。峰值为 PyTorch allocated 的最大值，专门测纯 8B 的全新进程峰值为 **6163.3 MiB**。[独立目标参考](../results/phase4/oracle/) · [正式计时](../results/phase4/timings.jsonl)

| 配置 | 全对提示词 | 完整 ID 一致试次 | 分叉 / OOM | 总秒数 | 平均请求 ms | 输出 tok/s | 相对纯 8B | 计时峰值 MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 纯 8B-AWQ | 12/12 | 72/72（100%） | 0 / 0 | 160.759 | 2232.8 | 10.264 | 1.000× | 6161.5 |
| 旧投机，BF16 K=2 | 12/12 | 72/72（100%） | 0 / 0 | 162.150 | 2252.1 | 10.176 | 0.991× | 7300.0 |
| 新投机，BF16 K=2 | 12/12 | 72/72（100%） | 0 / 0 | 150.464 | 2089.8 | 10.966 | 1.068× | 7300.0 |

旧→新合并吞吐提高 7.77%，平均请求延迟降低 7.21%。六轮单独算的新/旧吞吐比分别为 1.103、1.125、1.166、1.061、0.949、1.068。纯 8B→新投机吞吐提高 6.84%，每请求平均节省 142.99 ms，95% 区间为 −70.98 至 356.96 ms。两个区间都包含零。区间用固定这 12 条提示词的六个整轮配对延迟差、t 分布 5 个自由度计算，反映同机重复波动。采样到的 GPU 温度为 48–62 °C、SM 时钟为 1560–1950 MHz。[逐轮差值和区间](../results/phase4/summary.json) · [运行状态](../results/phase4/loads.jsonl)

| 正确配对的子集 | 提示词 | 旧 tok/s | 新 tok/s | 新/旧 | 新/纯 8B |
| --- | ---: | ---: | ---: | ---: | ---: |
| 首 token 不同，触发提前拒绝 | 9 | 9.799 | 10.568 | 1.079× | 1.009× |
| 首 token 相同，走原路径 | 3 | 12.186 | 13.079 | 1.073× | 1.384× |
| 中文问答 | 4 | 10.553 | 10.717 | 1.016× | 0.970× |
| 代码补全 | 4 | 9.683 | 10.562 | 1.091× | 1.030× |
| 结构化续写 | 4 | 10.265 | 11.679 | 1.138× | 1.224× |

9 条触发请求各重复 6 次，新版合计省去 **54 次草稿前向和 54 次 8B 块验证**。全组草稿前向 1548→1494 次、8B 块验证 828→774 次，均不含 prefill。最终来源相同，均为 858 个接受的草稿 token、438 个纠正 token 和 354 个额外目标 token。实际提出数 1620→1566，接受率 52.96%→54.79%，分母少了 54 个本来会被丢弃的候选。三条未触发的提示词在两组执行相同的前向，却也测出 1.073× 的吞吐差，所以不能把整组墙钟差额全部归因于首轮。[逐提示词 CSV](../results/phase4/per-prompt.csv) · [每次实际提出长度](../results/phase4/timings.jsonl)

**退化案例。** 贴纸数量问答 `final-qa-sticker-sheets` 的 32 个输出 token 六次全部相同，也六次触发提前拒绝。旧版平均 1983.1 ms，新版 2271.0 ms，纯 8B 为 2513.3 ms。另一个结构化短请求 `final-structured-word-reveal` 平均 1630.8→1139.1 ms，纯 8B 只需 904.1 ms。这两例分别说明，少做前向的请求仍可能在本轮计时中退化，而投机实现自身提速后仍可能慢于纯目标。[逐条耗时与调用数](../results/phase4/per-prompt.csv)

对选热点的两个旧请求另外做了 36 次无 profiler 的三组交错测量，均与目标逐 ID 一致。这两个输入单列在正式盲测之外。短问答六轮都比旧投机快，平均少 116.23 ms，延迟下降 **24.48%**，但纯 8B 平均仍比新投机快 78.69 ms。较长代码的六轮中有四轮比旧投机快。[36 次墙钟原始记录](../results/phase4/paired-examples.jsonl) · [分轮差值](../results/phase4/summary.json)

| 代表请求 | 纯 8B ms | 旧投机 ms | 新投机 ms | 新/旧吞吐 | 比旧版节省 ms，配对 95% 区间 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 125-token 问答，自然输出 2 | 279.90 | 474.82 | 358.59 | 1.324× | 116.23 [88.21, 144.24] |
| 505-token 代码，固定输出 24 | 2599.13 | 2831.50 | 2542.36 | 1.114× | 289.15 [−100.27, 678.57] |

## 简历描述

在 RTX 3070 Laptop 8 GB 上优化 Qwen3-0.6B→8B-AWQ 贪心投机解码，12 条新请求的 72 次新旧配对输出逐 token 一致，累计省去 54 次草稿前向和 54 次目标块验证。[原始计时](../results/phase4/timings.jsonl)

## 复现

在 Ubuntu-24.04 中运行。入口加载项目的 E 盘环境并启用离线模式，使用 `/home/aiinfra/.venvs/inferlab-specdecode/bin/python`。本阶段复用已有模型和软件包，新增下载 0 字节。[环境定义](../scripts/env.sh) · [统一入口](../run.sh) · [状态](../STATE.json)

```bash
cd /mnt/e/AStudyforDoc/StudyItem/AIinfra/InferLab-SpecDecode
bash run.sh opt single --variant new --input-id holdout-qa-128 --k 2 --max-new-tokens 48
```

该命令实测返回「夜晚」，IDs 为 `[108036, 151645]`，首轮 `draft_calls=0`、`verify_calls=0`。将 `--variant` 换成 `old` 或 `target` 可在同一输入上运行其他两组。[入口实测日志](../results/phase4/single-example.log)

独立重测正式六轮时，使用同一个新目录名依次生成参考、运行三组计时、汇总。中途退出后再次执行同名的 `bench`，会续跑尚未完成的试次。

```bash
bash run.sh opt oracle --run-name replay-01
bash run.sh opt bench --run-name replay-01
bash run.sh opt report --run-name replay-01
```

原始数据复核和采集入口如下。正式计时结果在 `results/phase4/timings.jsonl`，命名复测在 `results/phase4/repeats/<目录名>/`。绘图只读取已保存的时间线，Windows 上可在项目根目录用已有 Matplotlib 的 Python 执行 `python -m scripts.phase4_plot`。[实验入口](../scripts/phase4.py) · [时间线采集](../scripts/phase4_trace.py) · [汇总计算](../scripts/phase4_report.py) · [绘图脚本](../scripts/phase4_plot.py)

```bash
bash run.sh opt audit
bash run.sh opt inputs
bash run.sh spec test
bash run.sh opt regress
bash run.sh opt discovery
bash run.sh opt events-old
bash run.sh opt events-new
bash run.sh opt trace-old
bash run.sh opt trace-new
bash run.sh opt paired-examples
source scripts/env.sh
"$SPECDECODE_PYTHON" -m scripts.phase4_profile_summary
bash run.sh opt report
```
