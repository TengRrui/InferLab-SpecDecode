# InferLab-SpecDecode

在一张 **RTX 3070 Laptop 8 GB** 上，让 Qwen3-0.6B 先写几个候选 token，再让 Qwen3-8B-AWQ 一次验证这一小段。项目先验证大小模型能否同时驻留 GPU，再逐 token 对照独立 8B 的贪心输出，最后测量省下的目标模型调用能否抵消草拟开销。

前四阶段用 12 条新请求比较纯 8B、原投机实现和优化后的实现，每条每种配置各测 6 次。**216 次生成全部与独立 8B 的输出 ID 一致**。优化后的合并吞吐最高，整体延迟差的 95% 区间包含零。第五阶段把相同的 8B 接入常驻 HTTP/SSE 服务，并在同一张卡上比较在线调度和 AWQ-Marlin 后端。[投机实验](docs/phase4.md) · [8B 在线调度与后端实测](docs/phase5.md)

## 项目流程

| 阶段 | 做了什么 | 可核查的结果 |
| --- | --- | --- |
| 1 · 建立目标基准 | 在 Windows + WSL2 核实 E 盘挂载与缓存路径，复用已有 0.6B，按固定 revision 下载官方 4-bit AWQ 目标模型，验证分片和逐位置 logits。 | 8B 单模型在 GPU 完成中文生成，烟测的 PyTorch 峰值分配为 5835.02 MiB。[环境与基准](docs/storage.md) · [模型来源与文件清单](manifests/models.json) |
| 2 · 实现双模型解码 | 核对全部 151,669 项 token→ID 映射，统一使用 8B 模板。先跑 Transformers 的 `assistant_model`，再用自研循环对照纯 8B greedy。 | 在 120-token 输入上，两种投机实现的 32 个输出 ID 均与目标一致。逐轮保存候选、目标选择、纠正 token 和两份缓存长度。[验收报告](docs/phase2.md) · [真实轨迹](results/phase2/trace-long-cuda.json) |
| 3 · 比较成本 | 在中文问答、Python 补全、结构化续写上比较固定 K=1/2/4/8、自适应 K、BF16 与本机制备的 GPTQ INT4 草稿。自适应策略根据近期接受率和草拟、验证耗时选 K，收益不足时转为纯 8B。 | K 是每轮最多提出的草稿 token 数。固定输出共同通过的 7 条输入上，K=2 时 INT4 比 BF16 少用 620.49 MiB 峰值显存，吞吐从 10.08 降至 8.03 token/s。[实验 A/B/C](docs/phase3.md) |
| 4 · 定位并优化瓶颈 | 用 CPU/CUDA 时间线识别首轮无效前向，加入可开关的提前拒绝。在新提示词上用关闭 profiler 的同步墙钟交错复测。 | 9 条新提示词触发优化，六轮合计省去 54 次草稿前向和 54 次 8B 块验证。[优化前后对照](docs/phase4.md) · [逐请求结果](results/phase4/per-prompt.csv) |
| 5 · 常驻 8B 服务与量化后端 | 回放 1、2、4 客户端的长短请求，比较串行、整段交错及 256-token 分块。独立测量现有 AWQ 权重在 AutoAWQ 和 Marlin 上的首 token、后续每 token、显存以及完整输出。 | [同机对照与复现](docs/phase5.md) · [原始服务记录、后端试次与 GPU 时间线](results/phase5/) |

## 具体贡献

**1. 实现可追踪的贪心投机解码。** 长度为 L 的前缀，用零基位置 L−1 的 logits 验证第一个候选。循环接受最长连续匹配前缀，首个不匹配处提交 8B 的纠正 token，全通过时按 EOS 和配额决定是否追加一个目标 token。两模型分别维护 KV Cache，明确记录已提交但尚未写入缓存的 token。真实第 12 轮中，草稿提出「，最终」，8B 接受逗号并纠正为「匹配」，两份缓存由 141 裁到 140，「匹配」在下一轮写入。[解码循环](src/greedy_speculative.py) · [缓存适配](src/cached_qwen.py) · [受控测试](tests/)

**2. 把数值分叉和草稿量化纳入实测。** 对不一致的输出保留首个分叉位置，在相同前缀上比较逐 token 前向、块验证、完整前缀重算，并交换两种 KV 历史重放。阶段三 333 条记录中有 22 条分叉，集中在两条输入，均可复核为数值路径改变了前两名 token 的排序。草稿端另实现 GPTQ W4A16，以 40 段独立文本校准，将 28 层中的 196 个投影量化为 INT4，再以新进程离线重载。目标 8B 使用 Qwen 发布的 AWQ 权重。[分叉审计](results/phase4/audit/README.md) · [GPTQ 实现](src/gptq_w4a16.py) · [量化与重载记录](results/phase3/quantization-smoke.json)

**3. 在已有首轮结果时跳过整块计算。** 两模型读完提示词后，都已经给出第一个贪心 token。若两者不同，这一轮只能提交 8B 的首 token。开关 `skip_known_rejection` 直接提交它，等下一轮再补入两份缓存。固定 K=2 的短问答中，首轮草稿和验证前向各从 1 次降为 0 次，输出仍是同一组 ID。开关默认关闭，可用同一入口切换新旧实现。[优化代码](src/bench_decode.py) · [同轮 CUDA 采样](results/phase4/profile-summary.md)

![同一短问答开启优化前后的 CPU 与 CUDA 时间线](results/phase4/timelines/before-after.png)

## 纯 8B 在线结果

**4 个客户端共用一份常驻模型。** 一条 128-token 请求正在输出时，另三条 1536-token 输入到达。在 Marlin 上，256-token 分块将观察请求的最长停顿从整段交错的 **2.599 秒降到 0.529 秒**。按首 token ≤4 秒、每个 token 间隔 ≤0.8 秒计，达标请求由 **3/12 增至 12/12**。串行同样有 12/12 达标，首 token P95 为 3.760 秒，分块为 3.003 秒。两种后端的正式在线测量共 126 条请求，全部匹配独立 HF greedy。[在线报告](docs/phase5.md#在线服务结果)

**相同权重切换量化投影内核。** 6 个离线提示词各重复 3 次。在 15 对完整 16-token 输出相同的试次上，AutoAWQ 为 **6.048 tok/s**，Marlin 为 **10.890 tok/s（1.80×）**。另三次固定长度试次存在分叉，其中一次出现在代码生成的 EOS 之前。服务默认保留 AutoAWQ，Marlin 可通过 `--backend marlin` 启用。[逐试次结果](results/phase5/backend/comparison-marlin.json) · [诊断和复现](docs/phase5.md)

![四客户端的同机调度与后端对照](results/phase5/serving-4clients.png)

## 投机解码端到端结果

两种投机配置均使用同一张 GPU 上的 BF16 草稿和 4-bit AWQ 目标模型。batch=1，固定 K=2，关闭 thinking，按自然 EOS 停止，最多生成 32 个新 token。三组在相同输入上轮换全部六种顺序。每组最终提交 1,650 个 token，吞吐按总输出数除以包含 prefill 的总时间计算。

| 配置 | 平均请求延迟 | 输出吞吐 | 完整 ID 一致 |
| --- | ---: | ---: | ---: |
| 纯 8B-AWQ | 2232.8 ms | 10.264 token/s | 72/72 |
| 原投机实现 | 2252.1 ms | 10.176 token/s | 72/72 |
| 首轮提前拒绝 | 2089.8 ms | 10.966 token/s | 72/72 |

新版对旧版和纯 8B 的合并吞吐分别提高 **7.77%** 和 **6.84%**。按六轮配对，平均每请求分别节省 162.30 ms（95% 区间 −0.34 至 324.94 ms）和 142.99 ms（−70.98 至 356.96 ms）。另行复测的 125-token 短问答中，旧版平均 474.82 ms，新版 358.59 ms，六轮均有改善，同一输入用纯 8B 为 279.90 ms。贴纸问答则出现退化，新版均值 2271.0 ms，高于旧版 1983.1 ms。[原始 JSONL](results/phase4/timings.jsonl) · [代表请求对照](results/phase4/paired-examples.jsonl) · [测量汇总](results/phase4/summary.json)

## 从仓库复核与复现

**只用 Python 标准库即可复核已发布的结论。** 在仓库根目录执行下列命令，可从原始输出和计时重新生成正确性审计、端到端汇总与逐提示词 CSV。

```bash
python scripts/phase4_audit.py
python scripts/phase4_report.py
```

**重跑 GPU 实验**使用 Ubuntu 24.04 的 WSL2、Python 3.12、PyTorch 2.8.0+cu128、Transformers 4.51.3、AutoAWQ 0.2.9。原实验将工作目录放在 Windows E 盘，`scripts/env.sh` 会验证实际挂载，设置缓存、独立 Python 环境和草稿路径。目标权重按清单中的固定版本获取，草稿默认复用 `/home/aiinfra/AIInfra/models/Qwen3-0.6B`。在其他机器复现时，先按相同版本准备独立环境及完整草稿，并在该脚本中对齐本机路径。[环境定义](scripts/env.sh) · [实测依赖](results/phase3/environment.json) · [两份权重的固定版本](manifests/models.json)

```bash
# 在 E 盘上的仓库根目录，从 WSL Bash 运行
bash run.sh preflight
bash run.sh download --config-only
bash run.sh download
bash run.sh spec test
bash run.sh opt single --variant new --input-id holdout-qa-128 --k 2 --max-new-tokens 48
```

将 `--variant` 换为 `old` 或 `target` 即可重放同一输入的另外两组。新一轮盲测可使用独立的结果目录名，依次执行 `bash run.sh opt oracle --run-name replay-01`、`bash run.sh opt bench --run-name replay-01` 和 `bash run.sh opt report --run-name replay-01`。仓库收录了源码、模型配置、实验语料和测量记录。模型权重可从清单指定的来源获取。[统一入口](run.sh) · [实验状态](STATE.json)
