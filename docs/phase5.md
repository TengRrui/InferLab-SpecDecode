# 阶段五 · 8B 在线调度与量化后端

同一台 RTX 3070 Laptop（8 GB，SM 8.6）运行纯 Qwen3-8B-AWQ。HTTP 实验观察长提示进入系统时已在输出的请求会停顿多久。独立后端实验把预填充和逐 token 生成拆开，并比较不同数值路径的完整输出。两组都使用同一份本地权重、FP16 激活、SDPA 和逐请求 DynamicCache。[模型清单](../manifests/models.json) · [实现与来源](../third_party/README.md)

## 实现

| 部位 | 这次改动 |
| --- | --- |
| 常驻服务 | 在回环地址提供提交、SSE 逐 token 返回、查询、取消和健康检查。一个 GPU Worker 持有一份目标权重，在步与步之间接受新请求、处理期限和释放 KV。每个 GPU forward 服务一条序列。 |
| 调度 | `serial` 按到达顺序将请求运行到结束。交错策略轮流执行活跃请求的一步，每步为一个 decode token 或一段 prefill。整段组最多处理 1536 个输入 token，分块组每步最多处理 256 个。 |
| 显存准入 | 每个请求预留「提示长度＋最大输出数−1」个逻辑 KV 位置。最后一个输出在下一次前向时才会写入缓存。容量不足时，仍可能容纳的请求继续等待，单个请求超过预算时返回明确的终态。主实验预算为 8192 个位置，目标 KV 为 144 KiB/位置。 |
| 目标模型后端 | `autoawq` 沿用阶段四的 Triton GEMM、split-K=1。`marlin` 在模型加载后逐层重排现有的 252 个 INT4 投影，交给 vLLM 0.10.2 的原生算子。Python 调度、注意力、tokenizer、输出层和磁盘权重沿用原路径。`prefill-dequant` 单独考察把显式解量化后矩阵乘法的启用阈值从 1024 行降至 64 行，逐 token 路径沿用 AutoAWQ。 |

[在线 Worker](../src/online8.py) · [HTTP/SSE 接口](../scripts/serve8.py) · [量化层适配](../src/phase5_backend.py)

## 工作负载与计时

在线实验复用旧 InferLab 的四条实际输入 ID 和到达规则。观察请求为 128 个输入 token，客户端收到它的第 2 个 token 后，后续三个 1536-token 请求分别在 0、30、30 ms 的目标偏移处提交。1 个客户端只运行观察请求，2 个客户端加入第一条长请求，4 个客户端加入全部三条。本实验把观察/长请求的输出配额从原来的 128/64 缩至 16/8，固定长度 greedy 允许 EOS 作为普通输出继续生成。每种并发与调度组合各做 3 次，交错次序，参考生成与预热另记。这里的并发数指同时参与回放的客户端数。[原始输入](../data/phase5/online-trace.json) · [回放实现](../scripts/online_bench.py) · [独立 HF greedy 输出](../results/phase5/online-oracle.json)

首 token 延迟（TTFT）从客户端发起 POST 算到收到第一条 SSE token 事件，包含排队。观察请求最长停顿取相邻 token 事件到达客户端的最大间隔。在请求发出前选定的示例 SLO 为首 token ≤4 秒，且该请求每个相邻 token 间隔 ≤0.8 秒。Goodput 的分子只计完整输出同时匹配串行服务与独立 HF 参考、并满足两个时延条件的请求，分母为各回放从首个请求发起到末个请求收齐的总秒数。小样本 P95 仅描述这组回放。[预设口径](../results/phase5/online/plan.json)

后端实验取阶段三留出集的六条问答与代码输入，长度为 125、128、505、507、1007、1020，每条固定提交 16 个输出 token。按每轮 A/B/C、B/C/A、C/A/B 的顺序在新进程加载 AutoAWQ、Marlin、提前解量化三组，每个进程预热全部六种实际形状。TTFT 从主机输入 ID 开始计到能读到第一个输出 ID，TPOT 为随后 15 个输出的总时间除以 15。端到端用同步的墙钟，加载、重排、预热和 profiler 单独记录。固定长度的首个分叉和自然 EOS 在报告中分别统计。[测量实现](../scripts/backend_bench.py)

## 在线服务结果

两后端各完成 63 次正式 HTTP 请求、720 个输出 token。126 次完整输出均与独立 HF greedy 相同，两个回放都没有 OOM 或失败。下表同一格按 **AutoAWQ / Marlin** 排列。峰值显存来自每组回放前重置的 CUDA allocator 计数，取三次测量中的最大 allocated。服务在整场实验中常驻，队列清空后读取计数。

| 客户端 | 调度 | 客户端 TTFT P95（s） | 观察请求最大停顿（s） | 达标请求 | 达标请求/s | 峰值 MiB |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 串行 | 0.157 / 0.079 | 0.077 / 0.079 | 3 / 3（各 3 条） | 0.898 / 1.382 | 5859.0 / 5857.3 |
| 1 | 整段交错 | 0.157 / 0.078 | 0.091 / 0.082 | 3 / 3 | 0.892 / 1.204 | 5859.0 / 5857.3 |
| 1 | 分块交错 | 0.158 / 0.076 | 0.081 / 0.102 | 3 / 3 | 0.910 / 1.284 | 5859.0 / 5857.3 |
| 2 | 串行 | 1.881 / 1.504 | 0.111 / 0.085 | 6 / 6（各 6 条） | 0.821 / 1.050 | 6261.8 / 6198.0 |
| 2 | 整段交错 | 0.899 / 0.883 | 0.895 / 0.862 | 3 / 3 | 0.414 / 0.546 | 6280.0 / 6216.3 |
| 2 | 分块交错 | 2.185 / 1.185 | 0.382 / 0.220 | 6 / 6 | 0.594 / 0.980 | 6112.4 / 6113.1 |
| 4 | 串行 | 4.288 / 3.760 | 0.086 / 0.076 | 9 / 12（各 12 条） | 0.603 / 0.967 | 6261.8 / 6198.0 |
| 4 | 整段交错 | 2.453 / 2.539 | 2.499 / 2.599 | 3 / 3 | 0.203 / 0.236 | 6713.0 / 6648.3 |
| 4 | 分块交错 | 5.697 / 3.003 | 0.985 / 0.529 | 0 / 12 | 0 / 0.891 | 6565.9 / 6590.1 |

Marlin 的四客户端回放中，分块让正在生成的观察请求最长停顿由整段交错的 **2.599 秒降至 0.529 秒**，12 条中达到示例 SLO 的请求由 3 条增为 12 条。整段交错的首 token P95 仍更短。串行也有 12 条达标，每秒达标请求从分块的 0.891 增至 0.967，但首 token P95 从 3.003 秒增至 3.760 秒。两种选择分别适合希望长请求早些出首 token，或优先让当前请求尽快完成的场景。[Marlin 请求级数据](../results/phase5/online-marlin/per-request.csv) · [AutoAWQ 请求级数据](../results/phase5/online-autoawq/per-request.csv)

![四客户端下的首 token、最长停顿与达标吞吐](../results/phase5/serving-4clients.png)

AutoAWQ 的 1536-token 整段前向已达其提前解量化后矩阵乘法阈值。拆成六段 256-token 前向会改走较短形状的 Triton 投影。实测四客户端分块后虽然缩短单次停顿，仍有 **0/12** 达标。第一次独立回放也得到 0/12，整段/分块的最大停顿分别为 2.830/1.279 秒。它保留为一次完整复测，表中使用之后补充实际 allocator 峰值的两场运行。跨后端分别加载常驻进程，后端间的绝对时间也包含不同运行时段的波动。[首次回放](../results/phase5/online/summary.json) · [AutoAWQ 各轮服务与客户端时间](../results/phase5/online-autoawq/cases.jsonl) · [Marlin 各组合统计](../results/phase5/online-marlin/summary.json) · [作图程序](../scripts/plot_phase5.py)

取消、超时和正常结束另外走真实 HTTP 路径验证。客户端在第 2 个 token 到达时取消请求，短期限请求返回 timeout，随后提交的请求完整匹配独立参考，自然停止样本生成两个 token 后在 EOS 结束。将 KV 预算调到 1536 时，一条至少需要 1543 个位置的长请求收到 `capacity_rejected`，整轮结束时逻辑预留归零。WSL 能确认 CUDA 张量放置和 PyTorch 的分配量，Windows 专用与共享显存的拆分未能从这些计数取得。[AutoAWQ 请求事件](../results/phase5/online-autoawq/lifecycle.json) · [Marlin 容量、取消与恢复](../results/phase5/online-limits/lifecycle.json)

## 纯 8B 的预填充与解码

表中每行有 6 条独立输入、3 次重复、288 个固定长度输出 token。吞吐按总输出数除以含预填充的总墙钟，显存取各次请求中最大的 PyTorch allocated。

| 量化投影路径 | 平均 TTFT（ms） | 后续 TPOT（ms/token） | 平均请求（ms） | 合并输出 tok/s | 峰值 MiB | 完整 16-ID 匹配 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AutoAWQ，split-K=1 | 1173.78 | 85.89 | 2462.20 | 6.498 | 6074.95 | 18/18 |
| AWQ-Marlin | 566.84 | 53.64 | 1371.47 | 11.666 | 6072.83 | 15/18 |
| AutoAWQ，提前解量化 | 727.61 | 100.07 | 2228.65 | 7.179 | 6146.64 | 15/18 |

严格限定为 15 对完整输出相同的请求，AutoAWQ 和 Marlin 分别为 **6.048 和 10.890 tok/s**，吞吐比 **1.80×**。三轮全部输入上的端到端速比分别为 1.982×、1.735×、1.738×。提前解量化的三轮速比为 0.851×、1.332×、1.155×，第一轮出现退化。它保留相同的单 token 内核。这些结果适用于本机、固定的六条输入与输出配额。[原始 54 次生成](../results/phase5/backend/rounds/) · [Marlin 配对统计](../results/phase5/backend/comparison-marlin.json) · [提前解量化对照](../results/phase5/backend/comparison-prefill-dequant.json)

在单独的 Kineto 采样中，对 1020-token 输入预填充、再解码一个 token。AutoAWQ 的 252 个量化投影归属的 GPU kernel 耗时分别占全部 kernel 累计时间的 **91.54%** 和 **77.33%**，Marlin 对应为 **83.65%** 和 **40.33%**。性能表采用关闭 profiler 的墙钟。[AutoAWQ 算子统计](../results/phase5/backend/profiles/autoawq.json) · [Marlin 算子统计与原始时间线](../results/phase5/backend/profiles/)

## 输出分叉的边界

在线四条输入全对。独立离线实验的 18 对 Marlin 试次中，15 对完整的 16 个 ID 相同，17 对在第一个自然 EOS 或第 16 个位置前相同。只有 3 对在配额内真的遇到 EOS，其余 15 对只验证到第 16 个位置。发现的三次分叉如下。

| 原始运行 | 首个分叉 | 用同一前缀重放 |
| --- | --- | --- |
| 第 1、2 轮的 125-token 中文问答 | 两边先输出同一个答案 ID 和 EOS `[108036, 151645]`，强制续写到第 6 位时，AutoAWQ 选 100345，Marlin 选 115199。 | AutoAWQ 的单步前向出现前两名同分 37.8125。分别用新 KV 自由生成和强制相同前缀重放各 12 次，AutoAWQ 每次选 100345。Marlin 在两种重放中都是 9 次选 115199、3 次选 100345。 |
| 第 3 轮的 128-token 代码补全 | 第 9 位发生在 EOS 之前。AutoAWQ 选 1447（冒号加两个换行），Marlin 选 323（空格加 `and`），后面的代码随之变化。 | 复现第 3 轮预热与请求次序，再分别做 12 次自由生成和 12 次同前缀单步。两后端在这些重放中均选 1447。原始试次保留为一次影响输出且未稳定复现的分叉。 |

两处均保存了相同完整前缀重算、单步缓存的候选分数和正式输出。完整模型重放前后的两个同步采样中，252 层的工作区锁值均已归零。[逐前缀 logits](../results/phase5/backend/logits-marlin.json) · [AutoAWQ 重放](../results/phase5/backend/boundary-replay-autoawq.json) · [Marlin 重放](../results/phase5/backend/boundary-replay-marlin.json)

另取第 1 层 K 投影，按真实加载器的行为将磁盘 BF16 scales 转为 FP16，独立还原 Marlin 的 4,194,304 个 4-bit 权重、32,768 个 scale 和 32,768 个 zero-point，逐项均匹配。对同一份 GPU 输入进行 12 次调用，Marlin 在 128 行输入形状下有 **39,754 / 131,072** 个输出元素出现变化，最大的跨次绝对差为 **0.4921875**。Marlin 的单行输入，以及 AutoAWQ 的两个形状，在这项重复试验中均逐元素稳定。这把运行波动缩小到单个真实投影的一个输入形状。具体 CUDA 成因及其与代码样本那次分叉的因果关系仍未确定。默认后端保留 AutoAWQ。[独立单层乘法与逐元素重复检查](../results/phase5/backend/layer-check-model.layers.0.self_attn.k_proj-repeats12.json)

## 复现

在 WSL 的项目根目录执行。服务使用 Python 标准库 HTTP，实测客户端使用 httpx 0.28.1。可选的 `marlin-init` 将与本项目 Torch 2.8.0+cu128 匹配的 vLLM 0.10.2 Linux wheel 下载至 E 盘项目缓存，仅提取其中的原生算子。已下载的 wheel 可以通过 `--wheel 路径` 离线准备。已有 8B 权重直接从本地加载。[环境](../scripts/env.sh) · [准备脚本](../scripts/prepare_marlin.py)

```bash
bash run.sh preflight
bash run.sh marlin-init
# 一次启动一个常驻 Worker，自动回放三种调度，结束后关闭服务。
bash run.sh online-suite --backend autoawq --output-dir results/replay-online-autoawq
bash run.sh online-suite --backend marlin --output-dir results/replay-online-marlin
# 手动服务入口。客户端可提交 token_ids，或将 prompt 当作原始补全文本。
bash run.sh online-serve --backend marlin --port 18081 --policy interleaved --chunk-size 256
```

调度只在所有请求结束后切换。若只需复核已发布数字，可使用标准库运行 `python -m scripts.online_bench report --output-dir results/phase5/online-autoawq`，对 Marlin 结果目录运行同一命令即可。完整 GPU 后端复现实例如下。

```bash
export INFERLAB_BACKEND_RESULTS="$PWD/results/replay-backend"
for entry in '0 autoawq marlin prefill-dequant' '1 marlin prefill-dequant autoawq' '2 prefill-dequant autoawq marlin'; do
  read -r round first second third <<< "$entry"
  for backend in "$first" "$second" "$third"; do
    bash run.sh backend run --backend "$backend" --round "$round"
  done
done
for backend in autoawq marlin; do bash run.sh backend profile --backend "$backend"; done
for backend in autoawq marlin prefill-dequant; do bash run.sh backend audit --backend "$backend"; done
for backend in marlin prefill-dequant; do bash run.sh backend compare --candidate "$backend"; done
# 用已发布的原始分叉确定共同前缀，将新重放写到 INFERLAB_BACKEND_RESULTS。
for backend in autoawq marlin; do
  bash run.sh backend replay-boundary --backend "$backend" --measurement-dir results/phase5/backend --repeats 12
done
bash run.sh backend check-layer --repeats 12
```

完整回归在 WSL 中关闭 CUDA 后通过 **47 项测试**，真实 GPU、网络和权重验证使用上文单独的记录。首次安装尝试在下载 wheel 时超时，随后使用 E 盘缓存从 PyPI 镜像完成。首次独立单层探针直接使用磁盘 BF16 scales 导致 Triton 报 dtype 不匹配，探针修正为与模型加载器相同的 FP16 转换后完成复测。[测试日志](../results/phase5/tests-final.log) · [依赖准备](../results/phase5/marlin-setup-mirror.log) · [单层探针复测](../results/phase5/backend/logs/check-layer-fp16.log)
