# Qwen3 greedy 投机解码验收

沿用阶段一的本地权重与独立环境。两份 tokenizer 的 151,669 个 token→ID 映射、added vocabulary 和特殊 token 完全相同。两模型的生成 EOS 都是 `[151645, 151643]`，PAD 是 `151643`。使用 8B 模板，`enable_thinking=False`，batch 1，greedy，`num_beams=1`。主测试输入 120 个 token，最多生成 32 个，`K=2`。[Tokenizer 核对](../results/phase2/tokenizer-compatibility.json) · [实际输入 IDs](../results/phase2/input-long.json)

## 实测结果

| 步骤 | 实测 |
| --- | --- |
| 8B AWQ 独立 greedy | 生成 32 个 token，达到输出上限 |
| 两模型同时加载 | 同一张 RTX 3070 Laptop，权重张量均在 `cuda:0` |
| Transformers `assistant_model` | 32 个输出 ID 全部与 8B 独立 greedy 一致 |
| 自研投机解码 | 32 个输出 ID 全部与 8B 独立 greedy 一致。18 轮块验证，36 个候选中接受 15 个 |

8B 使用 4-bit AWQ Triton GEMM 和 FP16，0.6B 使用 BF16。自研生成结束时，8B 的 72 个 FP16 KV 张量和 0.6B 的 56 个 BF16 KV 张量均位于 `cuda:0`，两份缓存长度均为 152。两模型加载后 PyTorch 已分配 6,955.37 MiB，自研生成峰值已分配 7,005.47 MiB、峰值预留 7,302 MiB。

双模型加载后 CUDA 报告可用显存为 0 MiB，WSL 的 `nvidia-smi --query-compute-apps` 给该进程的显存值为 `N/A`。由此能确认权重和 KV 的 CUDA 设备放置，无法判定 Windows 共享显存是否参与。[双模型加载记录](../results/phase2/dual-long-cuda.json) · [NVIDIA 的 WSL NVML 限制](https://docs.nvidia.com/cuda/wsl-user-guide/index.html#features-not-yet-supported)

## 缓存与真实 trace

长度为 `L` 的已提交前缀，其零基位置 `L-1` 的 logits 用于验证第一个草稿。首轮从 prefill 保留这一行。后续若最后一个已提交 token 尚未写入 KV，目标前向一次输入该 token 和整组草稿，第 0 行即可验证第一个草稿。草稿验证后，两份缓存都裁到本轮开始的已提交前缀加连续接受的候选。纠正或额外 token 先提交，下一轮随输入写入缓存。

首轮 0.6B 提出 `[99808, 82832]`（「草稿」）。8B 从前缀位置 119 开始两次匹配，再给出额外 token `104949`（「模型」）。系统提交「草稿模型」，两份 KV 从 120 到 122，「模型」随下一轮前向写入。

第 12 轮草稿为 `[3837, 103941]`（「，最终」），8B 的相应选择为 `[3837, 106188]`。接受逗号，提交纠正 token `106188`（「匹配」）。两份 KV 先写到 141，再裁到 140，「匹配」待下一轮写入。[18 轮完整 trace](../results/phase2/trace-long-cuda.json)

10 个受控 logits 测试覆盖首位拒绝、中途拒绝、全收、连续回滚、`K=1`、EOS 和最后一个输出位置。若真实 token 对照出现分叉，入口会保存首个位置、完整前缀、两侧 top-2 logits 和缓存信息，然后用完整前缀复算。自研路径也会以新缓存重放分叉所在验证块。

## 复现

```bash
cd /mnt/e/AStudyforDoc/StudyItem/AIinfra/InferLab-SpecDecode
bash run.sh spec prepare
bash run.sh spec test
bash run.sh spec baseline
bash run.sh spec dual --draft-device cuda --k 2
```

[受控测试](../results/phase2/unit-tests.log) · [独立 greedy](../results/phase2/baseline-long.json) · [框架参考](../results/phase2/reference-long-cuda.json) · [自研结果](../results/phase2/speculative-long-cuda.json) · [GPU 原始日志](../results/phase2/long-cuda.log)
