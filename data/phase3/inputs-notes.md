# 阶段三输入集

本实验有 18 条自编单轮提示。dev 和 holdout 各有九条，在问答、Python 代码补全、结构化续写三类任务中各取约 128、512、1024 个输入 token。每个任务与长度组合只有一个题目。重复运行同一题用于观察耗时波动，推断范围限于这批输入。

问答给出作答需要的中文材料，末尾保留问题。代码题提供英文请求、已有 Python 源码和待续写的函数体。结构化题在同一条输入中给出规律记录，要求写出紧随其后的若干条。两组分别编写了不同的场景、代码和记录格式。六种记录格式依次为 CSV、Markdown 表格、INI、票据行、JSONL 和 YAML。

脚本读取本地 target tokenizer 和阶段二相同的 Qwen chat template，设置 `add_generation_prompt=True`、`enable_thinking=False`，再以 `add_special_tokens=False` 编码渲染文本。组装时选择最接近目标档位的完整句子、代码块或记录，保留每题结尾。实际长度包含 chat template 的开销。JSONL 同时保存原始提示、渲染文本和整段 token ID。

主测按每条 24 个输出 token 比较。留出集的三条短输入另做自然 EOS 小测，最长生成 48 个 token。选参使用 dev，holdout 用于测试已选策略。这里的语言、题材和任务类型一同变化，三类任务的差异只描述本输入集。

先导实验的短问答 umbrella-pickup 曾用于排查数值分叉。正式留出集沿用该位置的 ID，换用新题 sound-calendar。与 `results/phase3/pilot-split8/inputs.jsonl` 逐行比对，其余 17 条记录的原始 JSONL 字节和 token ID 全部相同。

| 输入 ID | 题材 | 名义长度 | 实际输入 token |
| --- | --- | ---: | ---: |
| dev-qa-128 | museum-map | 128 | 126 |
| dev-qa-512 | tool-library | 512 | 503 |
| dev-qa-1024 | tile-photographs | 1024 | 1009 |
| dev-code-128 | receipt | 128 | 124 |
| dev-code-512 | quiz-leaderboard | 512 | 510 |
| dev-code-1024 | packing-manifest | 1024 | 1010 |
| dev-structured-128 | greenhouse-csv | 128 | 131 |
| dev-structured-512 | theater-seats | 512 | 516 |
| dev-structured-1024 | locker-ini | 1024 | 1019 |
| holdout-qa-128 | sound-calendar | 128 | 125 |
| holdout-qa-512 | orchard-crates | 512 | 507 |
| holdout-qa-1024 | ferry-bookings | 1024 | 1020 |
| holdout-code-128 | prefix-run | 128 | 128 |
| holdout-code-512 | caption-seek | 512 | 505 |
| holdout-code-1024 | rail-transfers | 1024 | 1007 |
| holdout-structured-128 | bakery-ticket | 128 | 131 |
| holdout-structured-512 | camera-jsonl | 512 | 510 |
| holdout-structured-1024 | sailing-yaml | 1024 | 1033 |

在项目根目录运行 `source scripts/env.sh`，然后运行 `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$SPECDECODE_PYTHON" -m scripts.perf_inputs` 即可复现。
