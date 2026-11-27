# 第四阶段最终盲测输入

12 条自编单轮请求涵盖中文问答、Python 函数补全和结构化续写，每类 4 条。题材及数据在最终测试前一次确定。这些请求只做离线 CPU 分词检查，未用模型产出挑题或改题。最终评测按模型的自然 EOS 停止，每条最多生成 32 个 token。

输入使用本地 Qwen3-8B-AWQ 的单轮用户模板，设置 `add_generation_prompt=True`、`enable_thinking=False`。Qwen3-0.6B 与 Qwen3-8B-AWQ 都以 `add_special_tokens=False` 编码同一份渲染文本，12 条请求的完整输入 ID 逐项相同。下表输入长度包括模板。

按设计长度分为短、中、长三档，各四条。实际长度分别为 76–117、249–310、650–1092 个 token。手语作业周报比中档参考下沿少 1 个 token，拨码地址表比长档参考上沿多 68 个 token，均保留首次生成的输入。

每条新题都与阶段三开发与留出集、先导集和量化校准原文逐一比对（18 + 18 + 40 = 76 条记录，合并相同原文后 59 条）。忽略大小写与空白差异后，未发现整条重复、包含完整旧材料或被完整包含于旧材料的新题。最后一列给出与任一旧材料最长的连续相同 token 数，只对原始内容计算，排除模板。全组最大值是 16，出现在 Python 标准库 dataclass 的导入、装饰器和类声明开头。

| 请求 ID | 输入 token | 与旧材料最长连续相同 token |
| --- | ---: | ---: |
| `final-qa-comic-panel` | 87 | 2 |
| `final-qa-sticker-sheets` | 76 | 3 |
| `final-qa-lesson-submissions` | 249 | 2 |
| `final-qa-night-school-move` | 650 | 4 |
| `final-code-color-channel` | 117 | 2 |
| `final-code-drawing-bounds` | 264 | 16 |
| `final-code-theme-option` | 290 | 4 |
| `final-code-sudoku-pencil` | 681 | 8 |
| `final-structured-word-reveal` | 88 | 2 |
| `final-structured-weekly-roles` | 310 | 2 |
| `final-structured-board-cells` | 742 | 2 |
| `final-structured-address-switches` | 1092 | 5 |

在项目根目录用 Bash 执行 `source scripts/env.sh`，再运行 `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$SPECDECODE_PYTHON" -m scripts.phase4_inputs` 可复核已保存的 JSONL。
