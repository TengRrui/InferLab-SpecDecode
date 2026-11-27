# 本机解码请求的回读、回滚与首轮代价

五个请求配置各采集一份旧版、一份新版时间线，十份时间线的完整输出都匹配独立 target greedy。较长代码和自适应策略使用同一输入，合计四个独立输入。表中的吞吐来自另跑的三次无 profiler 请求，D2H 和裁剪次数来自逐请求跟踪。[原始发现集计时](discovery-wall.jsonl) · [逐请求机器可读结果](profile-summary.json)

| 配置 | 输入 / 输出 token | 旧版 / target 吞吐比 | 草拟标量 D2H 旧 → 新 | 投机块整次 D2H 旧 → 新 | target 裁剪旧 → 新 | 草稿裁剪旧 → 新 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 较快代码 · 固定 24 | 128 / 24 | 1.1279× | 17 → 17 | 9 → 9 | 2 → 2 | 0 → 0 |
| 接近持平问答 · 固定 24 | 507 / 24 | 0.9856× | 22 → 22 | 12 → 12 | 8 → 8 | 2 → 2 |
| 较慢短问答 · 自然 EOS | 125 / 2 | 0.6568× | 2 → 1 | 2 → 1 | 1 → 0 | 1 → 0 |
| 较长代码 · 固定 24 | 505 / 24 | 0.9842× | 22 → 21 | 12 → 11 | 5 → 4 | 5 → 4 |
| 同一代码 · BF16 自适应 | 505 / 24 | 0.9132× | 3 → 3 | 2 → 2 | 2 → 2 | 2 → 2 |

旧版执行的 37 个投机验证块各通过一次 `tolist()` 从 GPU 回读该块的整列 argmax ID。自适应切到直接生成后，另有 22 轮各回读 1 个 ID，使 `verify` 总回读达到 59 次。草拟的 66 次 `item()` 均对应一次草拟 append。两个模型各自还有 5 次 prefill 首选 ID 回读。新版相应为 35 个投机块、22 次直接验证、64 次草拟 append。模型 forward 钩子与适配器调用次数逐请求相等，旧版 target / 草稿为 64 / 71 次，新版为 62 / 69 次，均含 prefill。[旧版短问答](timelines/old-slower.json) · [新版短问答](timelines/new-slower.json)

## KV 裁剪与策略切换

旧版 28 次真实裁剪中，target 18 次、草稿 10 次。每次均缩短到指定长度，分别检查 72 或 56 个 KV 张量，累计 1,856 次张量存储比对。每次裁剪前后的设备、底层指针和存储字节数都相同，裁剪内对应模型的 forward 增量均为 0。对 `crop` 本体的 CPU 计时累计 5.823 ms，测量工具扫描指针的耗时单列。新版 24 次裁剪含 1,600 次张量存储比对，同样保留全部指针，裁剪内 forward 为 0。[旧版较长代码](timelines/old-longer-request.json) · [新版较长代码](timelines/new-longer-request.json)

两份策略时间线都在第 3 轮从 K=2 单向转为 K=0。此时 target 与草稿 KV 长度均为 506，待提交到 KV 的上轮 token 是 421。后续 22 轮每轮只向已有 target KV 追加一个 pending token，长度最终为 528。期间实际草稿 forward、草稿 D2H、新 prefill 均为 0，切换当轮后草稿 KV 已释放。切换前的实际模型张量快照仍将草稿权重列在 `cuda:0`。[旧版策略时间线](timelines/old-policy.json) · [新版策略时间线](timelines/new-policy.json)

十份时间线记录相同的模型放置。target 的 FP16 参数及 INT32、FP16、FP32 缓冲区均在 `cuda:0`，报告的参数和缓冲区存储合计 6,098,479,360 字节。草稿的 BF16 参数、FP32 缓冲区也在该设备，合计 1,192,100,096 字节。KV 快照中 target 为 `cuda:0/torch.float16`，草稿为 `cuda:0/torch.bfloat16`。505-token 输入 prefill 后逻辑 KV 分别为 74,465,280 和 57,917,440 字节。这里记录的是 PyTorch 可观测的张量放置，Windows 专用与共享显存的物理占用需要单独的系统级计数器。[参数、缓冲区和 KV 快照](timelines/old-policy.json)

## 首轮模型调用占请求的比例

短问答的两个 prefill 首选分别是 target 108036 和草稿 34324。旧版第一轮仍调用 1 次草拟和 1 次块验证，接受 0 个并提交 108036，第二轮以 EOS 结束。新版第一轮直接提交同一 ID，两个 KV 都保持 125。较长代码也在首选 262 和 73594 处触发相同路径，两个 KV 保持 505。两个首选相同的固定 K 样例与自适应对照的首轮调用数均保持原值。[短问答新旧输出](timelines/new-slower-receipt.json) · [较长代码首轮](timelines/new-longer-request.json)

三次独立 CUDA event 测量逐请求相加首轮的 `draft_ms` 与 `verify_ms`，再取中位数。短问答旧版为 93.887 ms，除以三次无 profiler 旧版请求平均 387.766 ms，占 24.21%。较长代码为 90.991 ms 除以 2466.265 ms，占 3.69%。这两个比例估计首轮草拟和块验证在旧请求中的时间份额。模型 prefill 仍需执行。[逐轮旧版 event](events-old.jsonl) · [三次无 profiler 墙钟](discovery-wall.jsonl)

新版对这两个输入各测三次，首轮草拟与验证均为 0 次，两个区间均为 0 ms。其余三个配置在三次 event 复测中的首轮均保留 1 次草拟和 1 次验证。较快代码、接近持平问答、自适应对照的新版首轮区间和中位数分别为 105.539、119.014、100.748 ms。[逐轮新版 event](events-new.jsonl)

另一次无 profiler 复测在每例的六次重复中轮换 target、旧版、新版的全部六种顺序，36 个输出均逐 ID 匹配。表内每种方法的分母均为同一输入的六次运行，速比按汇总吞吐计算。[配对顺序、输出和独立墙钟原始记录](paired-examples.jsonl)

| 输入 | Target 平均 ms | 旧版平均 ms | 新版平均 ms | 新 / 旧吞吐 | 新 / target 吞吐 | 新版较快的重复 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 短问答 | 279.900 | 474.816 | 358.589 | 1.3241× | 0.7806× | 6/6 |
| 较长代码 | 2599.130 | 2831.503 | 2542.357 | 1.1137× | 1.0223× | 4/6 |

用这次六重复旧版均值作分母，旧版首轮 event 份额分别为 19.77% 和 3.21%。短问答六次平均缩短 116.227 ms，较长代码平均缩短 289.146 ms。较长代码逐次差值从新版本多用 98.263 ms 到节省 846.273 ms。90.991 ms 描述单一首轮区间，289.146 ms 描述整个请求跨重复的平均差值。[两组分母及逐次差值](profile-summary.json)

## Kineto 原始窗口

常规捕获从第一次实际执行草拟或验证开始。短问答旧版捕获第 1 轮，新版常规捕获第 2 轮。第三次捕获显式选择了新版第 1 轮。三个窗口都请求 CPU 和 CUDA 活动，原始文件都记录了 RTX 3070 Laptop。[旧版第 1 轮](timelines/old-slower-ops.kineto.json.gz) · [新版第 2 轮](timelines/new-slower-ops.kineto.json.gz) · [新版同口径第 1 轮](timelines/new-slower-first-ops.kineto.json.gz)

| 窗口 | Kernel 次数 / 累计 ms | GPU memcpy 次数 / 累计 ms | CPU op 次数 / 含嵌套累计 ms | CUDA runtime 次数 |
| --- | ---: | ---: | ---: | ---: |
| 旧版第 1 轮 | 4131 / 79.512 | 9 / 0.013893 | 16468 / 312.555 | 4097 |
| 新版第 2 轮 | 4131 / 64.237 | 9 / 0.013626 | 15956 / 622.088 | 4093 |
| 新版第 1 轮 | 0 / 0 | 0 / 0 | 0 / 0 | 5 |

按 `External id` 连接 GPU 事件及其宿主算子，再归属到最内层请求标记。两个有模型调用的窗口中，草拟均含 1,648 次 kernel、3 次 memcpy、6,306 个 CPU op，验证均含 2,483 次 kernel、6 次 memcpy、9,650 个 CPU op。旧窗口额外的回滚标记包含 256 次 `aten::slice` 和 256 次 `aten::as_strided`，归属回滚的 GPU kernel 和 memcpy 均为 0。[分类与归属](profile-summary.json)

两个有模型调用的窗口各有 HtoD 2 次共 24 字节、DtoD 3 次共 1,524 字节、DtoH 4 次共 26 字节。这些 CUPTI 事件覆盖框架底层拷贝。请求表中的 token D2H 依据解码器取回 ID 的实际 `item()` 和 `tolist()` 记录。CPU op 存在嵌套，原始 `dur` 按微秒读取，各类别的区间之和保存在机器可读结果中。[逐类别统计和指针证据](profile-summary.json)

新版第 1 轮仍有 Python 提交逻辑。`phase4/round_1/commit` 的 CPU 标记为 2.420 ms。其 5 次 CUDA runtime 调用由两次流捕获状态查询、两次 event 记录与一次设备同步组成。该轮在请求时间线上的真实 target 和草稿 forward 各为 0，完整请求最终输出仍为 108036、151645。[同首轮请求时间线](timelines/new-slower-first-ops.json) · [完整输出](timelines/new-slower-first-ops-receipt.json)

在项目根目录执行 `python -B scripts/phase4_profile_summary.py` 可用标准库从原始文件重新生成 JSON。[统计脚本](../../scripts/phase4_profile_summary.py)
