# 第一阶段存储与运行

## 本机路径

| 用途 | 路径 |
| --- | --- |
| Windows 项目 | `E:\AStudyforDoc\StudyItem\AIinfra\InferLab-SpecDecode` |
| WSL 项目 | `/mnt/e/AStudyforDoc/StudyItem/AIinfra/InferLab-SpecDecode` |
| WSL2 发行版 | `Ubuntu-24.04`，系统报告 Ubuntu 24.04.5 LTS |
| WSL VHDX | `E:\WSL\Ubuntu-24.04\ext4.vhdx` |
| 独立 Python | `/home/aiinfra/.venvs/inferlab-specdecode/bin/python` |
| 原 InferLab | `/home/aiinfra/AIInfra/inferlab` |
| 复用的 0.6B 模型 | `/home/aiinfra/AIInfra/models/Qwen3-0.6B` |
| 8B AWQ 模型 | `E:\AStudyforDoc\StudyItem\AIinfra\InferLab-SpecDecode\models\Qwen3-8B-AWQ` |

`wslpath`、`realpath` 和 `findmnt` 验证了路径对应关系。`/mnt/e` 由 Windows `E:\` 通过 DrvFs（9p）读写挂载。WSL 检查时可用空间为 532,949,123,072 字节。Windows 先写入 [storage-probe.txt](../results/storage-probe.txt)，WSL 读出标记并追加 UID，随后 Windows 读到两行。[Windows 原始记录](../results/storage-windows.log) · [WSL 原始记录](../results/storage-wsl.log)

DrvFs 权限探针执行 `chmod 600` 后仍报告 `777`。独立 venv 因此放在 WSL 的 ext4 中，该发行版的注册信息指向 E 盘的 VHDX，Windows 侧也确认了该文件。venv 从旧环境只读复制 PyTorch 2.8.0+cu128、Triton 3.4.0 和 Python 依赖的独立副本，再从阿里云 PyPI 镜像安装 Transformers 4.51.3、AutoAWQ 0.2.9 和 Accelerate 1.6.0。新 venv 实测占用约 6.8 GiB，Python 搜索路径检查确认从独立目录加载。安装包缓存、下载中间文件和编译缓存均由 [env.sh](../scripts/env.sh) 定向到项目。[包版本](../results/python-packages.txt) · [安装记录](../results/install.log)

`tempfile.gettempdir()` 实测为项目的 `tmp/`，`pip cache dir` 为项目的 `cache/pip/`，Hugging Face Hub、Xet、Datasets 和 assets 的实际路径均位于 `cache/huggingface/`。Windows 调用 WSL 时为该进程设置了项目内的 `TEMP`、`TMP` 和 `TMPDIR`。[缓存检查](../results/preflight.log) · [Datasets 路径和 CUDA 内核探针](../results/cuda-backend-probe.log)

## 模型来源

- 复用原路径的 Qwen3-0.6B。`model.safetensors` 为 1,503,300,328 字节，头部包含 311 个张量，数据末端与文件长度一致。旧项目 README 记录了模型 revision。两套模型的 `tokenizer.json`、`merges.txt` 和 `vocab.json` 已逐文件比较，内容相同。环境日志的公开副本隐去了一处 WSL 内网网关地址。[原环境检查](../results/environment-probe.public.log)
- Qwen3-8B-AWQ 来自 Qwen 的 Hugging Face 官方仓库，revision 为 `4da05a8edb55c6046cce958586c33b61da07bb79`。先写入并跨系统核对 1,042 字节的 `config.json`，再使用固定 revision 的 `snapshot_download` 写入项目中指定的 `local_dir`。11 个下载文件共 6,114,566,665 字节，其中两个 safetensors 分片为 6,098,581,864 字节。两片的 SHA-256 均与官方 LFS 摘要一致，分片头部的 903 个张量也与索引逐项一致。聊天模板保存在 `tokenizer_config.json` 的 `chat_template` 字段。[模型清单](../manifests/models.json) · [分片校验](../results/shard-index.log) · [官方快照](https://huggingface.co/Qwen/Qwen3-8B-AWQ/tree/4da05a8edb55c6046cce958586c33b61da07bb79)

## GPU 实测

RTX 3070 Laptop 使用 Transformers 4.51.3 和未融合的 AutoAWQ 4-bit Triton GEMM。FP16 推理中，400 个持有参数或 buffer 的模块都在 `cuda:0`。独立进程读入 8B 本地权重，以 batch 1、greedy 和 32 个新 token 上限完成生成。复跑生成 28 个 token，含结束标记。缓存 26 个提示 token 后一次验证 3 个新位置，返回 `[1, 3, 151936]` 的 FP16 CUDA logits。

| PyTorch 显存 | 加载后 | 生成峰值 |
| --- | ---: | ---: |
| 已分配 | 5,817.98 MiB | 5,835.02 MiB |
| 已预留 | 7,024 MiB | 7,034 MiB |

CUDA 设备在加载后报告剩余 72 MiB，生成结束后报告剩余 46 MiB。第一次提示词中“投机解码”被模型理解为猜测文本含义。复跑补充了大模型推理语境，上表取自复跑。[两次原始日志](../results/target-smoke.log) · [复跑数据和输出 token IDs](../results/target-smoke.json)

## 复跑

在 Ubuntu-24.04 执行以下命令。入口加载独立 venv，`smoke` 开启 Hugging Face 离线模式，按本地路径加载 8B 模型。

```bash
cd /mnt/e/AStudyforDoc/StudyItem/AIinfra/InferLab-SpecDecode
set -o pipefail
bash run.sh smoke 2>&1 | tee -a results/target-smoke.log
```

`bash run.sh preflight` 会复查实际缓存。续传时在项目目录执行 `source /home/aiinfra/AIInfra/windows-proxy.sh` 和 `bash run.sh download`，入口会读取 [STATE.json](../STATE.json) 中的 revision 并复用已有文件。
