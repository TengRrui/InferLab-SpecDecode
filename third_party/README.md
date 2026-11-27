# 第三方来源

在线服务适配了 InferLab 的请求状态、HTTP/SSE 接口、KV 准入和客户端回放方法。四份输入及观察请求收到第 2 个 token 后触发长请求的规则来自同一项目的 `study-02/A_event`。来源版本为 `18f4a62fe6cc05da4cc570ba081cda5e33e73528`。[原项目](https://github.com/TengRrui/InferLab/tree/18f4a62fe6cc05da4cc570ba081cda5e33e73528) · [MIT 许可证](InferLab-LICENSE)

AWQ-Marlin 使用 vLLM 0.10.2 的 CUDA 算子 ABI、量化标量类型以及对应的 scale 和 zero-point 布局。可选准备脚本从该版本的 Linux wheel 中提取原生算子。仓库中的 Python 适配器负责将现有 Transformers 模型的量化投影接入这些算子。[vLLM 对应实现](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/model_executor/layers/quantization/awq_marlin.py) · [Apache 2.0 许可证](vLLM-LICENSE)
