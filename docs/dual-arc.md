# 64 GiB 内存与双 A770 升级选型

2026-12-15。下表为文件体积与容量规划。当前实测硬件只有一张 A770，不能据此预测双卡速度。按单人、纯文本、4K 至 8K 上下文考虑。表中的 GB 按十进制计，1 GiB 约等于 1.074 GB。

## 建议优先级

1. **日常使用**。先用 Qwen3.5-35B-A3B Q6 验证双卡分层，让主要权重留在显卡上。在相同提示和生成长度下比较单卡与双卡，检查两张卡的显存余量和每词元能耗。需要更长上下文时试 Q5。
2. **编程**。试 Qwen3-Coder-Next 80B Q4，部分专家放系统内存。要同时测代码仓库长提示和代码生成。是否适合持续使用取决于 CPU、内存带宽和后端的算子实现。
3. **继续使用 Qwen4**。现有 33.68 GB 的 NF4 权重可以沿用单卡 Aila。双卡另试支持分层的 GGUF 引擎，检查能否把 PLE 留在主存。量化不同，无法只看速度判断哪种引擎更快。

## 可选模型

| 用途 | 具体文件版本 | 权重 | 预期分配方式 |
| --- | --- | ---: | --- |
| BF16 体验 | [Qwen3.5-9B BF16](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/tree/main) | 17.92 GB | 双卡分层 |
| 通用稠密模型 | [Qwen3.5-27B Q8_0](https://huggingface.co/unsloth/Qwen3.5-27B-GGUF/tree/main) | 28.60 GB | 双卡分层 |
| 日常聊天 | [Qwen3.5-35B-A3B Q5_K_M / Q6_K](https://huggingface.co/unsloth/Qwen3.5-35B-A3B-GGUF/tree/main) | 26.25 / 28.85 GB | 优先放双卡 |
| Qwen4 | [Qwen4-35B-A3B UD-Q5_K_M](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q5_K_M) | 42.38 GB | 双卡和主存，需核实 PLE 支持 |
| 编程 | [Qwen3-Coder-Next Q4_K_M](https://huggingface.co/unsloth/Qwen3-Coder-Next-GGUF/tree/main) | 48.53 GB | 双卡和主存 |
| 尝试大模型 | [gpt-oss-120b MXFP4](https://huggingface.co/ggml-org/gpt-oss-120b-GGUF/tree/main) | 63.39 GB | 双卡和主存，需验证 MXFP4 算子 |
| 测试容量边界 | [Qwen3.5-122B-A10B Q4_K_M](https://huggingface.co/unsloth/Qwen3.5-122B-A10B-GGUF/tree/main/Q4_K_M) | 76.54 GB | 大量专家需要放主存 |

以各仓库 2026-12-15 对应 GGUF 文件的字节数求和，不含额外视觉投影、外部草稿模型和运行时缓存。峰值显存还受分层不均、计算工作区和上下文缓存影响。表内列出的候选没有下载到本机。

[Qwen4-35B-A3B 的官方 BF16 索引](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/model.safetensors.index.json)给出的张量总大小为 113,646,523,896 字节，合 105.84 GiB。包含约 38 GiB 的 PLE 大表。若后端能从 NVMe 按需读取这张表，剩余约 68 GiB 的权重才有机会与 64 GiB 主存和两张 16 GiB 显卡搭配。当前 Aila Qwen4 路径使用 BNB NF4，尚未验证 BF16 混合推理。

## 双卡的实现条件

两张卡各自分配显存。当前 Serina 的 Aila 进程使用一个 SYCL 设备。将硬件升级到两张卡以后，可用 [llama.cpp SYCL](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/SYCL.md) 枚举两张卡，然后按[多 GPU 使用说明](https://github.com/ggml-org/llama.cpp/blob/master/docs/multi-gpu.md)尝试指定两个设备、按层切分。先确认每张卡分到的层数以及显存占用，再测速度。

购买前要核对主板第二个插槽的实际通道数、插槽间距、电源和散热。若双卡分层的单请求延迟不理想，也可以每张卡运行独立任务。双卡测试要按各自的 PCI 地址记录两套功耗与温度。当前采样工具只测指定的一张卡。
