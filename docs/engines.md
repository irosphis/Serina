# Serina 推理引擎调研

2026-12-13。按 Intel Arc 本地推理的语境，将 Strata 识别为 [Niko1221/Strata](https://github.com/Niko1221/Strata/tree/v0.2.30)。下文依据公开源码、发布包元数据和本机只读检查。以下引擎调研中的性能记录来自上游。本机结果见[实测报告](measurements.md)。

## 先让 Aila 跑通

视频中的 Win11 限制针对启动器。[Aila 0.4.1 发布页](https://github.com/Blackwood416/Aila/releases/tag/0.4.1)提供 Windows 预编译包，并给出 [Linux A770 源码构建步骤](https://github.com/Blackwood416/Aila/blob/0.4.1/docs/Linux-A770.md)。Linux CLI 可独立加载权重，不需要先启动 Web 服务。

### 从输入到输出

1. **输入和权重**。CLI 解析聊天消息和生成参数。Qwen4 路径读取模型目录中的 BNB NF4 SafeTensors 分片、索引及兼容分词器。[CLI 入口](https://github.com/Blackwood416/Aila/blob/0.4.1/src/main.cpp#L337)支持从标准输入读取单轮 JSON，便于 Serina 先做最小验证。
2. **处理提示词**。Aila 用 SYCL 编排计算，底层 [Aurex 的 NF4 矩阵内核](https://github.com/Blackwood416/Aurex/blob/2bf313bc19fcb9e22e2b7b07d41be8272e456a5c/src/kernels/quant_nf4_gemm.cpp#L251)把压缩权重按块还原到 BF16，并通过 ESIMD 的 `dpasw` 使用 Arc 的 XMX 矩阵单元。这样可以在计算中处理量化块，减少完整反量化矩阵的读写。
3. **安排混合专家模型的权重**。Qwen4 的每个词元只选中部分专家。[加载器](https://github.com/Blackwood416/Aila/blob/0.4.1/src/models/Qwen4ExpLoader.cpp#L847)扣除静态权重、会话状态、暂存区和显存余量后决定 GPU 槽位数。[AdaptiveCache](https://github.com/Blackwood416/Aila/blob/0.4.1/src/models/Qwen4ExpAdaptiveCache.cpp#L514)可根据命中情况调整常驻专家。[HostArena](https://github.com/Blackwood416/Aila/blob/0.4.1/src/models/Qwen4ExpHostArena.cpp#L146)只给其余专家分配主存，Linux 默认分块申请 SYCL 主机内存。
4. **逐词生成**。[调度器](https://github.com/Blackwood416/Aila/blob/0.4.1/src/models/Qwen4ExpMoeDispatch.cpp#L330)能把未命中的专家交给 CPU，在合并结果时与 GPU 同步。[Level Zero 解码实现](https://github.com/Blackwood416/Aila/blob/0.4.1/src/models/Qwen4ExpL0Decode.cpp#L950)把重复的设备操作预先录入命令列表，后续重用，减少 CPU 反复提交小任务的开销。
5. **大表按需读取**。PLE 是按输入查找的嵌入表。Linux 可从文件映射中预取本次需要的页。[上游改动](https://github.com/Blackwood416/Aila/pull/17)在 31 GiB 内存机器上验证了预取效果。这适合本机的 NVMe 和内存容量。

### 35B 为什么有机会装下

根据[模型配置](https://www.modelscope.cn/models/Blackwood416/Qwen4-35B-A3B-BNB-NF4/resolve/0bec574add582665cf9178a23bf3840136a170ad/config.json)和加载器的槽位公式，40 层各 256 个路由专家，每层每词元激活 8 个。每个专家占 `3 × 2048 × 512 × 33 / 64 = 1,622,016` 字节，全部专家约 15.47 GiB。若 6,000 个在 GPU，剩余 4,240 个在主存的载荷约为 6.41 GiB。这个例子只计算路由专家，实际还要容纳共享权重、KV 缓存、暂存区和操作系统等。

整套文件约 33.68 GB。由于专家分布在两个内存池，且约 11.9 GiB 的 PLE 表可按需读盘，磁盘文件大小不能直接当作常驻内存需求。[Linux 移植者](https://github.com/Blackwood416/Aila/pull/10)测试过分块长提示，同时报告过一次 32K 单次基准的设备丢失。因此先验证短文本。不要把 [Windows 11、64 GiB 主存下的速度表](https://github.com/Blackwood416/Aila/blob/0.4.1/README.md#-benchmarks-intel-arc-a770-16-gb-windows-11)当作本机预期。

### 本机运行环境

本机的 nixpkgs 提供 `intel-oneapi-toolkit 2026.0.0.198`，低于 [Aila CMake 的默认门槛 2026.1](https://github.com/Blackwood416/Aila/blob/0.4.1/CMakeLists.txt#L120)。最初尝试拉取 oneAPI 工具包镜像时遇到超时。当前 [Nix 环境](../tools/arc.nix) 使用 buildFHSEnv 和单独下载的 IntelLLVM 2026.2.1，宿主继续使用 i915。

本机 [intel-compute-runtime 定义](https://github.com/NixOS/nixpkgs/blob/4c7870105e7f/pkgs/by-name/in/intel-compute-runtime/package.nix)把 `libze_intel*` 移到独立的 `.drivers` 输出。脚本同时引入了加载器和驱动，已在本机通过 OpenCL 和 Level Zero 枚举 A770。实际构建使用 DG2 AOT 和 per_source 代码拆分。聊天、BNB NF4 和 Qwen4 内核测试均已通过。

## Strata 放在第二阶段

[Strata 0.2.30](https://github.com/Niko1221/Strata/releases/tag/v0.2.30) 用 Terminal 和 Control 选择硬件、模型及引擎。不同模型有各自的程序和数据格式。Intel 后端使用 SYCL，部分路径会把 SPIR-V 在本机即时编译。仓库中的 [Nix flake](https://github.com/Niko1221/Strata/blob/v0.2.30/tools/nix/flake.nix)配置了 CUDA 13，无法直接提供 Arc 开发环境。

| 路线 | 源码和发布包给出的限制 | 本机决策 |
| --- | --- | --- |
| Qwen4 原生 Compact、Balanced 等 | [发布清单](https://github.com/Niko1221/Strata/releases/download/v0.2.30/strata-feed.json)中 Linux SYCL port 0.1.79 只列 `bmg-g31`，无通用 SPIR-V。[设备表](https://github.com/Niko1221/Strata/blob/v0.2.30/terminal/strata_control/intel_app.py#L88)将 56a0 映射为 `acm-g10`，[选包逻辑](https://github.com/Niko1221/Strata/blob/v0.2.30/terminal/strata_control/feed.py#L764)会排除这个包 | 暂不下载这些权重 |
| Qwen4 GGUF | 通用 Intel 包 0.1.74 仍在清单里。[A770 用户](https://github.com/Niko1221/Strata/issues/8077)报告过输出乱码，另有[安装和生成失败记录](https://github.com/Niko1221/Strata/issues/8869)。[内存估算代码](https://github.com/Niko1221/Strata/blob/v0.2.30/terminal/strata_control/qwen4_fit.py#L204)对默认 GGUF 路线建议约 64 GiB 主存 | 有需要时做本地 JIT 构建，先验证短文本和长提示的正确性 |
| Inkling-2-Mini SQ-10 | 发布清单中 Linux SYCL 0.1.73 明列 `acm-g10`。[模型文件](https://github.com/Niko1221/Strata/blob/v0.2.30/terminal/strata_control/inkling_family.py#L115)约 10.47 GB，另有附属文件 | 适合独立验证 Strata 的 Arc 支持，不能拿不同模型直接比较引擎快慢 |

**值得借鉴的机制**。Strata 的 [Inkling SYCL 路径](https://github.com/Niko1221/Strata/blob/v0.2.30/engine/src/inkling2/sycl/ink_sy_hybrid.h)能用 CPU 工作线程处理冷专家，只把计算结果送回 GPU。预填充时用两个缓冲区交替传输与计算，生成时按访问频率提升常用专家的驻留优先级。是否值得移植，取决于本机测得的 CPU 等待时间、缓存命中率和传输量。

**后续复现实验**。若已装 Strata Terminal，可先检查 `strata launch --backend intel --family inkling-2-mini --model SQ-10 --context 8192 --parallel 1 --vision off --drafting off --plan`。本机缺少 Strata [枚举显存时查找的 sysfs 文件](https://github.com/Niko1221/Strata/blob/v0.2.30/terminal/strata_cli/launch/catalog.py#L275)，若 Level Zero Sysman 也不可用，会把 A770 按 8 GB 估算。先对照 i915 的 16,288 MiB 查询结果。

若对比同一 Qwen4 模型，[SYCL CMake](https://github.com/Niko1221/Strata/blob/v0.2.30/engine/sycl/CMakeLists.txt) 要指定 `-DSTRATA_GEOMETRY=q4_lite`，保留空的 `STRATA_SYCL_AOT`，使用 oneMKL 和 IntelLLVM。GGUF 路线还要按[该模型的转换逻辑](https://github.com/Niko1221/Strata/blob/v0.2.30/terminal/strata_control/qwen4_family.py#L1285)准备 trunk40、pack、第二分片的 PLE 表、专家配置和分词器。Aila 的 NF4 分片不能直接复用。不同量化会影响质量与速度，结果要标注量化格式。

## 本机验证

单卡已完成编译、短文本生成、多轮和长文本检索、CPU 线程与预填充分块调节、MTP 与 DFlash 2 对照。实测与复现步骤见[实测报告](measurements.md)和[使用说明](../README.md)。另已在本机验证 [128K HTTP 服务](phone.md)。

当前构建使用的 [Aila](https://github.com/Blackwood416/Aila/blob/1050aca95b26a2d8b2c144a972e7fb75e9710198/LICENSE)、[Aurex](https://github.com/Blackwood416/Aurex/blob/d04b20324dc886a540a3b6543ec4f28658764ea1/LICENSE) 和参考的 [Strata](https://github.com/Niko1221/Strata/blob/v0.2.41/LICENSE) 均采用 MIT 许可。Serina 的原创部分和各项依赖的许可范围见[许可说明](../LICENSING.md)。
