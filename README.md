# Project Serina

Serina 在 NixOS 上用一张 Intel Arc A770 运行 [Qwen4-35B-A3B BNB NF4](https://www.modelscope.cn/models/Blackwood416/Qwen4-35B-A3B-BNB-NF4)。常驻 API 默认使用 256K 上下文，同时处理一个请求，最多保留两段对话缓存，日常生成限速每秒 60 词元。手机和电脑共用同一份模型，支持流式对话、工具调用、可选联网搜索和 MCP。启用自启后，退出 SSH 不影响使用。3.25 位 GSQ 仍可切换使用。

## 获取源码

```bash
git clone https://github.com/irosphis/Serina.git
cd Serina
```

第一次使用请按[从头部署 NF4](#从头部署-nf4)准备 Nix、Intel 工具链和权重。仓库只包含源码、补丁和校验清单。NF4 权重约 33.68 GB，初次安装会在本机生成新的 API 密钥。

## 许可与来源

Serina 自研部分采用 [MIT + NO CLAUDE（MITNC-1.0）](LICENSE)。该许可证排除 Anthropic 等指定主体，允许其他符合条件的用户商用。原有代码仍适用各自的许可，详见[许可范围与第三方声明](LICENSING.md)。

Serina 基于 [Blackwood416/Aila](https://github.com/Blackwood416/Aila)，从 `0.4.1` 分出，已合入 [1050aca](https://github.com/Blackwood416/Aila/commit/1050aca95b26a2d8b2c144a972e7fb75e9710198)。Aila 和 Aurex 的代码保留 [Blackwood416 的 MIT 许可](docs/third-party/Blackwood416-MIT)。[上游英文说明](README_Aila.md)和[中文说明](README_zh.md)对应原版引擎。

## 本地开发

原生后端直接编译本仓库的 `src/`、`include/` 和 `tests/`。Aurex 以 [d04b203](https://github.com/Blackwood416/Aurex/commit/d04b20324dc886a540a3b6543ec4f28658764ea1) 为基线，构建时自动应用[本地 IQ、QSA 和 GDN 算子补丁](tools/aurex/iq.patch)。在已有工具链的机器上可运行以下命令。编译不会启动推理或重启在线服务。

```bash
bash serina.sh build
bash serina.sh test-cpu
bash serina.sh api-build
```

`bash serina.sh test-native` 另含 GPU 算子和 Qwen4Exp 测试。默认跳过占用整张显卡的 NF4 + DFlash2 端到端测试。要运行这项测试，请先停用 API 并执行 `bash serina.sh test-native --with-dflash2`。启动器会检查 `models/weights` 和 `models/draft`，缺文件时会报错。测试完成后可用 `systemctl --user start serina-api` 恢复服务。测试的通过条件和逐词对照结果见[实测说明](docs/Qwen4Exp_A770.md#nf4-and-dflash2-verification)。

`bash serina.sh test-pp` 使用同一张 A770 验证当前 35B 检查点的单段与两段流水线。它会依次加载两次模型，结束后释放资源。双卡使用条件和验证范围见[双卡说明](docs/dual-arc.md)。

原生 CLI 和 Worker 位于 `.local/native/build`，服务端位于 `.local/native/http`。服务端测试通过才写入 `.verified`。首次原生构建前，已有安装可回退到旧版二进制。旧的 `.local/src/Aila` 仅留在本机备份，不参与编译。权重、密钥、上传内容、构建产物均不入库。

## 原生 GSQ 验证

Serina 可在 CPU 上直接读取两份 3.25 位模型文件，抽查 13 种编码，查询 n-gram 表，并用固定输入计算指定层的 8 个路由专家和共享专家。先运行上面的 `build`，再执行以下命令。默认检查第 0 层，可选第 0 至 39 层。

```bash
bash serina.sh gsq-check
bash serina.sh gsq-check --layer 39
```

这项检查不会生成文本、占用 GPU 或切换服务。它只抽样读取权重。要检查两份完整文件的 SHA-256，请运行 `bash serina.sh gsq-verify`。原生 GSQ 的数值对照与 256K 内存预算见 [Qwen4Exp 实现说明](docs/Qwen4Exp_A770.md#serina-local-fork)。

在 A770 上，`gsq-arc` 会依次检查 40 个主层与第 41 个 MTP 草稿层的路由、专家计算、共享专家和缓存换入换出。它使用固定向量逐层验证，每次只为一层申请显存。测试期间会占用部分 GPU 算力，不会重启 API。单层耗时不能直接换算成整模型生成速度。

```bash
bash serina.sh test-aurex
bash serina.sh gsq-arc
bash serina.sh gsq-arc --layer 0 --bench
```

## 3.25 位 GGUF 与 256K

GSQ 版默认在本机 `http://127.0.0.1:8787/v1` 提供服务。需要手机接入时可[启用 Tailscale 私网入口](docs/gsq325.md#客户端)。部署、切换和内存估算见 [GSQ 3.25 使用说明](docs/gsq325.md)。执行 `bash serina.sh gsq-status` 查看实际在线后端和窗口。服务正在运行时，可直接切换引擎。切换会校验文件、等待空闲、短暂重启并验证回答。地址、密钥和模型名 `serina` 保持不变。

```bash
bash serina.sh fast-enable # 原生 GSQ，256 个专家全部常驻，后端标识 gsq-fast
bash serina.sh api-test --speed  # 测量三组 384 词元的流式响应
bash serina.sh arc-enable  # 原生 GSQ 低显存模式，后端标识 gsq-arc
bash serina.sh gsq-status
bash serina.sh gsq-enable  # 切回 Vulkan，后端标识 gsq325
```

原生版支持纯文本单会话、流式响应、多轮消息、思考开关和预算。高速模式用更多显存换取更高的生成速度。高速模式在 GPU 上保留前 80K 词元的注意力缓存，默认每批最多读入 256 个词元。可用 `bash serina.sh xmx-on` 试用最多 1,024 个词元的长提示混合精度加速，可能改变长文回答。`bash serina.sh xmx-off` 恢复原精度。超过 80K 后转入主机内存，速度会下降。首次读取长文可能超过一分钟。追问或在读入期间断线重试时，客户端仍需提交完整对话，服务会复用匹配的历史。详见[本机测试](docs/Qwen4Exp_A770.md#native-gsq-generation-on-the-a770)。原生 GSQ 与 NF4 默认都按每秒 60 词元控制生成速度，思考与正文共用额度。

## NF4 日常使用

默认保留一个可转入系统内存的空闲会话，短问答或标题生成后可继续使用长文缓存。手机端不需要更改地址或密钥。256K 下，第二份 INT8 KV 主存缓存约占 2.54 GiB。设置 `AILA_Q4E_TWO_CHAT_CACHE=0` 可退回单缓存。512K 需要显式设置，默认使用单缓存，详见[窗口与工具设置](docs/phone.md#输出长度)。

在已运行的旧版服务上先执行 `bash serina.sh api-build` 和 `bash serina.sh api` 更新二进制和用户服务，再执行 `bash serina.sh nf4-enable` 切换到 NF4。用 `bash serina.sh gsq-status` 核对在线模型为 `qwen4exp_nf4`、窗口为 `262144`。

手机和桌面客户端共用同一个 OpenAI 兼容接口。将 `SERVER_TAILSCALE_IP` 换成推理电脑上运行 `tailscale ip -4` 得到的地址。保持电脑开机、唤醒，远程设备接入同一 Tailscale 网络即可。已有客户端沿用旧密钥，不需要重复启动服务。

| 设置 | 值 |
| --- | --- |
| Base URL | `http://SERVER_TAILSCALE_IP:8787/v1` |
| 协议和模型 ID | OpenAI Chat Completions，`serina` |
| 上下文 | 256K（262144 词元） |
| 最大输出 | 可省略，或填 262144。每轮按实际剩余空间收缩 |
| 生成速度 | 目标每秒 60 词元 |
| 本机备用地址 | `http://127.0.0.1:8787/v1` |

新设备需要密钥时，在项目目录用 `bash serina.sh api-key` 私下查看。服务没有公网入口。详见[客户端设置和排查](docs/phone.md)、[NF4 服务实测](docs/Qwen4Exp_A770.md#serina-nf4-service-on-the-a770)和[双卡选型](docs/dual-arc.md)。

## 服务维护

安装脚本用 systemd 用户服务 `serina-api.service` 管理进程，重复执行 `bash serina.sh api` 不会再加载一份模型。安装时启用当前用户的 linger，让用户服务可以在登录前启动、注销后继续运行，这项设置也适用于该账号的其他已启用用户服务。模型和缓存常驻显存，待机时不会持续生成。

在运行 Serina 的电脑上用安装服务的账号执行以下命令，无需 sudo。`systemctl` 和 `journalctl` 可在任意目录使用，`bash serina.sh` 需在项目目录运行。只执行需要的一行即可。

| 维护操作 | 命令 |
| --- | --- |
| 停止服务并释放模型显存，保留自启设置 | `systemctl --user stop serina-api` |
| 启动服务，保留自启设置 | `systemctl --user start serina-api` |
| 重启并重新加载模型 | `systemctl --user restart serina-api` |
| 查看状态 | `systemctl --user status serina-api --no-pager` |
| 查询开机自启 | `systemctl --user is-enabled serina-api` |
| 关闭本服务开机自启并停止 | `systemctl --user disable --now serina-api` |
| 恢复开机自启并立即启动 | `systemctl --user enable --now serina-api` |
| 查看最近日志 | `journalctl --user -u serina-api -n 40 --no-pager` |
| 实时查看日志，按 Ctrl+C 结束查看 | `journalctl --user -u serina-api -f` |
| 测试连接与网页跨域 | `bash serina.sh api-doctor` |
| 验证本机普通及流式对话 | `bash serina.sh api-test` |

手动停止后服务会保持停止，直到手动启动或下次按自启设置启动。停止和重启会中断正在生成的回答并释放缓存，模型文件和 API 密钥会保留。

## 独占显卡的命令行模式

运行独立的命令行聊天或基准测试前，请先停止服务，结束后恢复服务。普通 API 使用无需执行这些命令。

```bash
systemctl --user stop serina-api
bash serina.sh chat
systemctl --user start serina-api
```

输入一行问题后按回车。`/clear` 清空对话，`/quit` 退出。单次调用可将 JSON 通过标准输入传给 `bash serina.sh ask`。日志写到标准错误，回答写到标准输出。

## 从头部署 NF4

宿主需要可用的 i915、渲染节点权限、Nix 和 `<nixpkgs>`、Bash、Python 3.11 以上、curl、Git、GNU tar、xz、flock 和 coreutils。运行时用 Nix 的 buildFHSEnv 提供传统 Linux 目录布局，需要可用的用户命名空间。项目没有改动宿主显卡驱动或系统电源设置。

```bash
bash serina.sh env
bash serina.sh probe
bash serina.sh build
bash serina.sh test
bash serina.sh fetch
bash serina.sh verify
bash serina.sh smoke
bash serina.sh check
bash serina.sh api-build
bash serina.sh api
```

- `env` 根据 [arc.nix](tools/arc.nix) 构造环境，将 [Intel 软件包清单](tools/intel.lock) 中的 13 个安装包校验并解压到 `.local/opt`。这个环境能访问宿主文件和网络。Nix 依赖版本随本机 nixpkgs 变化。[Containerfile](containers/Containerfile) 仅用于复现上游版本，不能用它编译这个 fork。
- `probe` 应列出 Level Zero A770。本机是 `0000:03:00.0`，设备选择器为 `level_zero:0`。如设备顺序发生变化，核对 `SERINA_PCI` 与 `ONEAPI_DEVICE_SELECTOR`。
- `build` 读取本仓库源码并获取固定版本的 Aurex，针对 DG2 预编译，默认并行 3 个任务，`SERINA_JOBS` 可调整。`test` 构建并运行聊天解析、BNB NF4 线性层、Qwen4 GPU 算子三组测试。
- `fetch` 从魔搭[固定修订](https://www.modelscope.cn/api/v1/models/Blackwood416/Qwen4-35B-A3B-BNB-NF4/repo/files?Recursive=true&Revision=0bec574add582665cf9178a23bf3840136a170ad)下载 33 个权重分片及 11 个配套文件，共 33.68 GB。默认 8 路并发，支持 `SERINA_DOWNLOAD_JOBS`。中断后用同一命令续传 `.part`。另开终端执行 `bash serina.sh status` 可以查看进度和 10 秒速度估算。
- 可选的 [DFlash 2](https://www.modelscope.cn/models/RadixArk/Qwen4-35B-A3B-Dflash2) 辅助模型通过 `bash serina.sh fetch-draft` 获取。它占 790 MB，放在 `models/draft`。命令行默认使用内置多词预测，常驻 NF4 API 采用常规逐词生成。
- 模型默认放在 `models/weights`。已有同版文件时，可先设置 `export SERINA_MODEL_DIR="/已有模型目录"`，跳过下载。`verify` 按 [SHA-256 清单](models/qwen4-nf4.sha256) 逐文件核对，若辅助模型已下载，会一并校验。成功时没有输出。启动时只核对所选模型文件长度。
- `smoke` 的算术题应答 42。`check` 依次检查算术、中文提取、多轮记忆和长文本检索。预期依次为 63、周六和北厅、周三、KJ-7826。两者都要核对实际回答，进程退出码只反映运行状态。

部署常驻 API 还需要 systemd 用户管理器、loginctl、iproute2 和 Tailscale。`api-build` 同时准备共享 Python 网关，NF4 无需安装 Vulkan 引擎或下载 GGUF。首次部署只监听本机。需要手机访问时，安装后在项目目录执行 `touch .local/api/gsq-tailscale`。这个开关由所有后端共用。首次安装后不需要再登录电脑启动 API。

## 命令行参数

| 环境变量 | 默认 | 作用 |
| --- | ---: | --- |
| `SERINA_TPS` | 60 | 每秒目标生成词元数。0 取消限制。实际速度可能较低。此设置不限制硬件功率 |
| `SERINA_ACCEL` | mtp | `mtp` 内置多词预测，`plain` 常规逐词生成，`dflash2` 用可选辅助模型 |
| `SERINA_API_CONTEXT` | 262144 | NF4 API 的总窗口，可设为 32768、65536、131072、262144，另支持实验性 524288 |
| `SERINA_API_CHUNK` | 8192 | NF4 API 每批输入上限，可设为 1 到 8192 |
| `SERINA_CONTEXT` | 4096 | 提示、历史和回答共用的上下文长度 |
| `SERINA_CHUNK` | 4096 | 预填充最大分块 |
| `SERINA_THREADS` | 8 | CPU 处理专家计算的线程上限 |
| `SERINA_RELEASE_CACHE` | 1 | 权重载入后，向 Linux 建议释放第 12–15 号分片的文件缓存。设为 0 可保留缓存 |

`SERINA_TPS` 在推理循环中控制已接受词元的节奏，首词元立即放行，预测产生的小批量词元允许短时波动。保留视觉编码器，默认贪心解码，思考预算为 0。大表使用文件映射与预取，存放在主存中的专家使用 SYCL 主机内存。

## 测试与监控

```bash
python3 -I tools/measure.py daily bash serina.sh soak
SERINA_TPS=0 python3 -I tools/measure.py uncapped bash serina.sh soak
python3 -I tools/plot.py uncapped daily > .local/comparison.svg
```

每次换一个记录名。请按顺序测试，避免同时加载两份模型。`speed` 在同一进程中预热后生成 3 段中文，每次清空历史，默认最多 384 词元。`soak` 重复这组输入 6 次。比较加速方式时，对各组都设置 `SERINA_TPS=0`，保持其他参数相同。

`bench` 是引擎合成测试，固定使用常规解码并关闭限速。预热 1 轮，再分别测 3 轮提示处理和逐词生成，目标为 512 个输入词元、128 个输出词元。此命令不代表日常档速度。

[采样工具](tools/measure.py) 默认每 250 毫秒记录一次，将 `stdout`、`stderr`、`samples.csv`、`summary.json` 放入 `.local/results/记录名/`。三元组依次为最小、平均和最大值。`all` 包含启动和加载，`bench` 由基准计时开始日志划分，含每次生成前的输入处理，`chat` 按输入处理和生成完成日志划分。短回答可能不足一个采样间隔。

- 显存和引擎忙碌时间来自进程的 DRM fdinfo。CPU 用量为进程树消耗的逻辑核数。RSS 含文件映射，可结合全机可用内存和交换空间判断压力。
- GPU 温度和功耗来自 i915 hwmon。瓦数按 GPU 能量计差分计算，包含设备本身待机消耗。CPU 温度来自 k10temp。当前用户无法读取 CPU 封装能量，整机功耗未知。
- 仅经采样工具运行时，GPU 达到 85°C、CPU 达到 96°C、GPU 报告热限频、可用内存低于 1250 MiB、交换空间新增超过 1 GiB 或运行超过 900 秒都会中止该次测试。这些是项目自定的实验保护值。

## 本机环境与参数

本机为 NixOS 26.05、Linux 7.2.6、Ryzen 9 9955HX（16 核 32 线程）、30.5 GiB 内存和 NVMe。AMD 核显负责显示，A770 由 i915 管理，查询到本地显存 16,288 MiB。项目环境中使用 IntelLLVM 2026.2.1、Intel Compute Runtime 26.18.38308.1 和 Level Zero。详见[引擎调研](docs/engines.md)。

模型启动失败时先看 `probe` 和 `verify`，再查标准错误日志。出现内存不足时先关掉其他模型实例，保留 PLE 文件映射，尝试缩小预填充分块。
