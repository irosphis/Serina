# 连接 Serina API

NF4 模式下，手机、电脑和网页共用同一个 OpenAI 兼容 API。启用自启后，服务端开机自动加载模型，保持电脑开机、联网和唤醒即可。远程设备需要能通过 [Tailscale 私有网络](https://tailscale.com/docs/how-to/quickstart)访问它。无需 SSH 登录或切换服务模式。

NF4 和 GSQ 3.25 共用一个网关。启用 [Tailscale 私网入口](gsq325.md#客户端)后可直接沿用下面的手机地址、密钥和模型 ID。两者默认窗口均为 256K，切换后可用 `bash serina.sh gsq-status` 核对。

## 接口

将 `SERVER_TAILSCALE_IP` 替换为推理电脑上运行 `tailscale ip -4` 得到的地址。`PHONE_TAILSCALE_IP` 指手机在同一私网中的地址。以下命令和网址中的占位符都需要替换。

- Base URL 为 `http://SERVER_TAILSCALE_IP:8787/v1`，模型 ID 为 `serina`。若更换 Tailscale 地址，请用新地址替换 IP。
- 服务端本机也可访问 `http://127.0.0.1:8787/v1`。两个地址共用一份模型、一个推理槽位和同一密钥。
- 新设备需要密钥时，在项目目录执行 `bash serina.sh api-key`，私下复制整行。密钥保存在 `.local/api/key`，权限为 600，已排除在版本控制之外。不要把密钥放进网址或聊天记录。
- 服务由 systemd 管理。首次加载一般需要十几秒。若启动时未分配 Tailscale IPv4，先开放本机访问，检测到私网地址后，网关会自动添加监听，保留已加载的模型和缓存。详见[服务维护](../README.md#服务维护)。

## 手机端

1. 手机连入与电脑相同的 Tailscale 网络，确保网络策略允许手机到电脑的 TCP 8787。手机可以使用移动数据。
2. 在 DSH Go 选用手机本机引擎，进入 **设置 → 模型 → 添加渠道**。渠道保存在当前引擎上。若选用远程引擎，连接和密钥都由远程引擎处理。
3. 按表填写，点 **获取模型** 并选中 `serina`。若模型列表为空，检查连接后再尝试手动添加该 ID。保存并在新对话中切换到该模型。

| 字段 | 本机建议值 |
| --- | --- |
| 渠道名称 | Serina |
| 兼容协议 | OpenAI（Chat Completions） |
| Base URL | `http://SERVER_TAILSCALE_IP:8787/v1`，各设备共用 |
| API Key | 复制 `api-key` 输出的整行密钥，输入框里不加 Bearer 前缀 |
| 模型 ID | `serina` |
| 上下文长度 | 256K（262144） |
| 最大输出 | 可省略或按上方窗口填写，实际按本轮剩余空间分配 |
| 输入类型 | 文本 |
| 思考 | 可打开并勾选 low、high、xhigh，在对话里选择档位或不思考 |
| 流式响应 | 开启 |

参见 [DSH Go 的模型与渠道指南](https://github.com/ccch1mneyyy/dsh-Go/blob/main/docs/guide/zh/02-models.md)。地址填到 `/v1` 即可。手机中的 `127.0.0.1` 指向手机自己。服务提供 `GET /v1/models` 和 `POST /v1/chat/completions`，支持普通 JSON、多轮消息和 SSE。请选择 OpenAI 兼容协议，不使用 Responses 接口。

### 长对话超时

在 NF4 和 `gsq-fast` 下，首次处理长文或一大批搜索结果可能需要几分钟。建议保持流式响应。NF4 在等待期间约每 10 秒发送一次 SSE 保活注释。若客户端有总耗时限制，保活消息无法延长总时限。接近满窗的对话建议将总超时调至 10 分钟。

若读入期间断线，请保留原历史、工具定义和同一个用户标识，原样重试。可从最近完成的缓存块继续处理。本机对 47,856 词元请求在第 6 秒断开后，重试复用了 16,384 个词元，用 16.31 秒完成。先插入另一段对话或改动开头的指令可能导致重算。出现 429 时，等上一条请求结束后再试。首字时间和缓存命中示例见[NF4 服务实测](Qwen4Exp_A770.md#serina-nf4-service-on-the-a770)和[GSQ 长文实测](Qwen4Exp_A770.md#grouped-prompt-measurements-on-the-80k-build)。

## NF4 和原生 GSQ 的工具与搜索

使用 NF4、`gsq-fast` 或 `gsq-arc` 时，原有的模型配置可以继续用。直接发送 `联网搜索：Intel Arc A770 16GB 官方规格` 或 `/search Intel Arc A770 16GB` 即可让 Serina 搜索并在回答后附上来源链接，无需添加插件。请勿在搜索词中放入密钥或私人信息。搜索词会交给 Yahoo，失败时尝试 Yandex。

客户端已有工具时，开启模型的工具调用功能即可。客户端负责执行获准的工具并回传结果。如果还要让模型自行选择何时用 Serina 搜索，可以在支持 MCP 的客户端新增一个服务器。[DSH Go 新版](https://github.com/ccch1mneyyy/dsh-Go/releases)的入口在「插件 → 连接器与 MCP」。

| MCP 字段 | 值 |
| --- | --- |
| 名称 | Serina 搜索 |
| 传输 | Streamable HTTP |
| URL | `http://SERVER_TAILSCALE_IP:8787/mcp` |
| 鉴权 | 选 Bearer 时填原 API 密钥。若只有自定义请求头，填 `Authorization`，值为 `Bearer <原密钥>` |
| 工具 | `web_search` |

MCP 地址单独填写，聊天地址仍以 `/v1` 结尾。授权模型自动使用搜索时，请留意它生成的关键词可能包含对话中的信息。详见[工具与搜索接口](gsq325.md#工具与搜索接口)。

## Chatbox 网页版

服务允许浏览器来源 `https://web.chatboxai.app` 跨域读取响应，仍要求 Bearer 密钥。只在信任该网站时将密钥填进去。

在 Chatbox 选 OpenAI API Compatible。API Host 填上述 Base URL，包括 `/v1`。API Path 填 `/chat/completions`，模型名为 `serina`。保持 Improve Network Compatibility 关闭，避免向外部中继发送私网请求。参见 [Chatbox 的网络请求说明](https://github.com/chatboxai/chatbox/blob/main/docs/technical/provider-networking.md)。

在 Windows 的 PowerShell 中可以直接验证电脑间的网络，命令不包含密钥。

```powershell
curl.exe --noproxy "*" --connect-timeout 5 -i http://SERVER_TAILSCALE_IP:8787/v1/models
```

正常会返回 401。如果直连返回 401 但浏览器打开同一地址超时，请检查系统代理、浏览器代理和自动升级 HTTPS 的设置。将 `SERVER_TAILSCALE_IP` 加入代理直连列表。浏览器询问时为 Chatbox 允许本地网络访问。若浏览器仍阻止 HTTPS 页面访问 HTTP 接口，可改用桌面客户端。无需关闭浏览器安全保护。

## 输出长度

若之前手动设置了 4096，请在客户端调整最大输出。DSH Go 的默认最大输出为 32K，留空可能仍会使用这个值。

默认总窗口为 256K。系统提示、工具、聊天模板、历史、当前输入合计占用 100K 时，本轮思考和正文最多共用 156K。模型答完会提前结束。调高最大输出不会强制写满，长回答会延长显卡运行时间。默认速度仍约为每秒 60 个词元。

直接调用 API 时，省略 `max_tokens` 和 `max_completion_tokens` 就能使用剩余空间。两者最多传一个，取值为 1 到当前上下文长度之间的整数。服务端会取请求值和实际剩余空间中的较小值。输入已占满窗口时需缩短历史或新开对话。看到 `finish_reason: "length"` 表示已用完本轮额度。

## 对话缓存和工具调用

在同一客户端继续长文时，请保持历史、工具定义和 `user` 值一致。网关用 `user` 的摘要隔离缓存。切换用户、改写前文或缓存被淘汰都可能导致重新读入。缓存不写入磁盘，重启后失效。并发请求仍会返回 429。

NF4 支持从结尾完整的 XML 工具块恢复缺失的参数结束标签。参数名需已声明、不能重复，且须满足必填字段和基本类型检查。首个参数的流式输出可能等到参数闭合。只有明确要求调用工具（`required` 或指定函数）且模型自然停止时，才尝试从未闭合的思考末尾恢复工具调用。`auto` 模式下思考文本不会触发该恢复。若要关闭恢复逻辑，可设置 `SERINA_TOOL_RECOVERY=0`。客户端仍负责执行前确认和权限控制。

## NF4 256K 实测

更新后，同一张 A770 在 260,086 词元的合成文档里按顺序找回了三处验收码，首字用时 149.90 秒。追问复用了 260,104 个词元，首字用时 0.89 秒。保持流式响应并使用较长的请求超时。性能和机器占用见[实测说明](Qwen4Exp_A770.md#serina-nf4-service-on-the-a770)。

## 按需开启 512K

在 32 GiB 内存的单卡电脑上，日常建议保留 256K 双缓存。只在需要超长输入时切换。先确认当前后端为 NF4，再执行 `systemctl --user edit serina-api`，在编辑区加入以下两行。

```ini
[Service]
Environment=SERINA_API_CONTEXT=524288
```

保存后，已运行的服务可以执行 `systemctl --user restart serina-api`。暂停期间可以等下次手动启动时生效。客户端的上下文长度同步改成 524288。此设置默认只保留一份缓存，跳过视觉编码器。要恢复 256K，删除这条环境变量并在下次启动后同步修改客户端。

本机实测 518,667 词元的合成文档首次等待 356.48 秒，收到 35 次保活，三个验收码顺序正确。追问复用了 518,685 个词元，首字等待 1.42 秒。首次处理长文前请确认客户端允许至少 10 分钟总耗时。可用 `python3 -I tools/check-long.py --512k` 复测。

## 早期 128K 测试

2026-12-15，A770 16 GB，30.5 GiB 系统内存，单个 AilaWorker。接口报告 131,072 词元上下文。采用 INT8 KV 缓存，初始驻留 16,384 个词元，其余按需调入，单会话的主机 KV 缓存预算为 1,300 MiB。主模型仍是 Qwen4-35B-A3B BNB NF4。

| 输入长度，含聊天模板 | 已加载后的首字等待 | 结果 |
| ---: | ---: | --- |
| 7,829 词元 | 4.55 秒 | 正确提取 3 个验收码 |
| 31,439 词元 | 18.60 秒 | 正确提取 3 个验收码 |
| 125,325 词元 | 92.42 秒 | 正确提取 3 个验收码 |
| 125,367 词元，接上条追问 | 1.31 秒 | 正确回答开头的档案编号 4687 |

前 3 个请求从不同的合成库存记录中检索信息，服务日志均显示未复用缓存。最后一次追问在同一个服务进程里保留了完整的对话前缀，复用 125,343 词元。更换系统提示、工具列表、重启服务或插入其他会话都可能降低复用率。这些结果只验证这几组输入和接近上限时的检索能力。

125,325 词元请求期间，按 HTTP 日志时间对齐约 250 ms 一次的采样，GPU 最高 67°C，平均功耗约 146 W，显存峰值约 14.0 GiB，CPU 最高 42.5°C，系统可用内存最低约 19 GiB。没有检测到热限频。处理输入需要时间，短提示下 192 词元的流式输出实测约 59.2 词元/秒。原始数据位于 `.local/results/api128/` 和 `.local/logs/long-test.log`。

服务端四组测试、本机普通和流式请求、多轮追问、错误密钥拒绝、管理界面关闭、并发启动保护及正常退出已验证。电脑可以绑定当前 Tailscale 地址，尚未从实体手机发起请求。没有修改系统防火墙或开放公网端口。

2026-12-15 切换为常驻服务后，测试中主进程接到终止信号，约 22 秒后模型重新就绪。加载模型后空闲时显存约 12.9 GiB。短时采样中卸载模型和模型空闲时 GPU 功耗均约 37 W，采样各约 6.5 秒，不能据此推算全天耗电量。记录在 `.local/logs/api-service-recovery.json`。

## 连接排查

在项目目录运行 `bash serina.sh api-doctor`，查看本机 API 状态、测试网址和手机地址。再运行 `bash serina.sh api-doctor PHONE_TAILSCALE_IP`，将示例地址换成手机自己的 Tailscale IPv4。检查不会读取密钥、重启服务或修改网络设置。

1. 如果基础探测成功，WireGuard 隧道探测超时，先在手机的系统 VPN 设置确认当前连接为 Tailscale。若手机上的 Clash 或其他应用正在使用 VPN 模式，先暂停它，再重新连接 Tailscale。可切换一次 Wi-Fi 与移动数据复测。参见 [Android VPN 限制](https://tailscale.com/docs/reference/faq/other-vpns)和 [Tailscale 分层排查](https://tailscale.com/docs/reference/troubleshooting/network-configuration/tcp-connection-two-devices)。
2. 打开 Tailscale，点头像，检查[按应用分流](https://tailscale.com/docs/features/client/android-app-split-tunneling)。确认浏览器与 DSH Go 都能使用 Tailscale。访问电脑的 Tailscale 地址无需选择出口节点。
3. 电脑发起的探测无法验证手机到 API 的实际请求。用手机浏览器完成下面的测试。若只有 DSH Go 失败，先核对使用的引擎、Base URL 与鉴权设置。

- 在已连 Tailscale 的手机浏览器访问 `http://SERVER_TAILSCALE_IP:8787/v1/models`。未带密钥时返回 401 或 `invalid_api_key` 表示已能到达服务。回到 DSH Go 用密钥测试连接。
- 超时先检查两端 Tailscale、电脑是否已唤醒、服务状态是否为 `active`，以及手机代理是否拦截私网地址。仍超时再查 Tailscale 访问策略和主机防火墙的 tailscale0 入站规则。无需做路由器端口转发。
- 401 表示密钥缺失或不一致，503 常见于加载期间。404 时检查是否选择了 OpenAI 协议，是否重复添加 `/v1` 或手填了完整聊天路径。若服务提示超出上下文或生成限制，检查手机的上下文与最大输出是否超过服务端窗口，以及历史是否已占满空间。
- 这是 Tailscale 私网内的 HTTP 服务，未配置公网 HTTPS。若客户端强制要求 HTTPS，需另配私网 HTTPS 入口。不要将此 HTTP 端口公开映射出去。
- 同时只开放一个推理槽位。长文、后台标题生成和其他任务可能遇到 429，请稍后再试。系统提示、工具描述、历史、当前输入和本轮输出共用上下文预算。

## 本机验证和重建

运行 `bash serina.sh api-test` 测试鉴权、模型列表、普通聊天、多轮追问和流式输出。`python3 -I tools/check-long.py` 验证至约 125K 输入。`python3 -I tools/check-long.py --256k` 使用约 260,000 词元的模拟库存记录核对三处验收码和一次追问。请在服务空闲时执行。

新环境中先按[项目说明](../README.md#从头部署-nf4)构建主程序并准备同一批权重。`bash serina.sh api-build` 从当前仓库直接构建 AilaWorker 和 AilaServer 并运行服务端测试。然后执行一次 `bash serina.sh api` 安装和启用用户服务。重建已在运行的程序后，用 `systemctl --user restart serina-api` 切换到新版本。详见 [Aila Linux 上游说明](https://github.com/Blackwood416/Aila/blob/0.4.1/docs/Linux-chat-server.md)。

NF4 API 默认同时生成一条回答，可保留两段对话缓存。采用常规逐词生成、8 个 CPU 专家线程、8192 词元输入分块、约 60 词元/秒。可通过 `systemctl --user edit serina-api` 在 `[Service]` 下设置 `Environment=SERINA_API_CONTEXT=65536` 等持久参数，支持 32768、65536、131072 和 262144。实验性 524288 仅适用于 NF4，默认单缓存，跳过视觉编码器，单份 INT8 KV 主存约 5.08 GiB。重启服务后同步调整客户端的上下文和最大输出。WebUI 与管理路由已禁用，模型、聊天和 MCP 接口均要求密钥。
