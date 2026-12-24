# Project Serina

Run [Qwen4-35B-A3B BNB NF4](https://www.modelscope.cn/models/Blackwood416/Qwen4-35B-A3B-BNB-NF4) on a single Intel Arc A770 16 GB under NixOS. Serina serves an OpenAI-compatible API for desktop and mobile clients with streaming, function calls, optional web search, and MCP.

The default service accepts one request at a time, keeps up to two conversation prefixes, and caps generation at 60 tokens/s. It uses a 256K context window. A single-cache 512K configuration and [3.25-bit GSQ backends](docs/gsq325.md) are also available.

[Install NF4](#install-nf4) · [Connect a client](docs/phone.md) · [Manage the service](#manage-the-service) · [Measurements](docs/Qwen4Exp_A770.md#serina-nf4-service-on-the-a770) · [License](#license-and-attribution)

## Install NF4

The reference host has an Arc A770 with 16 GB of VRAM, a Ryzen 9 9955HX, 30.5 GiB of usable RAM, and NVMe storage. The integrated GPU drives the display. See [hardware and engine notes](docs/engines.md) and [dual-card planning](docs/dual-arc.md).

You need a working i915 driver, read/write access to the render node, Nix with `<nixpkgs>`, user namespaces, Bash, Python 3.11 or newer, Git, curl, GNU tar, xz, flock, and coreutils. The service also needs a systemd user manager and loginctl. Install iproute2 and Tailscale for remote access.

### 1. Get the source and check the GPU

```bash
git clone https://github.com/irosphis/Serina.git
cd Serina
bash serina.sh env
bash serina.sh probe
```

The launcher uses [Nix buildFHSEnv](tools/arc.nix) and verifies 13 [Intel packages](tools/intel.lock) before extracting them to `.local/opt`. This environment can access the host filesystem and network. It leaves the host driver and power settings unchanged. Nix package versions depend on your local nixpkgs. The [upstream container recipe](containers/Containerfile) targets the original Aila build.

Look for the A770 in the Level Zero devices. The reference machine uses PCI address `0000:03:00.0` and selector `level_zero:0`. If your layout differs, check `SERINA_PCI` and `ONEAPI_DEVICE_SELECTOR` before building or starting the service.

### 2. Build and download the weights

```bash
bash serina.sh build
bash serina.sh test
bash serina.sh fetch
bash serina.sh verify
```

The build compiles for DG2 with three parallel jobs by default. Set `SERINA_JOBS` to change this. The quick tests cover chat parsing, NF4 linear operations, and Qwen4 GPU kernels.

The [pinned ModelScope revision](https://www.modelscope.cn/api/v1/models/Blackwood416/Qwen4-35B-A3B-BNB-NF4/repo/files?Recursive=true&Revision=0bec574add582665cf9178a23bf3840136a170ad) contains 33 weight shards and 11 supporting files, about 33.68 GB in total. Allow additional space for the toolchain and build outputs.

- Run `bash serina.sh status` in another terminal to see progress and a ten-second speed estimate. The downloader defaults to eight jobs. Set `SERINA_DOWNLOAD_JOBS` to adjust it.
- Repeat `fetch` to resume incomplete downloads. To reuse an existing copy, export `SERINA_MODEL_DIR=/path/to/model` and skip the download. For the systemd service, set the same variable in the unit environment or keep the default `models/weights` location.
- `verify` checks every file against the [SHA-256 manifest](models/qwen4-nf4.sha256) and checks the optional draft if present. Success is silent. Normal startup checks file sizes.

### 3. Check inference and install the API

```bash
bash serina.sh smoke
bash serina.sh check
bash serina.sh api-build
bash serina.sh api
bash serina.sh api-test
```

Inspect the answers as well as the exit codes. The smoke test should return `42`. The four checks cover arithmetic, extraction, follow-up memory, and retrieval. Expect `63`, `Saturday, North Hall`, `Wednesday`, and `KJ-7826` in that order.

`api-build` prepares the Python gateway, Worker, and HTTP server. NF4 does not require the Vulkan engine or GGUF files. `api` installs and enables the user service. The first launch generates a private API key. The service survives SSH logout. Repeating the install command reuses the same service.

## Connect a client

Start with the loopback URL on the inference host. To enable remote access over your Tailscale network, run `touch .local/api/gsq-tailscale` after installation. This switch applies to every backend. Replace `SERVER_TAILSCALE_IP` with the host address from `tailscale ip -4`.

| Setting | Value |
| --- | --- |
| Local base URL | `http://127.0.0.1:8787/v1` |
| Private network base URL | `http://SERVER_TAILSCALE_IP:8787/v1` |
| Protocol | OpenAI Chat Completions |
| Model ID | `serina` |
| API key | Run `bash serina.sh api-key` privately on the host |
| Context window | 262,144 tokens by default |
| Maximum output | Omit the limit or request the window size. The server uses the available space. |

Keep the host awake. Clients share the same model and key. The gateway listens on loopback and, when enabled, the private address. See the [client guide](docs/phone.md) for authentication, browser access, tool calls, and connectivity checks.

At 256K the second INT8 KV mirror uses about 2.54 GiB of host RAM. This lets a short request, such as title generation, leave a long conversation cached. Set `AILA_Q4E_TWO_CHAT_CACHE=0` to use one cache. The [experimental 512K setting](docs/phone.md#use-a-512k-window) defaults to one cache.

## Manage the service

Run systemd commands as the account that installed Serina. They work from any directory without sudo. The installer enables user lingering when permitted, so enabled user services can start before login and continue after logout. This affects other enabled services for the same account.

| Action | Command |
| --- | --- |
| Stop and release GPU memory | `systemctl --user stop serina-api` |
| Start without changing the boot setting | `systemctl --user start serina-api` |
| Reload the model | `systemctl --user restart serina-api` |
| Show status | `systemctl --user status serina-api --no-pager` |
| Check startup at boot | `systemctl --user is-enabled serina-api` |
| Stop and disable startup at boot | `systemctl --user disable --now serina-api` |
| Start and enable startup at boot | `systemctl --user enable --now serina-api` |
| Read recent logs | `journalctl --user -u serina-api -n 40 --no-pager` |
| Follow logs | `journalctl --user -u serina-api -f` |
| Check connectivity and CORS from the project directory | `bash serina.sh api-doctor` |
| Check regular and streaming replies | `bash serina.sh api-test` |

Stopping or restarting interrupts active requests and clears cached conversations. It preserves the weights and key. While idle, the service holds model memory without generating tokens.

To update an older installation, run `bash serina.sh api-build` and `bash serina.sh api`. To switch a running GSQ service back to NF4, run `bash serina.sh nf4-enable`. Check the active backend and window with `bash serina.sh gsq-status`.

## Use the CLI

Stop the service before a standalone chat or benchmark so the A770 has room for the model. Restart the service afterwards if you want it running.

```bash
systemctl --user stop serina-api
bash serina.sh chat
systemctl --user start serina-api
```

Enter one prompt per line. Use `/clear` to start a new conversation and `/quit` to exit. For a single request, pipe a JSON message object to `bash serina.sh ask`. The answer goes to stdout and diagnostics go to stderr.

The CLI defaults to greedy decoding, a zero reasoning budget, and built-in multi-token prediction. The NF4 API uses ordinary decoding. To try [DFlash 2](https://www.modelscope.cn/models/RadixArk/Qwen4-35B-A3B-Dflash2) from the CLI, download the 790 MB draft with `bash serina.sh fetch-draft` and set `SERINA_ACCEL=dflash2`.

| Variable | Default | Purpose |
| --- | ---: | --- |
| `SERINA_TPS` | 60 | Target accepted tokens/s. Set 0 for uncapped output. |
| `SERINA_ACCEL` | mtp | CLI mode, one of `plain`, `mtp` or `dflash2` |
| `SERINA_API_CONTEXT` | 262144 | NF4 window. Supports 32768, 65536, 131072, 262144 and experimental 524288. |
| `SERINA_API_CHUNK` | 8192 | Maximum input rows per API prefill step, from 1 to 8192 |
| `SERINA_CONTEXT` | 4096 | CLI window shared by prompt, history, and reply |
| `SERINA_CHUNK` | 4096 | Maximum CLI prefill chunk |
| `SERINA_THREADS` | 8 | CPU thread limit for expert computation |
| `SERINA_RELEASE_CACHE` | 1 | Ask Linux to reclaim cached pages for shards 12–15 after loading. Set 0 to retain them. |

Pacing releases the first token immediately. Speculative batches can cause brief variations. The setting controls output speed and leaves the hardware power limit unchanged. The launcher memory-maps and prefetches the large table and uses SYCL host memory for CPU experts. See [environment variables](docs/Environment_Variables.md#serina-native-launcher) for all controls.

## Build and verify changes

Serina builds the sources in `src/`, `include/`, and `tests/` with [Aurex d04b203](https://github.com/Blackwood416/Aurex/commit/d04b20324dc886a540a3b6543ec4f28658764ea1) and applies the [IQ, QSA and GDN patch](tools/aurex/iq.patch) automatically. These commands leave the installed service alone.

```bash
bash serina.sh build
bash serina.sh test-cpu
bash serina.sh api-build
```

The CLI and Worker live under `.local/native/build`. The server lives under `.local/native/http`. Its tests must pass before the build writes `.verified`. Older installations can use their previous binaries until the first verified native build. The build does not use `.local/src/Aila`.

- `bash serina.sh test-native` runs the GPU operators and Qwen4Exp suites. Stop the API before using `--with-dflash2`. This option requires complete target and draft directories. See [acceptance criteria](docs/Qwen4Exp_A770.md#nf4-and-dflash2-verification).
- `bash serina.sh test-pp` loads the 35B model twice in sequence to compare one and two logical stages on one A770. See [dual-card verification](docs/dual-arc.md).
- If startup fails, run `probe` and `verify` and inspect stderr. For memory pressure, stop other inference instances, keep PLE file-backed, and try a smaller prefill chunk.

## Alternative GSQ backends

The [GSQ guide](docs/gsq325.md) covers the two weight shards, 256K window, and backend switches. Switching waits for an idle worker, checks files, restarts briefly, and verifies the response. The client URL, key, and model ID stay the same.

| Command after setup | Purpose |
| --- | --- |
| `bash serina.sh gsq-check --layer 39` | Sample 13 formats, n-grams, eight routed experts and the shared expert on the CPU. Layers 0–39 are supported, with 0 as the default. |
| `bash serina.sh gsq-verify` | Verify both complete shards |
| `bash serina.sh test-aurex` | Run GPU operator tests |
| `bash serina.sh gsq-arc` | Check routing, expert computation and cache swaps for 40 main layers and the MTP draft layer, one layer at a time |
| `bash serina.sh gsq-arc --layer 0 --bench` | Benchmark one layer. Its latency does not predict end-to-end speed. |
| `bash serina.sh fast-enable` | Use the resident native backend, `gsq-fast` |
| `bash serina.sh arc-enable` | Use the lower-VRAM native backend, `gsq-arc` |
| `bash serina.sh gsq-enable` | Switch to the Vulkan backend, `gsq325` |

The resident backend keeps all 256 experts per layer on the GPU. It processes up to 256 prompt rows per batch and caches the first 80K tokens of attention on the GPU. Longer conversations use slower host memory. `bash serina.sh xmx-on` enables mixed-precision prefill with up to 1,024 rows and can change long answers. `xmx-off` restores the original precision. Send the complete history on follow-ups and retries so matching prefixes can be reused. See [GSQ results](docs/Qwen4Exp_A770.md#native-gsq-generation-on-the-a770).

## Measure performance and power

Run one test at a time with a unique name for each run. Stop the service first.

```bash
python3 -I tools/measure.py daily bash serina.sh soak
SERINA_TPS=0 python3 -I tools/measure.py uncapped bash serina.sh soak
python3 -I tools/plot.py uncapped daily > .local/comparison.svg
```

`speed` warms the model and generates three independent replies of up to 384 tokens each. `soak` repeats the set six times. For acceleration comparisons, use `SERINA_TPS=0` in every arm and keep all other settings fixed. `bench` uses ordinary uncapped decoding, one warmup, and three iterations each of 512-token prefill and 128-token generation.

[The sampler](tools/measure.py) records every 250 ms by default. It saves stdout, stderr, `samples.csv` and `summary.json` under `.local/results/RUN_NAME/`. Triples represent minimum, mean and maximum. The `all` interval includes startup, `bench` includes prefill before each generation, and `chat` follows prompt and generation log events. Short replies can fall between samples.

Process DRM fdinfo provides VRAM and engine counters. CPU usage counts logical cores across the process tree. RSS includes mapped files. Check available RAM and swap alongside it. GPU temperature and board energy come from i915 hwmon. Power includes idle board consumption. CPU temperature comes from k10temp. These readings do not measure total system power.

The sampler stops a run at 85 °C GPU, 96 °C CPU, a thermal throttle signal, less than 1,250 MiB of available RAM, over 1 GiB of additional swap use, or 900 seconds. These guards apply only to measured runs. See [the performance report](docs/measurements.md).

## License and attribution

Serina is based on [Blackwood416/Aila](https://github.com/Blackwood416/Aila), starting at `0.4.1` and incorporating [1050aca](https://github.com/Blackwood416/Aila/commit/1050aca95b26a2d8b2c144a972e7fb75e9710198). See the [upstream overview](README_Aila.md).

Original Serina contributions use [MIT + NO CLAUDE (MITNC-1.0)](LICENSE). It excludes Anthropic and the other parties defined in Section 2. Eligible users can use the work commercially. Upstream Aila and Aurex code retains [Blackwood416’s MIT license](docs/third-party/Blackwood416-MIT). See [licensing and third-party notices](LICENSING.md) for scope and dependencies.
