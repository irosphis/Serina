# Planning for 64 GiB of RAM and two A770 cards

These file sizes were checked on December 15, 2026. The estimates assume a single text-only session at 4K–8K context. Only one physical A770 was available locally. Dual-card throughput still needs a hardware test. Sizes use decimal GB. One GiB is about 1.074 GB.

## Which configuration to try first

1. **Daily chat.** Start with Qwen3.5-35B-A3B Q6 to test layer splitting with most weights on the cards. Compare one and two cards with identical inputs and output lengths. Check free VRAM on each card and energy per token. Try Q5 for longer contexts.
2. **Coding.** Try Qwen3-Coder-Next 80B Q4 with some experts in host memory. Measure both repository prefill and code generation. CPU speed, memory bandwidth, and backend kernels all matter.
3. **Existing Qwen4 model.** Reuse the 33.68 GB NF4 files. Validate Serina pipeline execution first. If comparing a GGUF engine, report the quantization as well as the speed.

## Candidate models

| Workload | Weight variant | Files | Expected placement |
| --- | --- | ---: | --- |
| BF16 evaluation | [Qwen3.5-9B BF16](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF/tree/main) | 17.92 GB | Split layers across both GPUs |
| General dense model | [Qwen3.5-27B Q8_0](https://huggingface.co/unsloth/Qwen3.5-27B-GGUF/tree/main) | 28.60 GB | Split layers across both GPUs |
| Daily chat | [Qwen3.5-35B-A3B Q5_K_M / Q6_K](https://huggingface.co/unsloth/Qwen3.5-35B-A3B-GGUF/tree/main) | 26.25 / 28.85 GB | Prefer GPU residency |
| Qwen4 | [Qwen4-35B-A3B UD-Q5_K_M](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q5_K_M) | 42.38 GB | GPUs and RAM, verify PLE support |
| Coding | [Qwen3-Coder-Next Q4_K_M](https://huggingface.co/unsloth/Qwen3-Coder-Next-GGUF/tree/main) | 48.53 GB | GPUs and RAM |
| Larger model | [gpt-oss-120b MXFP4](https://huggingface.co/ggml-org/gpt-oss-120b-GGUF/tree/main) | 63.39 GB | GPUs and RAM, verify MXFP4 kernels |
| Capacity testing | [Qwen3.5-122B-A10B Q4_K_M](https://huggingface.co/unsloth/Qwen3.5-122B-A10B-GGUF/tree/main/Q4_K_M) | 76.54 GB | Many experts in RAM |

The sizes sum the relevant GGUF file bytes, excluding vision projections, external drafts, and runtime caches. Uneven layer splits, workspace, and KV cache affect peak memory. These candidates were not downloaded for the estimate.

The [official Qwen4-35B-A3B BF16 index](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/c93e56b88723044caa5fb44d752795e41f7a0cc8/model.safetensors.index.json) reports 113,646,523,896 tensor bytes, or 105.84 GiB, including roughly 38 GiB of PLE tables. An engine that reads these tables on demand from NVMe might fit the remaining 68 GiB of weights across the proposed host and GPUs. Serina's Qwen4 path uses BNB NF4. This BF16 placement remains unverified.

## Pipeline setup

Serina includes Aila's [pipeline parallelism](multi-gpu.md). On a single A770, `bash serina.sh test-pp` uses two logical stages to check transfers, continuation after truncation, batch decoding, and prefill. Its overrides last only for the command. See the [parity results and limitations](Qwen4Exp_A770.md#serina-nf4-service-on-the-a770).

After installing both cards, run `ONEAPI_DEVICE_SELECTOR=level_zero:gpu bash serina.sh probe`. Confirm that indices 0 and 1 are the intended discrete GPUs. Stop the API before testing this 20/20 split with one set of model files.

```bash
AILA_PP_DEVICES=0,1 AILA_PP_SPLIT=20,20 SERINA_ACCEL=plain bash serina.sh smoke
```

Once the test passes, set these overrides in the systemd user service.

```ini
[Service]
Environment=AILA_PP_DEVICES=0,1
Environment=AILA_PP_SPLIT=20,20
```

Restart and verify the stage assignments in the logs. To revert, remove the two lines and restart. Leave duplicate-device checks enabled. The upstream dual-card benchmarks used Windows. Linux transfer behavior and residency still need measurement on two physical cards.

Before buying a second card, check the actual PCIe lane count, slot spacing, power delivery, and cooling. If a single request sees little benefit, separate tasks can use one GPU each. Collect power and temperature for each PCI address separately. The current sampler monitors one selected card.
