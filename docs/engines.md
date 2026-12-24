# Inference engines for Intel Arc

This review compared Aila and [Niko1221/Strata](https://github.com/Niko1221/Strata/tree/v0.2.30) on December 13, 2026 using source code, release metadata, and read-only hardware checks. Package availability below is specific to those revisions. See [the measurement report](measurements.md) for local results.

## Why Serina started with Aila

The Windows 11 requirement applied to the launcher featured in the original demonstration. The [Aila 0.4.1 release](https://github.com/Blackwood416/Aila/releases/tag/0.4.1) includes Windows binaries and [Linux A770 build instructions](https://github.com/Blackwood416/Aila/blob/0.4.1/docs/Linux-A770.md). The Linux CLI can load the weights and generate text without starting a web server.

### From input to output

1. **Parse input and load weights.** The [CLI](https://github.com/Blackwood416/Aila/blob/0.4.1/src/main.cpp#L337) accepts one-shot JSON on stdin. The Qwen4 path reads the BNB NF4 safetensors shards, index, and compatible tokenizer.
2. **Process the prompt.** SYCL orchestrates computation. [Aurex NF4 matrix kernels](https://github.com/Blackwood416/Aurex/blob/2bf313bc19fcb9e22e2b7b07d41be8272e456a5c/src/kernels/quant_nf4_gemm.cpp#L251) unpack weight blocks to BF16 and use the ESIMD `dpasw` instruction on Arc XMX units. Processing blocks as needed reduces traffic from fully expanded weights.
3. **Place experts.** Each token activates a subset of Qwen4 experts. The [loader](https://github.com/Blackwood416/Aila/blob/0.4.1/src/models/Qwen4ExpLoader.cpp#L847) reserves space for static weights, session state, scratch buffers, and VRAM headroom before sizing expert slots. [AdaptiveCache](https://github.com/Blackwood416/Aila/blob/0.4.1/src/models/Qwen4ExpAdaptiveCache.cpp#L514) can change residency according to usage. [HostArena](https://github.com/Blackwood416/Aila/blob/0.4.1/src/models/Qwen4ExpHostArena.cpp#L146) allocates only the remaining experts in RAM, using chunked SYCL host allocations on Linux.
4. **Generate tokens.** The [scheduler](https://github.com/Blackwood416/Aila/blob/0.4.1/src/models/Qwen4ExpMoeDispatch.cpp#L330) can send cache misses to CPU workers, synchronizing with the GPU when combining results. The [Level Zero path](https://github.com/Blackwood416/Aila/blob/0.4.1/src/models/Qwen4ExpL0Decode.cpp#L950) records recurring device operations into reusable command lists to reduce CPU submission overhead.
5. **Read the embedding table on demand.** Linux can prefetch the pages needed for each input from the mapped PLE table. An [upstream change](https://github.com/Blackwood416/Aila/pull/17) tested this approach with 31 GiB of RAM, close to the local configuration.

### How the 35B model fits

The [model configuration](https://www.modelscope.cn/models/Blackwood416/Qwen4-35B-A3B-BNB-NF4/resolve/0bec574add582665cf9178a23bf3840136a170ad/config.json) has 40 layers with 256 routed experts each. Every token activates eight experts per layer. The loader budgets `3 × 2048 × 512 × 33 / 64 = 1,622,016` bytes per expert, about 15.47 GiB total. If 6,000 experts are GPU-resident, the other 4,240 require about 6.41 GiB of host memory. Shared weights, KV caches, workspaces, and the operating system need additional space.

The files total about 33.68 GB. The experts span two memory pools and the roughly 11.9 GiB PLE table can be read on demand from NVMe. On-disk size alone is a poor estimate of residency. The [Linux port author](https://github.com/Blackwood416/Aila/pull/10) tested chunked long prompts and reported one device loss in a single 32K benchmark. Start with short prompts. The [Windows 11 results on a 64 GiB machine](https://github.com/Blackwood416/Aila/blob/0.4.1/README.md#-benchmarks-intel-arc-a770-16-gb-windows-11) describe a different host.

### Reference environment

The original nixpkgs snapshot provided `intel-oneapi-toolkit 2026.0.0.198`, below the [Aila CMake minimum of 2026.1](https://github.com/Blackwood416/Aila/blob/0.4.1/CMakeLists.txt#L120). A toolkit container download timed out. The [Nix environment](../tools/arc.nix) uses buildFHSEnv and separately downloaded IntelLLVM 2026.2.1. The host keeps i915.

The [intel-compute-runtime package](https://github.com/NixOS/nixpkgs/blob/4c7870105e7f/pkgs/by-name/in/intel-compute-runtime/package.nix) places `libze_intel*` in a separate `.drivers` output. The launcher includes both loader and driver. OpenCL and Level Zero enumerated the A770. The DG2 AOT build used `per_source` code splitting and passed chat, BNB NF4, and Qwen4 kernel tests.

## Strata options at the time of the review

[Strata 0.2.30](https://github.com/Niko1221/Strata/releases/tag/v0.2.30) uses Terminal and Control to select hardware, model, and engine. Families have separate programs and data formats. The Intel backend uses SYCL and can compile SPIR-V locally. Its [Nix flake](https://github.com/Niko1221/Strata/blob/v0.2.30/tools/nix/flake.nix) targets CUDA 13, so an Arc build needs a separate environment.

| Route | Evidence from source and release metadata | Decision |
| --- | --- | --- |
| Qwen4 native Compact and Balanced | Linux SYCL port 0.1.79 in the [feed](https://github.com/Niko1221/Strata/releases/download/v0.2.30/strata-feed.json) lists only `bmg-g31` and no generic SPIR-V. The [device table](https://github.com/Niko1221/Strata/blob/v0.2.30/terminal/strata_control/intel_app.py#L88) maps 56a0 to `acm-g10`, which the [package selector](https://github.com/Niko1221/Strata/blob/v0.2.30/terminal/strata_control/feed.py#L764) excludes for this build. | Defer downloading these weights. |
| Qwen4 GGUF | The feed still lists generic Intel 0.1.74. An [A770 user](https://github.com/Niko1221/Strata/issues/8077) reported garbled output and another [report](https://github.com/Niko1221/Strata/issues/8869) described installation and generation failures. The [memory estimator](https://github.com/Niko1221/Strata/blob/v0.2.30/terminal/strata_control/qwen4_fit.py#L204) recommends about 64 GiB RAM for the default route. | If needed, build locally with JIT and verify short and long outputs first. |
| Inkling-2-Mini SQ-10 | Linux SYCL 0.1.73 explicitly lists `acm-g10`. [Model files](https://github.com/Niko1221/Strata/blob/v0.2.30/terminal/strata_control/inkling_family.py#L115) total roughly 10.47 GB plus supporting files. | Useful for testing Arc support. Different models cannot isolate engine speed. |

The [Inkling SYCL path](https://github.com/Niko1221/Strata/blob/v0.2.30/engine/src/inkling2/sycl/ink_sy_hybrid.h) handles cold experts on CPU threads and sends the results back to the GPU. Two buffers overlap transfer and computation during prefill. Frequently used experts gain residency priority during decoding. CPU wait time, hit rates and transfer volume determine whether these techniques help locally.

With that version of Strata Terminal installed, inspect the proposed launch first.

```bash
strata launch --backend intel --family inkling-2-mini --model SQ-10 --context 8192 --parallel 1 --vision off --drafting off --plan
```

The reference host lacks the [sysfs files used for VRAM discovery](https://github.com/Niko1221/Strata/blob/v0.2.30/terminal/strata_cli/launch/catalog.py#L275). If Level Zero Sysman is also unavailable, this release can estimate the A770 at 8 GB. Compare that value with the 16,288 MiB reported by i915.

For Qwen4 with this release, configure [SYCL CMake](https://github.com/Niko1221/Strata/blob/v0.2.30/engine/sycl/CMakeLists.txt) with `-DSTRATA_GEOMETRY=q4_lite`, leave `STRATA_SYCL_AOT` empty, and use oneMKL and IntelLLVM. The [GGUF preparation code](https://github.com/Niko1221/Strata/blob/v0.2.30/terminal/strata_control/qwen4_family.py#L1285) needs trunk40, the pack, the second shard’s PLE table, expert configuration, and a tokenizer. Aila's NF4 shards cannot be reused directly. Report the weight format when comparing quality and speed.

## Local verification and licensing

Single-card tests covered compilation, short answers, multi-turn chat, long-document retrieval, CPU threads, prefill chunk sizes, MTP, and DFlash 2. See [measurements](measurements.md), [usage](../README.md), and [HTTP verification](phone.md).

The current [Aila](https://github.com/Blackwood416/Aila/blob/1050aca95b26a2d8b2c144a972e7fb75e9710198/LICENSE) and [Aurex](https://github.com/Blackwood416/Aurex/blob/d04b20324dc886a540a3b6543ec4f28658764ea1/LICENSE) revisions and the referenced [Strata](https://github.com/Niko1221/Strata/blob/v0.2.41/LICENSE) revision use MIT terms. See [licensing](../LICENSING.md) for the scope of original Serina contributions and third-party code.
