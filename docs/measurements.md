# Single-card measurements

These CLI results were recorded on December 15, 2026, Macau time. The A770 ran built-in multi-token prediction (MTP) with eight CPU expert threads, a 4096-token context and 4096-token prefill chunks. The daily preset targeted 60 tokens/s. For the newer API measurements, see [NF4 service on the A770](Qwen4Exp_A770.md#serina-nf4-service-on-the-a770).

## Sustained generation

![A770 board temperature and power over time](balance.svg)

| Same 18 Chinese replies | Daily preset | Uncapped |
| --- | ---: | ---: |
| Median decode rate | **59.4 tokens/s** | 86.3 tokens/s |
| Median time to first content after loading | 994 ms | 988 ms |
| Mean board power | **132.4 W** | 161.2 W |
| Peak GPU temperature | **70 °C** | 73 °C |
| Peak CPU temperature | 44.9 °C | 45.1 °C |
| Mean GPU compute engine utilization | 68.4% | 92.5% |
| Mean logical CPU cores used | 1.70 | 2.27 |
| Peak process VRAM | 13.06 GiB | 13.06 GiB |
| Minimum available host RAM | 21.02 GiB | 21.06 GiB |
| Chat duration | 134.9 s | 99.2 s |
| GPU energy during chat | **4.96 Wh** | 4.44 Wh |

The daily preset reduced average power by about 18% and peak temperature by 3 °C. The same work took about 36 seconds longer, increasing total GPU energy by roughly 12%. The preset favors lower sustained heat. Each arm ran once, starting at 63 °C and 59 °C respectively. Neither showed thermal throttling. A two-minute test cannot predict peak temperature over hours.

### Method

- Each process warmed up with an answer of 42, then answered three Chinese science prompts six times each. The history was cleared between replies. All 18 replies reached the 384-token cap. All 19 outputs matched between arms. Both used greedy decoding with zero thinking budget. Medians exclude warmup and use per-token CLI callbacks. The current English speed prompts form a different workload.
- Sampling ran about every 250 ms. Average board power uses the i915 energy difference between the first prefill sample and the last chat sample, including short warmup and input processing but excluding model load. The chart shows one-second averages. The sampler's `chat` section includes only adjacent samples both marked as chat, so its numbers may differ slightly. Local records are in `.local/results/soak-balanced` and `.local/results/soak-mtp-release`.
- The daily run took about 11.4 seconds to reach the first prefill. GPU samples peaked around 188 W during loading and 166 W during chat. Process tree RSS peaked at 19.9 GiB during loading, including reclaimable mappings, and averaged 3.55 GiB during chat. Driver memory can be outside RSS. A separate retrieval test reached 13.43 GiB VRAM.
- Only the board energy counter was accessible. The first 20 idle seconds averaged 37.2 W. After the CLI and JSON checks exited, a 15-second sample averaged 37.9 W with the GPU activity clock at 0 MHz. No model process remained.
- Aila placed 6,598 experts on the GPU and 3,642 in about 5.52 GiB of host RAM, keeping PLE file-backed. An initial MTP soak saw about 123 MiB of system swap writes. A follow-up used `POSIX_FADV_DONTNEED` to release cached pages from shards 12 through 15 after their expert weights had been copied. The [NF4 shard cache](../src/memory/Qwen4ExpShardCache.hpp) now implements this hint. Neither measured chat phase saw additional swap writes. After testing, swap usage was 1.47 GiB and available RAM was 28.34 GiB. Global swap policy and system caches were left alone.

## Parameter selection

| Experiment | Result | Choice for this CLI |
| --- | --- | --- |
| 4, 8, 12 expert threads | 72.27, 74.62, 74.39 tokens/s using 2.4, 3.8, 5.2 logical cores | 8 threads |
| 2048 vs 4096 rows | First content for the same 2,235-token document fell from 2,883 ms to 1,457 ms | 4096 rows |
| MTP vs DFlash 2 | On three uncapped Chinese prompts at 4096 rows, medians were 83.3 and 72.9 tokens/s. Mean board power was 154.2 and 166.3 W. | MTP, with optional DFlash 2 |
| Vision encoder disabled | MTP median of 85.1 tokens/s, small gain, no image evaluation | Keep the encoder |
| Prefix cache disabled | Short follow-up latency rose from 969 to 1,066 ms | Keep caching |

The thread comparison used 2048-token chunks, ordinary greedy decoding, one warmup, and three trials of 512 prompt and 128 output tokens. Eight threads achieved 622.39 prefill tokens/s. Results vary with input length, context, and output content. See [dual-card capacity planning](dual-arc.md).

## Versions and checks

- NixOS 26.05, Linux 7.2.6, i915, Arc A770 16 GB, Ryzen 9 9955HX, 30.5 GiB RAM, IntelLLVM 2026.2.1 and Intel Compute Runtime 26.18.38308.1. Host drivers, power limits, fan controls, and network settings were unchanged.
- [Aila 0.4.1](https://github.com/Blackwood416/Aila/tree/44cf888340df65832e9c27577a6aa3eb88e4c4dd) with local patches and [Aurex](https://github.com/Blackwood416/Aurex/tree/2bf313bc19fcb9e22e2b7b07d41be8272e456a5c). Chat, NF4 linear, and Qwen4 kernel tests passed. A separate pinned-memory transfer probe measured a median 7.69 GB/s, then failed at optional huge-page allocation. Serina uses standard SYCL host allocations.
- [Qwen4-35B-A3B BNB NF4](https://www.modelscope.cn/models/Blackwood416/Qwen4-35B-A3B-BNB-NF4) revision `0bec574add582665cf9178a23bf3840136a170ad`, 44 files totaling 33.68 GB. The [Linux contributor](https://github.com/Blackwood416/Aila/pull/10) used the same model and format, though the file hashes could not be compared. Both the target and the 790 MB [DFlash 2 draft](https://www.modelscope.cn/models/RadixArk/Qwen4-35B-A3B-Dflash2) passed local SHA-256 verification.
- Checks returned 42 and 63 for arithmetic, Saturday and North Hall for extraction, Wednesday for the original day, and `KJ-7826` for retrieval. Interactive chat exited cleanly with `/quit`, restarting worked, and a one-shot JSON request returned 72. These checks cover the specified inputs only.
