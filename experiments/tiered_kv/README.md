# Qwen4 at 256K on two RTX 5070 Ti cards with an NVMe SSD for KV cache

[Chinese edition](REPORT.zh-CN.md) · [Results](#what-we-measured) · [KV placement](#how-ssd-context-works) · [Build](#build) · [Reproduce](#reproduce-and-check)

**Can an NVMe SSD hold a long conversation while all MoE experts stay in VRAM?** We tested Qwen4-35B-A3B-NVFP4 on Linux with two 16 GiB RTX 5070 Ti cards, two-way tensor parallelism and an SN8100. Each slot has room for 262,144 tokens, including input, output and speculative lookahead. A slot reserves capacity for one conversation. An active stream is a request actually using it.

## v0.12.0 on two GPUs

The 12-slot profile builds on [v0.12.0 source](https://github.com/jesdga95/basalt/commit/f3f0a0d9d9c66c4a6e4624ee295224ef11b15c42). It requests all 10,240 expert shards on each GPU and checks the grant before serving. The profile uses 2,048-token prefill chunks, an eight-token speculative window, no prompt snapshots and no checkpoint pool. KV remains NVFP4. The selector filters candidates before FP32 verification.

[CUDA VMM](https://github.com/jesdga95/basalt/pull/5010) gives both ranks stable addresses for the pooled index and packed selection workspace. Physical backing grows with the live prefix. Each slot drops from 240 or 280 MiB to 40 MiB of index backing across both GPUs after retirement. Pinned host KV grows on demand as well. In RAM mode a learned policy chooses whether to admit a page to the GPU or attend directly to its pinned copy.

The 12-slot RAM profile uses a 12-bit filter if Linux reports at least 32,256 MiB of available RAM and NVML reports at least 15,744 MiB free on each card. It keeps 2 MiB of FP32 index rows on each GPU per slot and attention layer. The host holds the remainder, sharing verified identical rows between ranks. The planner allows an extra 280 MiB of host memory. If either budget is smaller or the GPU pair cannot be identified, the RAM profile retains the 8-bit filter with 4 MiB of FP32 rows. The 12-slot SSD profile also uses that layout to support asynchronous selection. Only the index changes precision. All profiles keep NVFP4 KV and verify the selected rows in FP32.

SSD mode shares one GPU pool across ten sparse attention layers. With 7,440 MiB of prefix memory per GPU, the profile uses shared LRU and demand reads. With 5,280 to 7,200 MiB it uses learned eviction and demand reads. Smaller prefixes retain learned eviction and the [asynchronous selector](https://github.com/jesdga95/basalt/pull/4981). When enabled, it reuses the 8-bit index two model layers ahead and requests at most two cold, committed 1 KiB pages per slot, rank and layer in each verification window. Low precision pauses prefetch until a rewind or a new 1,024-token region. The exact selection consumes matching pages and resolves all remaining misses. The GPU submits bounded work to Linux io_uring through inherited anonymous files.

The [v0.12.0 reference](reference-v012.json) covers the same 12 distinct synthetic prompts. The unmodified engine ran six pairs with fully GPU-resident KV. The experiment ran all 12 together. Each prompt contains 261,880 tokens followed by 256 greedy tokens, leaving eight positions. The reference checks token IDs under these settings. Pairwise timings cannot measure 12-way performance.

### 12 simultaneous streams

Both RTX 5070 Ti cards had a 300 W power limit. All runs kept upstream CUDA VMM, dual-GPU NVFP4, 12 slots and 10,240 expert shards per GPU. In RAM mode, the FP32 prefix per slot and layer changed from 4 MiB for the 8-bit filter to 2 MiB for the 12-bit filter. Routing lets the network choose direct reads from pinned RAM. In SSD mode, learned eviction uses trained reuse scores to reorder victims and prefetch issues asynchronous reads two layers ahead.

| Policy | Prefill tok/s | Max TTFT (s) | Joint tok/s | Through finish tok/s | KV read MiB | KV write MiB | Matching IDs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RAM · 8-bit routing | 12,207.2 | 257.84 | 670.4 | 493.4 | 0.00 | 0.00 | 3,072 / 3,072 |
| RAM · 8-bit copy all | 12,296.3 | 255.99 | 672.0 | 493.4 | 0.00 | 0.00 | 3,072 / 3,072 |
| RAM · 12-bit routing | 12,449.4 | 252.83 | 710.7 | 511.9 | 0.00 | 0.00 | 3,072 / 3,072 |
| RAM · 12-bit automatic repeat | 12,382.0 | 254.21 | 700.4 | 506.0 | 0.00 | 0.00 | 3,072 / 3,072 |
| SSD · shared LRU | 13,463.1 | 238.54 | 676.1 | 589.5 | 47.73 | 479.30 | 3,072 / 3,072 |
| SSD · shared LRU + prefetch | 13,111.5 | 244.56 | 563.2 | 503.8 | 48.93 | 479.30 | 3,072 / 3,072 |
| SSD · learned eviction | 13,135.7 | 243.46 | 661.9 | 576.6 | 44.27 | 479.30 | 3,072 / 3,072 |
| SSD · learned eviction + prefetch | 13,141.1 | 244.04 | 569.1 | 510.5 | 45.44 | 479.30 | 3,072 / 3,072 |
| SSD · shorter prefix, learned eviction | 13,136.8 | 242.95 | 647.8 | 586.0 | 257.00 | 4,799.30 | 3,072 / 3,072 |

Joint decode starts at the last stream’s first token and stops at the first stream’s last token. Through finish extends the interval until the batch ends. Both rates are aggregate. Timings exclude model load and disk columns count only KV pages. The first four SSD rows used the same executable and a 7,440 MiB prefix per GPU. The last row capped the planning budget at 30,848 MiB, giving each GPU a 5,280 MiB prefix. It used a real SN8100 without inducing system-wide memory pressure. Prefixes below 5,280 MiB retain the previous policy and lack a full-length comparison in this round. Each combination had a single measurement. Clocks and background activity can affect short windows. This comparison covers policies within the experimental branch and did not use ABBA.

## Historical measurements on v0.11.0

The following results and design notes through **Test design and limits** describe the previous branch. The build and launch commands below apply to v0.12.0.

## What we measured

The [public engine](https://github.com/Zhunbao138/basalt/commit/b62a0be21ad53c6e59108df60df80076e15b638f) and the [recorded binary](validation.json) are the same for every row in this table. A full stream reads 261,880 prompt tokens and emits 256 tokens. The SSD runs use a 26,048 MiB planner budget. All expert checks found 10,240 of 10,240 shards on each GPU.

| KV backing | Active / slots | Prefill tok/s | Max TTFT (s) | Finish (s) | Joint decode tok/s | Mean tok/s per stream | IDs matching stock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GPU only | 1 / 1 | 15,679 | 16.72 | 17.37 | 388.6 | 388.6 | 256 / 256 |
| SN8100 | 2 / 12 | 15,224 | 34.46 | 36.02 | 337.1 | 168.6 | 512 / 512 |
| SN8100 | 12 / 12 | 15,103 | 208.30 | 214.72 | 484.1 | 40.3 | 3,072 / 3,072 |
| RAM | 12 / 12 | 14,772 | 212.95 | 217.26 | 731.8 | 61.0 | 3,072 / 3,072 |

Each row represents one full-length run. Prefill divides total prompt tokens by the sum of engine-reported prefill times. “Max TTFT” is the time from batch submission until every stream has emitted its first token. “Finish” includes prefill and the last output. Joint decode measures only the window when all streams are generating. The per-stream mean divides that rate by active streams. The two-stream run had ten idle slots.

**At 12 full streams, the SN8100 sustained 66.1% of RAM decode throughput and 102.2% of RAM prefill throughput.** The SSD run finished 2.54 s earlier because processing the long prompts dominated this workload. A single pair of runs cannot establish a consistent prefill advantage. Prefer RAM for sustained generation when it fits. With less available RAM, the SSD profile kept all 12 streams active and reproduced every reference token on this workload.

### Memory and I/O at 12 active streams

| KV backing | Initial available MiB | Minimum available MiB | Drop from start MiB | Slots writing SSD | Slots reading SSD | Expert audits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SN8100 | 35,015 | 16,274 | 18,741 | 12 / 12 | 11 / 12 | 25 |
| RAM | 35,514 | 6,216 | 29,298 | 0 / 12 | 0 / 12 | 25 |

The drop in available memory was 10,557 MiB (10.3 GiB) smaller with the SN8100. We sampled system-wide `MemAvailable` every 0.5 s. Its drop includes other processes. Both offline runs disabled prompt caching and omitted the checkpoint pool. For the RAM run we also excluded the unused 1,664 MiB pool from the planning estimate. The published launcher and benchmark still require 35,872 MiB available to select 12-slot RAM mode automatically.

In SSD mode the engine wrote 3,840 MiB of packed KV to RAM and 11,519.30 MiB to the SSD files. All slots wrote to SSD. Slot 11 (numbered from 0) recorded no SSD reads. The other slots accounted for all 705,838 read operations, with 0 reported I/O errors. A write alone does not establish a later read.

<details>
<summary>Per-slot SSD traffic across both GPUs</summary>

| Slot | RAM pages written | SSD pages written | SSD read operations |
| --- | ---: | ---: | ---: |
| 0 | 327,680 | 982,980 | 58,019 |
| 1 | 327,680 | 982,980 | 65,906 |
| 2 | 327,680 | 982,980 | 70,583 |
| 3 | 327,680 | 982,980 | 65,626 |
| 4 | 327,680 | 982,980 | 61,496 |
| 5 | 327,680 | 982,980 | 57,867 |
| 6 | 327,680 | 982,980 | 62,914 |
| 7 | 327,680 | 982,980 | 66,710 |
| 8 | 327,680 | 982,980 | 75,051 |
| 9 | 327,680 | 982,980 | 59,829 |
| 10 | 327,680 | 982,980 | 61,837 |
| 11 | 327,680 | 982,980 | 0 |
| Total | 3,932,160 | 11,795,760 | 705,838 |

Each page is 1 KiB. We collected `KV_PLACEMENT` and `MFlashKV` counters separately from the benchmark summary and checked total read operations against completed `GPU_RING` requests with `op=4`. See `ssd12_full` and `ram12_full` in [validation.json](validation.json).

</details>

### Short HTTP requests

We also tested the public HTTP launcher with short requests. These checks cover admission, completions and expert residency. They do not measure full-length decode speed.

| KV mode | Slots | Completed requests | Tokens per request | Total generated | Expert audits |
| --- | ---: | ---: | ---: | ---: | ---: |
| RAM | 8 | 8 | 96 | 768 | 14 |
| SSD | 12 | 12 | 96 | 1152 | 17 |

## How SSD context works

Prefill computes the keys and values that attention reuses during generation. Each conversation needs its own history even though all requests share model weights. The [launcher](launch.py) selects GPU, RAM or SSD backing at startup. In SSD mode the prefix and suffix cover consecutive positions. The GPU can cache pages from either range.

**Capacity at 12 slots with a 26,048 MiB budget.** Each 1 KiB NVFP4 page covers 4 tokens for one attention layer on one rank. Across 10 such layers and 2 ranks, the packed data per slot totals 262,144 ÷ 4 × 10 × 2 KiB = 1,280 MiB.

| Backing tier | Positions per slot | Share | Packed KV per slot | Packed KV across 12 slots |
| --- | ---: | ---: | ---: | ---: |
| Pinned RAM prefix | 65,536 | 25% | 320 MiB | 3.75 GiB |
| SSD suffix | 196,608 | 75% | 960 MiB | 11.25 GiB |
| Total | 262,144 | 100% | 1,280 MiB | 15 GiB |

The 20,480-token GPU working set per SSD slot overlaps those ranges. The 11.25 GiB figure describes the maximum packed payload placed on SSD. RAM still holds scales, index data, checkpoints and workspaces. Draft buffers and embeddings can also use RAM. Logical file writes, physical drive traffic and total system memory use are different quantities.

1. **Write.** The [KV writer](../../src/models/qwen4exp/kernels/kv_disk.cpp) splits complete pages at the prefix boundary. Short requests can stay entirely within the RAM prefix.
2. **Select.** Prefill packs BF16 operands into idle tensor-parallel scratch space. The engine keeps the FP32 index. Decode uses conservative 12-bit filtering to narrow the candidates before FP32 rescoring. KV remains NVFP4.
3. **Read.** Sparse attention selects historical positions. The [GPU cache](../../src/models/qwen4exp/kernels/kv_stream.cu) tracks pages with MiniMax MFlashKV CUDA PureLRU. Misses use RAM or SSD reads via [io_uring](../../src/models/qwen4exp/kernels/gpu_ring.cu). Linux and the NVMe driver control the device. Waiting on a read can stall decode.
4. **Reuse.** RAM mode shares complete 4,096-token chunks across requests. An earlier 4,891-token split changed 2 of 8 code answers. The current path preserves the turn boundary. SSD slots keep separate state and reuse matching turns within the same slot.

The server uses two bounded anonymous files, one per rank. Choose a trusted local filesystem because these files contain state derived from prompts. They disappear on final close and cannot recover sessions after restart. No raw partition is required.

### Prefill scoring on both GPUs

The [CUDA test](prefill.cpp) checks the scores and selected attention IDs bit for bit. It times direct BF16 scoring, scoring with prepacked data and the new top-k selection separately. Each time is a mean across both GPUs and the seeds for that shape. Each case uses a warm-up and 2 timed calls for the smaller shapes or 9 for the larger shapes. Packing time is excluded.

| Blocks | Rows | Cases passed | Scores checked | IDs checked | Direct µs | Prepacked µs | Scoring time saved | Top-k µs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,499 | 9 | 2 / 2 | 26,976 | 36,918 | 12.82 | 12.29 | 4.2% | 9.22 |
| 8,227 | 35 | 2 / 2 | 575,636 | 143,570 | 14.34 | 13.31 | 7.2% | 16.38 |
| 8,633 | 31 | 2 / 2 | 535,052 | 127,162 | 14.34 | 13.31 | 7.2% | 16.38 |
| 65,531 | 256 | 2 / 2 | 33,535,872 | 1,050,112 | 207.64 | 199.80 | 3.8% | 178.75 |
| 131,005 | 128 | 6 / 6 | 100,600,128 | 1,575,168 | 267.00 | 200.08 | 25.1% | 181.66 |

With 131,005 blocks and 128 rows, reusing packed operands reduced scoring time by 25.1%. With 65,531 blocks and 256 rows, the reduction was 3.8%. The gain depends on shape. These timings cover only the kernels and cannot predict end-to-end prefill speed.

## Development comparisons

The following [development measurements](development.json) predate the portable launcher. Each table compares runs with the same input set at a given concurrency. Each configuration ran once unless stated otherwise. Machine load varied. The reported changes are observations from this setup.

In the data file, `spill12` and `tier12` are the SSD runs without and with a RAM prefix. The earlier RAM builds use `ram-filter8` and `ram-filter12`, the updated builds use `fast8` and `fast12`, and the short SSD coding batch uses `host12`.

### Did the RAM prefix help?

| RAM prefix per slot | SSD read requests | Prefill tok/s | Max TTFT (s) | Finish (s) | Joint decode tok/s | Matching IDs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Disabled | 107,823 | 15,084 | 34.781 | 36.392 | 327.0 | 512 / 512 |
| 65,536 tokens | 57,870 | 15,184 | 34.546 | 36.091 | 341.8 | 512 / 512 |

With 2 active streams out of 12 slots, the mapped prefix reduced SSD read requests by **46.3%**. Joint decode rose **4.5%**. The writer counted 640 MiB of logical KV writes to RAM and about 1,920 MiB to SSD. The 341.8 tok/s development result and the 337.1 tok/s public result came from separate runs. Process swap peaked at about 617 MiB without the prefix and 0 MiB with it, so other memory pressure may also have affected timing.

### Choosing a concurrency level

| RAM build | Active slots | Prefill tok/s | Max TTFT (s) | Finish (s) | Joint decode tok/s | Mean tok/s per stream | Matching IDs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Earlier | 8 | 14,698 | 142.687 | 145.628 | 718.2 | 89.8 | 2,048 / 2,048 |
| Updated | 8 | 14,952 | 140.617 | 143.531 | 725.1 | 90.6 | 2,048 / 2,048 |
| Earlier | 12 | 14,726 | 213.610 | 217.914 | 728.8 | 60.7 | 3,072 / 3,072 |
| Updated | 12 | 14,941 | 210.570 | 214.861 | 733.4 | 61.1 | 3,072 / 3,072 |

All slots were active. The update brought the last stream’s first token forward by 2.07 s at 8 slots and 3.04 s at 12. Going from 8 to 12 on the updated build raised aggregate decode by **1.1%** but lowered the mean from **90.6 to 61.1 tok/s**. At 8 slots you get 98.9% of the 12-slot aggregate rate. Choose 1 for solo work, 8 for interactive use, and 12 when the extra simultaneous sessions matter more than individual speed.

| Updated RAM slots | GPU 0 min free MiB | GPU 1 min free MiB | Process swap peak MiB | Earlier FP32 fetches | Updated FP32 fetches |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 | 675 | 1,171 | 505 | 7,493,063 | 6,192,455 |
| 12 | 347 | 999 | 230 | 11,177,386 | 11,177,386 |

The FP32 fetch count fell 17.4% at 8 slots and held steady at 12. At 12 slots the primary card had only 347 MiB free at its tightest point. The RAM runs opened no KV disk files. OS swap activity and expert placement are separate measurements.

### Single-stream ABBA test

| Run | Build | Prefill tok/s | First token (s) | Finish (s) | Decode tok/s | Matching IDs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A1 | Stock | 15,523.05 | 16.884 | 17.542 | 387.325 | 256 / 256 |
| B1 | Development | 15,618.96 | 16.785 | 17.443 | 387.531 | 256 / 256 |
| B2 | Development | 15,664.55 | 16.731 | 17.389 | 387.651 | 256 / 256 |
| A2 | Stock | 15,615.42 | 16.784 | 17.439 | 389.000 | 256 / 256 |

Averaged over 2 runs each, stock and development builds reached 388.2 and 387.6 tok/s. First token times averaged 16.834 and 16.758 s. With only about 0.66 s of decode per run, there is no clear single-stream decode gain.

### Index precision and speculative decoding

| Filter bits | FP32 prefix MiB per layer per GPU | FP32 fetches | Prefill tok/s | Max TTFT (s) | Joint decode tok/s | Matching IDs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 10 | 81,531,327 | 14,865 | 211.624 | 509.3 | 3,072 / 3,072 |
| 12 | 4 | 11,177,386 | 14,941 | 210.570 | 733.4 | 3,072 / 3,072 |

Both runs used 12 full streams with NVFP4 KV in RAM. The 6-bit configuration fetched FP32 rows 7.3 times as often. Both the prefix size and filter precision changed, so the difference applies to the combined configuration. We kept the 12-bit filter. A separate check compared 7,424,620 selected IDs and found 0 mismatches. A 6-bit trial with a 16 MiB prefix admitted only 11 slots and was excluded.

| Requested `--spec` | Reported `spec` | Reported `mtp_max` | First token (s) | Decode tok/s | Matching IDs |
| --- | ---: | ---: | ---: | ---: | ---: |
| 6 | 8 | 6 | 16.775 | 386.28 | 256 / 256 |
| 8 | 8 | 8 | 16.860 | 387.43 | 256 / 256 |
| 16 | 18 | 16 | 16.769 | 386.57 | 256 / 256 |

These single-stream DFlash runs used the same full-length input. The spread was under 1%, so we kept `--spec 8`. The engine can normalize the requested window size.

## Coding and follow-up latency

The development HTTP tests used the local streaming API at temperature 0 with thinking disabled. We measured from request submission to the first visible text, including queue time and excluding model load. The model restored a missing Python helper in Basalt source and answered 3 follow-ups. The long version added 58 source files.

| Single stream | Input tokens | First text (s) | Follow-up 1 ms | Follow-up 2 ms | Follow-up 3 ms | First reply tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Stock | 18,722 | 1.288 | 54.5 | 41.5 | 45.5 | 590.3 |
| Development | 18,722 | 1.164 | 52.5 | 41.8 | 42.8 | 604.3 |
| Stock | 258,048 | 16.703 | 69.6 | 57.9 | 55.7 | 647.2 |
| Development | 258,048 | 16.566 | 70.2 | 56.2 | 58.2 | 638.3 |

The long development run reused 258,098, 258,154 and 258,198 tokens on the follow-ups. The first reply contained only 51 tokens. Short replies and speculative acceptance make these rates sensitive to the task. A stock run timed out during compilation and was rerun. The table uses the successful run.

| KV mode | Jobs | Fastest first text (s) | Mean (s) | Slowest (s) | Mean finish (s) | Matching IDs including chat |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GPU | 1 | 0.431 | 0.431 | 0.431 | 0.490 | 141 / 141 |
| RAM, no sharing | 8 | 3.431 | 3.432 | 3.432 | 3.627 | 477 / 477 |
| RAM, shared | 8 | 0.471 | 1.710 | 1.888 | 2.081 | 477 / 477 |
| RAM, shared | 12 | 2.248 | 2.248 | 2.249 | 2.578 | 671 / 671 |
| SSD, slot-local | 12 | 0.491 | 5.102 | 5.522 | 5.899 | 671 / 671 |

Each batch submitted distinct coding tasks with 4,959–4,960 input tokens each. Latencies cover the batch only. ID totals include the preceding 4-turn chat. At 8 streams, sharing complete chunks reduced mean time to first text from 3.43 to 1.71 s. The short 12-way SSD run recorded **0 KV file writes**. Slot-local reuse repeated some prefill, so its higher latency cannot be attributed to SSD access alone.

## Test design and limits

- **Grouped runs.** After loading, the engine reads 261,880 input tokens in 4,096-token chunks, generates 256 greedy tokens and reserves 8 positions for speculation. EOS is suppressed and prompt caching disabled. Joint throughput counts tokens after the last stream’s first token through the first stream to finish. Interactive scheduling differs.
- **Reference.** [Stock Basalt](https://github.com/jesdga95/basalt/tree/8bcc189a36b3221a4a7acf50739bea692f422b2f) could not hold 12 full GPU caches, so we recorded [reference hashes](reference.json) in 4 groups of 3. The benchmark rotates public token fixtures and hashes comma-separated decimal IDs with SHA-256.
- **Chat.** We compared turn IDs in order, checked each concurrent input and reply by text, and compared the batch of output sequences independently of completion order. The helper passed 124 checks. Both builds incorrectly included the strict upper bound 7 in one follow-up. Matching outputs establish parity only on these samples. Model pack, hardware, driver, chunking and sampling can change results.

## Build

Use a separate checkout of this experimental Linux x86-64 branch. The tested setup used Linux 7.0, CUDA Toolkit 13.2, two SM120 GPUs and a local ext4 filesystem. Install Git, a CUDA-compatible C++20 compiler, recent Linux headers, CMake 3.24 or newer, Ninja and uv. The Python environment supports 3.12–3.14. Supply your own Qwen4-35B-A3B-NVFP4 Basalt pack. Weights and the CUDA runtime are external dependencies.

The build compiles CUDA PureLRU from [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV/tree/dd5f95365746e640d414a53e303b31dc27c28cdf) under the [MIT license](https://github.com/MiniMax-AI/MFlashKV/blob/dd5f95365746e640d414a53e303b31dc27c28cdf/LICENSE). Run the commands in Bash from a directory with room for both checkouts. Set `CUDA_HOME` to your toolkit directory.

~~~bash
# From the local qwen4-tp2-tiered-kv-v012 checkout, clone the dependency next to it.
git clone https://github.com/MiniMax-AI/MFlashKV.git ../MFlashKV
git -C ../MFlashKV checkout --detach dd5f95365746e640d414a53e303b31dc27c28cdf
git branch --show-current
uv sync --frozen
export CUDA_HOME=/usr/local/cuda
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
  -DBASALT_PYTHON_ENV=OFF -DBASALT_BUILD_BENCH=OFF -DBUILD_TESTING=OFF \
  -DBASALT_MODELS=qwen4exp -DMFLASHKV_ROOT="$PWD/../MFlashKV"
cmake --build build --target basalt -j 8
test -x bin/basalt
~~~

## Serve on loopback

Stop competing GPU workloads. Set `MODEL` to an absolute local model path and `SCRATCH` to an existing directory on a trusted SSD. Use a private key file outside the repository. SSD mode needs `O_TMPFILE`, `O_DIRECT` with 1 KiB transfers, io_uring SQPOLL, registered buffers and pinned host memory. Use GPU or RAM mode if these features are unavailable. Never pass a block device as the scratch directory.

~~~bash
MODEL=/path/to/Qwen4-35B-A3B-NVFP4.basalt
SCRATCH=/path/to/ssd-directory
test -s "$MODEL" && test -d "$SCRATCH"
umask 077
KEY=$(mktemp)
.venv/bin/python -c 'import secrets; print(secrets.token_urlsafe(42))' > "$KEY"
.venv/bin/python experiments/tiered_kv/launch.py --model "$MODEL" \
  --api-key-file "$KEY" --slots 12 --scratch "$SCRATCH"
~~~

The API listens on `http://127.0.0.1:18090/v1` with model alias `qwen4-35b-a3b`. Stop the service with Ctrl+C before the next command. Keep the same shell for the examples. Remove the temporary key after use.

| Slots | GPU KV window per slot with RAM backing | Minimum available MiB | RAM backing from MiB | GPU KV window in SSD mode | SSD free space required |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | Full GPU KV | 10,240 | — | — | — |
| 8 | 49,152 | 17,568 | 26,048 | 20,480 | 14 GiB |
| 12 | 20,480 | 20,768 | 31,744 | 20,480 | 19 GiB |

Window sizes are in tokens. A single slot keeps all KV on the GPUs. Between the minimum and RAM thresholds the multi-slot profiles use SSD backing, growing the RAM prefix in steps of 8,192 tokens per slot. Below the minimum the launcher exits. Disk checks include two sparse files and 4 GiB of headroom. The planner uses Linux `MemAvailable` at startup. Other processes may still cause swapping.

### Try the SSD profile

~~~bash
.venv/bin/python experiments/tiered_kv/launch.py --model "$MODEL" \
  --api-key-file "$KEY" --slots 12 --scratch "$SCRATCH" --budget-mib 30848 --plan-only
~~~

With at least 30,848 MiB available, the preview should show `mode='ssd'` and `host_mib=5280` per GPU rank. It checks the memory plan only. Remove `--plan-only` to launch. On shutdown, positive `file_writes` in `KV_PLACEMENT` confirms KV file traffic. Omit `--budget-mib 30848` for automatic selection. This option lowers the planner estimate without enforcing a process memory cap. Supplying `--scratch` alone still prefers RAM when it fits. Use `--force-ssd` without `--budget-mib` to exercise the SSD with the largest feasible RAM prefix, up to 7,440 MiB per rank.

## Reproduce and check

Run these commands separately in the repository root with the server stopped. The profile test includes the filesystem check when given a scratch directory. The CUDA test compares BF16 scores and selected IDs against the original scorer on deterministic synthetic inputs. The public build passed 14 kernel cases. Check `mode`, `active`, `expert_audits` and every value in `exact` before comparing rates.

~~~bash
.venv/bin/python experiments/tiered_kv/test_profile.py "$SCRATCH"
experiments/tiered_kv/test-kernels.sh
.venv/bin/python experiments/tiered_kv/bench.py --model "$MODEL" --slots 1
.venv/bin/python experiments/tiered_kv/bench.py --model "$MODEL" --slots 8
.venv/bin/python experiments/tiered_kv/bench.py --model "$MODEL" --slots 12
.venv/bin/python experiments/tiered_kv/bench.py --model "$MODEL" --slots 12 \
  --active 2 --budget-mib 30848 --scratch "$SCRATCH"
.venv/bin/python experiments/tiered_kv/bench.py --model "$MODEL" --slots 12 \
  --active 12 --budget-mib 30848 --scratch "$SCRATCH"
.venv/bin/python experiments/tiered_kv/bench.py --model "$MODEL" --slots 12 --force-ssd --scratch "$SCRATCH"
~~~

Commands without a scratch directory require enough available RAM. For a 12-way comparison, check that the automatic run reports RAM. The SSD commands use a capped memory budget for 2 and 12 active streams, then the largest safe RAM prefix for 12. All benchmark commands use 2,048-token prefill chunks and the v0.12.0 reference.
