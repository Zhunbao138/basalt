# Qwen4 at 256K on two RTX 5070 Ti cards

[中文报告](REPORT.zh-CN.md) · [How the cache works](#how-ssd-context-works) · [Build](#build) · [Run a test](#reproduce-and-check) · [Results JSON](validation.json)

**How much context can an NVMe SSD hold while every expert stays on the GPUs?**
With 12 slots configured and a 26,048 MiB host memory budget, the launcher assigns three quarters
of each slot’s packed KV payload to SSD storage. That gives the SSD up to **11.25 GiB** of the
15 GiB payload across all 12 slots. It leaves each conversation’s context limit at 262,144 tokens.

We tested Qwen4-35B-A3B-NVFP4 on two 16 GiB RTX 5070 Ti cards with tensor parallelism and an SN8100.
Every residency audit found all 10,240 expert halves on each GPU. Embeddings, draft buffers, KV scales
and index data can still occupy host RAM.

## What we measured

### Public build

| KV placement | Configured slots | Active full-length requests | Time until all had a first token | Combined decode | IDs matching stock |
|---|---:|---:|---:|---:|---:|
| GPU only | 1 | 1 | 16.72 s | 388.6 tok/s | 256 / 256 |
| GPU, RAM and SN8100 | 12 | 2 | 34.46 s | 337.1 tok/s | 512 / 512 |

[Recorded results](validation.json) cover the [public engine](https://github.com/Zhunbao138/basalt/commit/b62a0be21ad53c6e59108df60df80076e15b638f).
The SSD test kept ten slots idle. A separate HTTP test completed **12 simultaneous short requests**
in SSD mode, each generating 96 tokens. Twelve full-length SSD streams were not benchmarked on this build.
The two rows above use different request counts, so they cannot isolate the cost of SSD access.

### How SSD context works

During prefill, the model computes keys and values for attention. Retaining these tensors lets a later
token use earlier context without repeating the entire prompt. The launcher decides where to keep
them at startup. In the example below, the RAM and SSD ranges are consecutive. The GPU can cache pages
from either range.

| Storage | Per slot in the 12-slot example | Role |
|---|---:|---|
| Pinned host RAM | First 65,536 tokens · 320 MiB | Backs the prefix, so a short chat can finish with zero KV file writes |
| NVMe SSD | Next 196,608 positions · up to 960 MiB | Backs pages beyond the prefix in two anonymous files, one per GPU rank |
| GPU VRAM | 20,480-token working set | Keeps active pages close to the attention kernels |

**Capacity calculation.** A 1 KiB NVFP4 page holds four tokens for one attention layer on one rank.
Across ten such layers and two ranks, a full slot needs 262,144 ÷ 4 × 10 × 2 KiB = 1,280 MiB of
packed K/V. The SSD portion is 960 MiB × 12 = 11.25 GiB at full occupancy. This calculation excludes
scales, indices, checkpoints and other workspaces. The [launcher](launch.py) uses more conservative
free-space checks. The storage split describes capacity, not the volume of data written in a run.

**Page access.** The [writer](../../src/models/qwen4exp/kernels/kv_disk.cpp) splits completed pages at
the prefix boundary and retains scales in RAM. Sparse attention selects historical positions.
The [GPU cache](../../src/models/qwen4exp/kernels/kv_stream.cu) uses MiniMax MFlashKV’s CUDA PureLRU
to track resident pages. A miss can require a RAM transfer or an SSD read through
[io_uring](../../src/models/qwen4exp/kernels/gpu_ring.cu). Linux and its NVMe driver manage the device.
The public version uses a filesystem directory and requires no raw partition.

**Lifetime.** Files contain state derived from prompts. Use trusted local storage. The files are anonymous
and disappear on final close. They cannot restore chats after a restart. Each SSD slot owns its cache state.

### Did the RAM prefix help?

We ran two full-length requests in the same 12-slot development configuration before and after enabling
the mapped prefix at 256K. Both runs matched all 512 reference token IDs.

| Development run | SSD read requests | Combined decode |
|---|---:|---:|
| Without the mapped prefix | 107,823 | 327.0 tok/s |
| With 65,536 tokens per slot in RAM | 57,870 | 341.8 tok/s |

The prefix cut read requests by **46.3%**. Decode rose **4.5%** in this pair of runs.
The writer counted 640 MiB of logical KV writes to host RAM and about 1,920 MiB to the SSD across
the two active streams. Those counters exclude other filesystem traffic. The public build’s 337.1 tok/s
above is a separate run.

## Choosing a concurrency level

When the complete KV backing fits in RAM, the launcher avoids SSD files. On our development builds,
8 slots delivered 98.9% of the aggregate decode throughput of 12 slots. Eight slots also gave each
request more decode bandwidth and reduced the time until the last request started generating.

| RAM profile | Active slots | Prefill tok/s | All streams started | Combined decode tok/s | Mean tok/s per request |
|---|---:|---:|---:|---:|---:|
| Earlier | 8 | 14,698 | 142.69 s | 718.2 | 89.8 |
| Updated | 8 | 14,952 | 140.62 s | 725.1 | 90.6 |
| Earlier | 12 | 14,726 | 213.61 s | 728.8 | 60.7 |
| Updated | 12 | 14,941 | 210.57 s | 733.4 | 61.1 |

The updated 8- and 12-slot runs matched 2,048 and 3,072 reference IDs respectively.
Each row represents one run. The 12-slot run left about 347 MiB free on the primary GPU.
In a separate one-slot ABBA comparison, stock and development builds averaged 388.2 and
387.6 tok/s respectively. Time to first token averaged 16.834 and 16.758 seconds.
We saw no clear single-stream decode gain.

## Coding and follow-up latency

We timed loopback HTTP requests from submission to the first visible text, excluding model load.
These development runs used interactive scheduling and a warm prefix for follow-ups.

| Workload | First visible text |
|---|---:|
| One 258,048-token source-code prompt | 16.57 s |
| Three consecutive follow-ups | 70, 56 and 58 ms |
| Eight concurrent coding tasks, about 4,959 input tokens each, RAM | 1.71 s mean |
| Twelve concurrent coding tasks of the same size, RAM | 2.25 s mean |
| Twelve concurrent coding tasks of the same size, SSD mode | 5.10 s mean |

The short SSD-mode tasks recorded zero KV file writes. Unlike RAM mode, SSD mode kept each slot’s
prefix separate. The latency difference therefore includes the cost of rereading shared source text.
The generated helper passed 124 checks. Both stock and experimental builds gave the same incorrect
answer to one follow-up about a strict upper bound.

## Test design and limits

- **Full-length runs.** Each stream had 261,880 prompt tokens, 256 greedy outputs and eight positions for
  speculative lookahead. We suppressed EOS, disabled prompt caching and used 4,096-token prefill chunks.
  Timing started after loading. Joint decode counts tokens after the last stream’s first token through
  the first stream to finish. It excludes prefill and the remaining streams’ final tokens.
- **Output checks.** The [reference hashes](reference.json) came from four groups of three streams on
  [stock Basalt](https://github.com/jesdga95/basalt/tree/8bcc189a36b3221a4a7acf50739bea692f422b2f).
  The stock build could not fit 12 full GPU caches at once. The grouped checks cover these inputs,
  model pack and decoding settings. Sample parity makes no guarantee about other workloads.
- **Numerics.** Prefill packs BF16 operands in idle tensor-parallel scratch and retains the FP32 index.
  Decode uses 12-bit filtering and FP32 rescoring. We checked 7,424,620 selected IDs with zero differences.
  A 6-bit configuration with a different FP32 prefix needed 81.5 million FP32 fetches versus 11.2 million
  and reached 509.3 tok/s at 12 slots. The KV format remained NVFP4 in both tests.
- **Prefix sharing.** A development version sharing a 4,891-token boundary changed two of eight code
  answers. The RAM path now shares complete 4,096-token chunks and preserves the turn boundary.

## SSD 上下文缓存

[阅读中文实测报告](REPORT.zh-CN.md) · [查看 SSD 配置示例](#try-the-ssd-profile)

## Build

The tested setup used CUDA 13.2, Linux 7.0, a local ext4 filesystem and a source build for SM120.
Install a CUDA-compatible C++20 compiler, CMake, Ninja, Git, recent Linux headers and uv.
The CUDA LRU is built from [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV/tree/dd5f95365746e640d414a53e303b31dc27c28cdf)
under its [MIT license](https://github.com/MiniMax-AI/MFlashKV/blob/dd5f95365746e640d414a53e303b31dc27c28cdf/LICENSE).
Keep its checkout separate. Model weights and a CUDA runtime are not bundled.

~~~bash
git clone --single-branch --branch qwen4-tp2-tiered-kv https://github.com/Zhunbao138/basalt.git basalt-tiered
git clone https://github.com/MiniMax-AI/MFlashKV.git
git -C MFlashKV checkout --detach dd5f95365746e640d414a53e303b31dc27c28cdf
cd basalt-tiered
uv sync --frozen
export CUDA_HOME=/usr/local/cuda
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120 -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
  -DBASALT_PYTHON_ENV=OFF -DBASALT_BUILD_BENCH=OFF -DBUILD_TESTING=OFF \
  -DBASALT_MODELS=qwen4exp -DMFLASHKV_ROOT="$PWD/../MFlashKV"
cmake --build build --target basalt -j 8
~~~

## Serve on loopback

Set `MODEL` to the absolute path of your Qwen4 NVFP4 Basalt file. Use a private key file outside the checkout.
Set `SCRATCH` to an existing directory on a local SSD if spill is needed. The directory must support
`O_TMPFILE`, `O_DIRECT` with 1 KiB transfers, and the system must allow io_uring SQPOLL, registered buffers
and pinned host memory. Skip SSD mode on hosts that restrict these features. The one-slot profile always keeps KV in VRAM.

~~~bash
umask 077
KEY=$(mktemp)
.venv/bin/python -c 'import secrets; print(secrets.token_urlsafe(42))' > "$KEY"
.venv/bin/python experiments/tiered_kv/launch.py --model "$MODEL" \
  --api-key-file "$KEY" --slots 8 --scratch "$SCRATCH"
~~~

The endpoint is `http://127.0.0.1:18090/v1` and the model alias is `qwen4-35b-a3b`.
Pass `--plan-only` to preview memory selection. Stop the server before running benchmarks.
Remove the temporary API key after use.

| Slots | GPU KV window per slot | RAM-only backing at or above | Minimum MemAvailable |
|---:|---:|---:|---:|
| 1 | Entire context | GPU KV only | 10,240 MiB |
| 8 | 49,152 tokens | 26,048 MiB | 17,568 MiB |
| 12 | 20,480 tokens | 35,872 MiB | 22,432 MiB |

Below the RAM threshold the SSD profiles keep 20,480 tokens per slot on device and assign the host prefix
in increments of 8,192 tokens per slot. Selection happens at startup. The budget guides placement and does not enforce a process memory limit.
At 12 slots, allow 19 GiB free on the scratch volume for two sparse files and a safety margin. Files disappear on close.
Do not point the launcher at a block device. Other processes can cause memory pressure or swapping.
Stop other GPU workloads before running. The measured 12-slot run left only about 347 MiB free on the primary card.

### Try the SSD profile

After building, set `MODEL`, `KEY` and `SCRATCH` as described above. Preview the 12-slot plan before loading the model.

~~~bash
.venv/bin/python experiments/tiered_kv/launch.py --model "$MODEL" \
  --api-key-file "$KEY" --slots 12 --scratch "$SCRATCH" --budget-mib 26048 --plan-only
~~~

With sufficient available RAM this prints `mode='ssd'` and `host_mib=1920` per GPU rank.
Remove `--plan-only` to start the server. Omit `--budget-mib 26048` for normal automatic selection.
Supplying `--scratch` alone leaves RAM backing enabled when it fits. The plan preview checks the
memory budget only. On shutdown, check the engine log for `KV_PLACEMENT` and a positive
`file_writes` count to confirm that a workload actually reached SSD storage.

## Reproduce and check

~~~bash
.venv/bin/python experiments/tiered_kv/test_profile.py "$SCRATCH"
experiments/tiered_kv/test-kernels.sh
.venv/bin/python experiments/tiered_kv/bench.py --model "$MODEL" --slots 1
.venv/bin/python experiments/tiered_kv/bench.py --model "$MODEL" --slots 8
.venv/bin/python experiments/tiered_kv/bench.py --model "$MODEL" --slots 12
.venv/bin/python experiments/tiered_kv/bench.py --model "$MODEL" --slots 12 \
  --active 2 --budget-mib 26048 --scratch "$SCRATCH"
~~~

The kernel test uses deterministic synthetic rows and compares BF16 scores and selected IDs against the original scorer.
The grouped benchmark rotates the repository's public token fixtures and hashes comma-separated decimal IDs with SHA-256.
[Reference hashes](reference.json) come from a stock build at the pinned Basalt revision, run in four groups of three
because a full GPU KV cache could not fit 12 such prompts. A different model pack, GPU, driver, chunk size or
speculative schedule can change the result. Check the printed per-stream comparisons before interpreting throughput.
