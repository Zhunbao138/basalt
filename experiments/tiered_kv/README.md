# Qwen4 on two Blackwell GPUs with 256K per slot

This experimental branch of [Basalt](https://github.com/jesdga95/basalt/tree/8bcc189a36b3221a4a7acf50739bea692f422b2f)
keeps every expert shard on the GPUs and lets key/value history spill to host RAM and then an SSD.
It targets Linux x86-64, two 16 GiB RTX 5070 Ti cards, and Qwen4-35B-A3B-NVFP4.
The launch profiles require 1, 8 or 12 slots of **262,144 tokens each**, including generation and speculative lookahead.
The fork changes the Qwen4 build and serving paths. Use an isolated checkout for testing.
The upstream build instructions for other platforms do not apply to this experiment.

## What changed

- The prefill scorer packs its BF16 operands in idle TP scratch. It handles strided device rows and retains a reusable prefix of mapped rows for subsequent chunks. The FP32 index remains available for exact rescoring.
- Decoding uses a compact index and conservative bounds to discard candidates. The 256K profiles use 12-bit filtering with NVFP4 KV. The filter width and the precision of stored K/V are independent.
- In RAM mode, simultaneous requests share complete native 4,096-token prompt chunks. An earlier version sharing an arbitrary 4,891-token boundary changed two out of eight code answers. The current profile keeps the original turn boundary.
- On SSD, each slot owns its cache state. A prefix of whole pages is mapped in host RAM. Cold KV payload goes to two bounded anonymous files. The GPU feeds Linux io_uring queues with fixed files and buffers. The kernel and NVMe driver retain control of the device. The public version has no raw partition or device-mapper mode.
- Each card must hold all 10,240 expert halves. Startup checks the granted context, slots and expert counts. Runtime audits also check the device maps. Non-expert allocations, including embeddings and draft buffers, can still use RAM.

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
and pinned host memory. Skip SSD mode on hosts that restrict these features.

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
in increments of 8,192 tokens per slot. Selection happens at startup. The budget is an estimate, not an OS memory limit.
At 12 slots, allow 19 GiB free on the scratch volume for two sparse files and a safety margin. Files disappear on close.
Do not point the launcher at a block device. Other processes can cause memory pressure or swapping.
Stop other GPU workloads before running. The measured 12-slot run left only about 347 MiB free on the primary card.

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

## Measurements on the original test setup

Each stream has 261,880 prompt tokens plus 256 greedy output tokens. The run reserves eight positions for speculation,
uses a 4,096-token prefill chunk, suppresses EOS and disables prompt caching. Timing starts after engine load.
Joint throughput counts only tokens emitted after every stream has started and through the first stream to finish.
The interactive server uses a different admission schedule.

| Profile | Prefill tok/s | All streams started (s) | Joint decode tok/s | Mean per stream |
|---|---:|---:|---:|---:|
| Stock, 1 slot | 15,569 | 16.834 | 388.2 | 388.2 |
| Experiment, 1 slot | 15,642 | 16.758 | 387.6 | 387.6 |
| Earlier RAM profile, 8 slots | 14,698 | 142.687 | 718.2 | 89.8 |
| RAM, 8 slots | 14,952 | 140.617 | 725.1 | 90.6 |
| Earlier RAM profile, 12 slots | 14,726 | 213.610 | 728.8 | 60.7 |
| RAM, 12 slots | 14,941 | 210.570 | 733.4 | 61.1 |

Single-stream figures average two runs per build in ABBA order. Decode was essentially unchanged.
The 8- and 12-slot comparisons are single runs against earlier local RAM builds, with 2,048 and 3,072 generated IDs
matching stock respectively. A 6-bit alternative with a different FP32 prefix fetched 81.5 million FP32 rows and
reached 509.3 tok/s at 12 slots, compared with 11.2 million fetches for the 12-bit configuration.
The filtering check compared 7,424,620 selected IDs across the two GPUs with no mismatches.

On an SN8100 with 12 configured slots and **two active full-length requests**, mapping 65,536 tokens per slot
reduced SSD read requests from 107,823 to 57,870. The engine counted 640 MiB of logical KV writes to host RAM
and about 1,920 MiB to disk. Joint decode went from 327.0 to 341.8 tok/s. Both runs matched all 512 baseline IDs.
The 733.4 tok/s figure above is for RAM backing.

For a separate loopback HTTP task, a 258,048-token source-code prompt took 16.57 s to first visible text.
Three short follow-ups took 70, 56 and 58 ms with a warm prefix. Eight simultaneous code requests of about
4,959 input tokens averaged 1.71 s to first text. Twelve averaged 2.25 s. The generated helper passed 124 checks,
but both builds answered one follow-up incorrectly. Matching IDs only establishes parity on the tested inputs.

These measurements were taken on local development builds before making the launch paths portable.
The public branch is experimental. It depends on Linux facilities and uses internal environment settings that would
need further work for upstream integration. Feedback is most useful with GPU model, driver, free RAM, profile,
time to first token, throughput and the boolean parity results. Please leave out keys, prompts and local paths.

## Validation of the public code

[Fresh build results](validation.json) include 14 CUDA parity cases on two GPUs, 388.6 tok/s for a full-length single
stream and 337.1 tok/s combined for two full-length streams with SSD backing and 12 slots configured.
All three streams matched the reference hashes. Short HTTP checks completed 8 concurrent requests with RAM backing
and 12 with SSD backing. Each generated 96 tokens. These checks verify the launcher and residency at both widths.
The larger throughput table above records earlier full-length runs.
