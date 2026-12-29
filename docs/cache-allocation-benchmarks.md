# Dynamic versus pre-allocated KV cache

Measured on December 29, 2026, using GPT-2 small (`openai-community/gpt2`),
batch size 1, FP32, and an NVIDIA Quadro T2000 (4 GiB). Software: Python 3.12.3,
PyTorch 2.12.0+cu130, Transformers 5.10.2, NVIDIA driver 595.112.07. PyTorch
used four CPU threads on an Intel Core i9-9880H. The source baseline was commit `fc96c88`.

## Method

The benchmark uses Glassbox's custom GPT-2 forward pass and a shared greedy
decode loop for both cache types. The benchmark-only `DynamicKVCache` restores
the update behavior from commit `e46d3dc`: retain the initial K/V tensors,
then concatenate new K/V tensors along the sequence dimension on each step.
The static mode uses the current production `KVCache` unchanged: allocate
1,024 positions per layer, then copy into slices. This isolates the cache
change without comparing different versions of the rest of the runtime.

Each workload has one full warmup per mode, followed by five measured trials
per mode. Execution order alternates between modes across trials and workloads.
Each trial starts with a fresh cache; cache initialization is included in timing
and peak memory. The model remains loaded and the CUDA allocator stays warm.
The prompt repeats the fixed observatory paragraph in `scripts/bench_kv_cache.py`,
truncated to the requested input length. Generation ignores EOS to produce
exactly the requested number of output tokens. All measured trials must return
identical token IDs across both modes or the benchmark fails.

Model loading, tokenization, warmup, final CPU transfer of token IDs, and text
decoding are excluded. These are model/decode-loop measurements, not HTTP or
Engine end-to-end request measurements.

## Metric definitions

- **Tokens/sec:** output tokens divided by synchronized wall time for prompt
  prefill and generation. Reported as output tokens / median trial duration.
- **Time to first token (TTFT):** CUDA event time from generation start through
  first greedy token selection, including cache initialization and prefill.
  Reported as the median of five trials.
- **Inter-token latency (ITL):** CUDA event time between first and last greedy
  selections divided by output tokens minus one; median across trials. This is
  a mean interval within each trial, not a percentile of individual intervals.
  CUDA event latency and synchronized wall-clock throughput have different
  timing boundaries; latency excludes returning token IDs to the host.
- **Peak GPU memory:** maximum `torch.cuda.max_memory_allocated()` across the
  five trials, resetting the peak before each trial. Includes resident model
  weights, cache, logits, and temporary tensors. Excludes CUDA context and
  allocator-reserved but unused memory; this is not `nvidia-smi` memory usage.
- **Cache memory allocated:** unique backing-storage bytes retained by final
  K/V tensors. Shared storage is counted once. This excludes allocator rounding
  and transient allocations during concatenation, which contribute to peak GPU
  memory instead. In a prefill-only dynamic trial, K/V views retain shared QKV
  storage; the measurement accounts for that rather than counting only elements.
- **Cache memory utilized:** bytes corresponding to filled K/V positions at the
  end of generation. The final sampled token has not been forwarded, so the
  cache holds `input_tokens + output_tokens - 1` positions.

All memory figures use MiB (1,048,576 bytes). With 12 layers, 12 heads, a head
dimension of 64 and FP32, each cached position uses 73,728 bytes. Static storage
is therefore 72 MiB for every workload. Allocated and utilized bytes are measured
from the final cache tensors; the formula provides a cross-check.

## Results

| Input | Output | Cache | Tokens/s | TTFT ms | ITL ms | Peak GPU MiB | Allocated KV MiB | Utilized KV MiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 32 | 32 | dynamic | 140.70 | 14.60 | 6.86 | 494.81 | 4.43 | 4.43 |
| 32 | 32 | static | 136.80 | 15.09 | 7.06 | 563.72 | 72.00 | 4.43 |
| 128 | 64 | dynamic | 142.15 | 27.10 | 6.72 | 538.53 | 13.43 | 13.43 |
| 128 | 64 | static | 140.27 | 27.44 | 6.80 | 589.28 | 72.00 | 13.43 |
| 256 | 128 | dynamic | 128.70 | 62.59 | 7.34 | 585.04 | 26.93 | 26.93 |
| 256 | 128 | static | 121.91 | 63.13 | 7.77 | 625.79 | 72.00 | 26.93 |
| 512 | 128 | dynamic | 112.79 | 154.47 | 7.72 | 688.64 | 44.93 | 44.93 |
| 512 | 128 | static | 114.95 | 155.51 | 7.54 | 712.64 | 72.00 | 44.93 |
| 512 | 256 | dynamic | 118.30 | 154.38 | 7.88 | 688.64 | 53.93 | 53.93 |
| 512 | 256 | static | 120.39 | 155.26 | 7.73 | 712.64 | 72.00 | 53.93 |
| 768 | 256 | dynamic | 103.39 | 279.11 | 8.61 | 818.30 | 71.93 | 71.93 |
| 768 | 256 | static | 103.04 | 280.08 | 8.64 | 815.05 | 72.00 | 71.93 |

All 60 measured generations matched token-for-token. Static cache utilization
ranged from 6.15% (32/32) to 99.90% (768/256); the dynamic cache's final storage
was fully utilized for these workloads.

## Interpretation

The pre-allocated implementation did not deliver a consistent throughput gain
on this GPU. Relative to dynamic, static throughput changed by -2.8%, -1.3%,
-5.3%, +1.9%, +1.8%, and -0.3% in workload order. TTFT was slightly higher in
all six cases. These results describe this implementation and hardware, not a
general limit on static caches. No CUDA graphs or compilation were used.

Static allocation trades concatenation for slice copies and fixed capacity.
For short requests, the unused capacity materially increases peak memory:
32/32 used 563.72 MiB versus 494.81 MiB. Near full context, static peak memory
was slightly lower (815.05 versus 818.30 MiB), despite reserving slightly more
final cache storage, because peak memory also includes temporary tensors.
Profiling would be needed to attribute the timing differences to particular
operations.

These are five-trial medians from one warmed run on a laptop GPU. Clocks,
thermals and other host activity were not controlled, and no statistical
significance is claimed for the small differences. Raw per-trial timings,
memory measurements and output IDs are retained in
[cache-allocation-cuda.json](cache-allocation-cuda.json).

## Reproduce

From the repository root, with the GPT-2 weights and vocabulary in the normal
Glassbox model cache:

```bash
uv run python scripts/bench_cache_allocation.py --device cuda --repeats 5 \
  --json docs/cache-allocation-cuda.json
```

The measured run used the existing environment's `.venv/bin/python` directly
with those same arguments. GPU access required running outside the filesystem
sandbox. The script also accepts `--device cpu`, which reports peak GPU memory
as unavailable; CPU measurements are not included in this report.

Validation:

```bash
.venv/bin/python -m pytest -q
```

Result: 111 passed, 1 skipped, 2 deselected. Tests cover dynamic/static output
parity, cache growth, full-context generation, allocated versus utilized bytes,
and shared QKV backing storage in prefill-only generation. The actual CUDA
benchmark additionally checked output parity across every measured trial.
