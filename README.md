# Glassbox

Glassbox is a local LLM inference server that runs models on CPU or CUDA through an OpenAI-compatible completions API. It is a learning project that starts with a working server and progressively opens up each layer, from HTTP requests and token generation to model execution and device memory.

The first version delegated generation to Hugging Face `model.generate()`. Today, Glassbox owns the greedy decode loop, custom GPT-2 and SmolLM2 forward passes, and preallocated attention key/value caches. PyTorch executes the tensor operations; Transformers still supplies model components, configuration, tokenizers, and reference implementations for correctness checks.

## Recent progress

- **Custom model execution:** GPT-2 now has an explicit forward pass covering embeddings, attention, causal and padding masks, residual connections, and output logits. The new `HuggingFaceTB/SmolLM2-360M-Instruct` path adds rotary position embeddings and grouped-query attention.
- **Owned KV-cache storage:** GPT-2 and SmolLM2 share a [StaticCache](src/glassbox/runtime/cache/static.py) that allocates capacity up front and appends keys and values with slice copies. It tracks each layer's sequence length and rejects capacity overflow. SmolLM2 stores only its key/value heads before expanding them for attention.
- **Context validation:** the engine checks the tokenized prompt plus the requested generation budget against the model's context limit before prefill.
- **Local loading:** the runtime downloads configuration and safetensors weights into `~/.cache/glassbox/models/<model-name>/`, maps checkpoint parameters, and handles tied embeddings. Tokenizer serialization preserves special tokens and chat templates; missing required files are fetched on subsequent loads, and the engine reads the tokenizer locally.
- **Correctness coverage:** tiny CPU models compare both custom forward passes against Transformers, including masked prefill and cached single-token or multi-token decoding. Cache tests cover storage properties, growth, and overflow. SmolLM2 tests exercise both grouped-query and multi-head attention.
- **Measurement and diagnostics:** a dynamic-versus-preallocated cache benchmark records output parity, throughput, latency, and allocated versus utilized memory. Engine and Runtime logs now have colored component prefixes and more detailed loading and decode diagnostics.

## How it works

```text
+-----------------------------------------------------------+
| Client                                                    |
|                                                           |
| - Send a model ID and prompt to /v1/completions           |
| - Set device and max_tokens per request                   |
| - Read generated text, token usage, and glassbox_metrics  |
+-----------------------------------------------------------+
                              |
                              v
+-----------------------------------------------------------+
| Server (FastAPI)                                          |
|                                                           |
| - Validate JSON with Pydantic and apply request defaults  |
| - GET /health and /v1/models                              |
| - POST /v1/completions runs inference                     |
| - POST /v1/chat/completions returns a mock response       |
+-----------------------------------------------------------+
                              |
                              v
+-----------------------------------------------------------+
| Engine                                                    |
|                                                           |
| - Apply the tokenizer's chat template when available      |
| - Prefill with all prompt token IDs                       |
| - Decode with one new token and the request's KV cache    |
| - Select tokens by greedy argmax until EOS or max_tokens  |
+-----------------------------------------------------------+
                              |
                              v
+-----------------------------------------------------------+
| Runtime (custom forward passes on PyTorch)                 |
|                                                           |
| - Load and reuse one resident model                       |
| - Move token IDs and attention mask to the device         |
| - Run GPT-2 or SmolLM2 in torch.inference_mode()            |
| - Own preallocated per-layer KV-cache tensors              |
| - Return logits, updated KV cache, and CUDA memory stats  |
+-----------------------------------------------------------+
                              |
                              v
+-----------------------------------------------------------+
| Hardware                                                  |
|                                                           |
| - CPU holds weights and KV tensors in system RAM          |
| - CUDA GPU holds weights and KV tensors in VRAM           |
| - FP32 inference on both devices                          |
| - Target GPU is a 4 GiB NVIDIA Quadro T2000               |
+-----------------------------------------------------------+
```

- **Server** uses FastAPI to validate requests and return generated text, token usage, latency, throughput, and device metrics.
- **Engine** formats and tokenizes the prompt, runs a full prompt prefill, then sends one new token per decode step with the request's KV cache. It selects tokens with greedy argmax and stops at an end-of-sequence token or the requested limit.
- **Runtime** loads one model at a time, places weights and inputs on CPU or CUDA, and returns logits, the updated Glassbox KV cache, and CUDA memory metrics. Inference currently uses FP32 on both devices.

## Quick start

Glassbox requires Python 3.12 or newer and uv. [Install uv](https://docs.astral.sh/uv/getting-started/installation/)

```bash
uv sync
uv run glassbox
```

Send a completion request to the local server at `http://127.0.0.1:8000`.

```bash
curl http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"openai-community/gpt2","prompt":"The future of computing is","max_tokens":32}'
```

The request's `model` field selects the model. The first request downloads missing files and loads its weights; subsequent requests reuse them while that model is resident. The current supported models are `openai-community/gpt2` and `HuggingFaceTB/SmolLM2-360M-Instruct`. The earlier DistilGPT-2, GPT-2 Medium, GPT-Neo, Qwen, and TinyLlama entries are disabled while execution moves to custom model implementations. [Model configuration](src/glassbox/config.py)

To use SmolLM2, send the same endpoint an instruction prompt:

```bash
curl http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"HuggingFaceTB/SmolLM2-360M-Instruct","prompt":"Explain why the sky is blue in one sentence.","max_tokens":64}'
```

The engine applies the tokenizer's chat template when one is available. Generation remains greedy (`temperature=0`), with one request sequence at a time and no streaming.

- `GET /health` reports model load status, device, dtype, and model load time.
- `GET /v1/models` currently lists GPT‑2.
- `POST /v1/chat/completions` currently returns a placeholder response. Use `/v1/completions` for inference, including with instruction-tuned models.

| Environment variable | Default | Purpose |
| --- | --- | --- |
| `GLASSBOX_DEVICE` | `cpu` | Default execution device. Use `cuda` for GPU inference. |
| `GLASSBOX_MAX_TOKENS` | `64` | Default generation limit. Accepts 1–128. |
| `GLASSBOX_LOGGING_LEVEL` | `INFO` | Glassbox logging level. Accepts `INFO` or `DEBUG`. |

A completion request can override the defaults with `device` and `max_tokens`.

## KV-cache benchmarks

### Cached versus uncached baseline

The results below were recorded before the custom forward passes and preallocated caches were introduced. They are a historical baseline, not measurements of the current runtime; rerunning the commands uses the current implementation.

The benchmark uses GPT‑2 in FP32 with batch size one across six workloads spanning 32–768 prompt tokens and 32–256 generated tokens. Each trial starts with loaded weights and tokenized inputs after warmup. Suite throughput is total generated tokens divided by total prefill and decode time. Each latency column in the summary shows the median across the six workloads.

| Device | Uncached tok/s | Cached tok/s | Speedup | Uncached TTFT (ms) | Cached TTFT (ms) | Uncached ITL (ms) | Cached ITL (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Intel Core i9‑9880H | 1.55 | 30.92 | **19.90×** | 469.65 | 359.57 | 506.81 | 29.96 |
| NVIDIA Quadro T2000 | 6.23 | 109.18 | **17.52×** | 84.80 | 85.85 | 111.28 | 7.76 |

Time to first token (TTFT) measures the time from the start of inference through selection of the first token. Average inter-token latency (ITL) divides the time from the first to the last token by the number of gaps between them. The CPU uses a wall clock and the GPU uses CUDA stream events for both latency metrics.

| Device | Prompt tokens | Generated tokens | Uncached TTFT (ms) | Cached TTFT (ms) | Uncached ITL (ms) | Cached ITL (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| i9‑9880H | 32 | 32 | 28.99 | 88.83 | 109.09 | 37.53 |
| i9‑9880H | 128 | 64 | 211.61 | 213.05 | 284.52 | 37.50 |
| i9‑9880H | 256 | 128 | 470.37 | 256.85 | 415.56 | 25.90 |
| i9‑9880H | 512 | 128 | 468.93 | 462.28 | 598.06 | 28.22 |
| i9‑9880H | 512 | 256 | 519.94 | 518.87 | 667.26 | 28.69 |
| i9‑9880H | 768 | 256 | 727.36 | 723.37 | 915.46 | 31.22 |
| T2000 | 32 | 32 | 14.11 | 14.26 | 15.56 | 6.77 |
| T2000 | 128 | 64 | 25.39 | 25.78 | 47.39 | 6.80 |
| T2000 | 256 | 128 | 54.40 | 55.93 | 75.96 | 7.00 |
| T2000 | 512 | 128 | 115.20 | 115.76 | 146.60 | 8.51 |
| T2000 | 512 | 256 | 122.28 | 123.35 | 171.75 | 8.80 |
| T2000 | 768 | 256 | 191.77 | 192.88 | 245.33 | 9.95 |

The largest workload retained about 72 MiB of KV tensors and increased peak CUDA allocation by about 5 MiB. The CPU uses one trial per mode with eight PyTorch threads. The GPU uses the median of three trials per workload and mode for each timing metric. [Benchmark runner](scripts/bench_kv_cache.py)

```bash
uv run python scripts/bench_kv_cache.py --device cpu --cpu-threads 8 --repeats 1
uv run python scripts/bench_kv_cache.py --device cuda --repeats 3
```

### Dynamic versus preallocated cache

The December 29 benchmark isolates cache allocation using the custom GPT-2 forward pass on the Quadro T2000, in FP32 with batch size one. It compares concatenating K/V tensors on each step with the production cache's preallocated 1,024-position storage. Each of six workloads has a warmup and five measured trials per mode; all 60 measured generations matched token-for-token.

| Prompt / output tokens | Dynamic tok/s | Preallocated tok/s | Dynamic peak GPU MiB | Preallocated peak GPU MiB |
| --- | ---: | ---: | ---: | ---: |
| 32 / 32 | 140.70 | 136.80 | 494.81 | 563.72 |
| 128 / 64 | 142.15 | 140.27 | 538.53 | 589.28 |
| 256 / 128 | 128.70 | 121.91 | 585.04 | 625.79 |
| 512 / 128 | 112.79 | 114.95 | 688.64 | 712.64 |
| 512 / 256 | 118.30 | 120.39 | 688.64 | 712.64 |
| 768 / 256 | 103.39 | 103.04 | 818.30 | 815.05 |

Preallocation did not produce a consistent throughput improvement in this run: changes ranged from -5.3% to +1.9%. It reserves 72 MiB of KV storage for every workload, increasing peak memory for short requests; near full context, peak memory was slightly lower than with dynamic allocation. These are warmed model/decode-loop measurements, excluding loading, tokenization, and HTTP overhead, with no claim of statistical significance for small timing differences. See the [full methodology and latency results](docs/cache-allocation-benchmarks.md) and [raw trials](docs/cache-allocation-cuda.json).

```bash
uv run python scripts/bench_cache_allocation.py --device cuda --repeats 5 \
  --json /tmp/glassbox-cache-allocation.json
```

This allocation benchmark currently requires `vocab.json` and `merges.txt` in the local GPT-2 model directory, in addition to the runtime's required model and tokenizer files. It also accepts `--device cpu`.

## Where it's going

The MVP target is to serve `TinyLlama/TinyLlama-1.1B-Chat-v1.0` end to end on a 4 GiB Quadro T2000 with all weights on the GPU. The roadmap also covers model-backed chat completions, separate prefill and decode timings, streaming, batching, and lower-level execution. [Project plan](docs/project-plan.md)

## Development

```bash
uv run pytest
uv run pytest -m model
uv build
```

The default test run excludes tests marked `model` and covers API behavior, configuration, loading, engine logic, custom forward-pass parity with tiny CPU models, KV-cache behavior, and benchmark helpers. The opt-in model tests load GPT-2 and compare Glassbox token IDs with Hugging Face greedy generation on CPU and, when available, CUDA. SmolLM2's forward-pass parity tests use tiny CPU weights; they do not establish full-checkpoint GPU performance.
