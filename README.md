# Glassbox

Glassbox is a local LLM inference server that runs models on CPU or CUDA through an OpenAI-compatible completions API. It is a learning project that starts with a working server and progressively opens up each layer, from HTTP requests and token generation to model execution and device memory.

The first version delegated generation to Hugging Face `model.generate()`. Today, Glassbox owns the greedy decode loop, reuses attention keys and values across decoding steps, and uses PyTorch and Transformers for the model forward pass.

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
| Runtime (PyTorch + Transformers)                          |
|                                                           |
| - Load and reuse one resident model                       |
| - Move token IDs and attention mask to the device         |
| - Run the model forward in torch.inference_mode()         |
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
- **Runtime** loads one model at a time, places weights and inputs on CPU or CUDA, and returns logits, the updated Transformers cache, and CUDA memory metrics. Inference currently uses FP32 on both devices.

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

The request's `model` field selects the model. The first request loads its weights, and subsequent requests reuse them while that model is resident. Accepted models include GPT‑2, DistilGPT‑2, GPT‑2 Medium, GPT‑Neo 125M, Qwen2.5 0.5B Instruct, and TinyLlama 1.1B Chat. [Exact model IDs](src/glassbox/config.py)

- `GET /health` reports model load status, device, dtype, and model load time.
- `GET /v1/models` currently lists GPT‑2.
- `POST /v1/chat/completions` currently returns a placeholder response. Use `/v1/completions` for inference, including with instruction-tuned models.

| Environment variable | Default | Purpose |
| --- | --- | --- |
| `GLASSBOX_DEVICE` | `cpu` | Default execution device. Use `cuda` for GPU inference. |
| `GLASSBOX_MAX_TOKENS` | `64` | Default generation limit. Accepts 1–128. |
| `GLASSBOX_LOGGING_LEVEL` | `INFO` | Glassbox logging level. Accepts `INFO` or `DEBUG`. |

A completion request can override the defaults with `device` and `max_tokens`.

## KV-cache benchmark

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

## Where it's going

The MVP target is to serve `TinyLlama/TinyLlama-1.1B-Chat-v1.0` end to end on a 4 GiB Quadro T2000 with all weights on the GPU. The roadmap also covers model-backed chat completions, separate prefill and decode timings, streaming, batching, and lower-level execution. [Project plan](docs/project-plan.md)

## Development

```bash
uv run pytest
uv run pytest -m model
uv build
```

The model tests compare Glassbox token IDs with Hugging Face greedy generation on CPU and, when available, CUDA.
