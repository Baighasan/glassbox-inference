"""Compare the historical dynamic KV cache with the production static cache.

Run: uv run python scripts/bench_cache_allocation.py --device cuda
"""

import argparse
import json
import platform
import statistics
from dataclasses import asdict
from pathlib import Path

import torch
import transformers
from transformers import GPT2Tokenizer

from bench_kv_cache import MIB, PROMPT, WORKLOADS, _measure
from glassbox.config import DEFAULT_MODEL
from glassbox.runtime.runtime import Runtime


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.repeats < 1 or args.cpu_threads < 1:
        parser.error("repeats and CPU threads must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    torch.set_num_threads(args.cpu_threads)
    runtime = Runtime()
    runtime.set_device(args.device)
    model = runtime.load(DEFAULT_MODEL).eval()
    model_dir = runtime.model_files_directory / DEFAULT_MODEL.partition("/")[2]
    vocab = json.loads((model_dir / "vocab.json").read_text())
    merges = [
        tuple(line.split())
        for line in (model_dir / "merges.txt").read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]
    tokenizer = GPT2Tokenizer(vocab=vocab, merges=merges)
    prompt = tokenizer.encode(PROMPT, add_special_tokens=False)
    max_input = max(length for length, _ in WORKLOADS)
    ids = torch.tensor(
        [(prompt * (max_input // len(prompt) + 1))[:max_input]],
        device=args.device,
    )
    report = {
        "model": DEFAULT_MODEL, "device": args.device,
        "hardware": (
            torch.cuda.get_device_name()
            if args.device == "cuda" else platform.processor()
        ),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "python": platform.python_version(), "dtype": str(next(model.parameters()).dtype),
        "cpu_threads": args.cpu_threads, "repeats": args.repeats, "workloads": [],
    }
    metadata = {k: v for k, v in report.items() if k != "workloads"}
    print(json.dumps(metadata), flush=True)
    print(
        "| Input | Output | Cache | Tokens/s | TTFT ms | ITL ms | "
        "Peak GPU MiB | Allocated KV MiB | Utilized KV MiB |"
    )
    print("|" + " ---: |" * 9, flush=True)
    for index, (input_tokens, output_tokens) in enumerate(WORKLOADS):
        prompt_ids = ids[:, :input_tokens]
        # Warm both modes at the actual workload shape before measuring.
        for mode in ("dynamic", "static"):
            _measure(model, prompt_ids, output_tokens, True, cache_mode=mode)
        trials = {"dynamic": [], "static": []}
        for repeat in range(args.repeats):
            modes = ("dynamic", "static")
            if (index + repeat) % 2:
                modes = tuple(reversed(modes))
            for mode in modes:
                trials[mode].append(
                    _measure(model, prompt_ids, output_tokens, True, cache_mode=mode)
                )
        reference = trials["dynamic"][0].generated_ids
        if any(
            t.generated_ids != reference
            for group in trials.values() for t in group
        ):
            raise RuntimeError(f"Greedy output mismatch for {input_tokens}/{output_tokens}")
        report["workloads"].append({
            "input_tokens": input_tokens, "output_tokens": output_tokens,
            "outputs_match": True,
            "trials": {mode: [asdict(t) for t in group] for mode, group in trials.items()},
        })
        for mode, group in trials.items():
            seconds = statistics.median(t.seconds for t in group)
            ttft = statistics.median(t.ttft_ms for t in group)
            itl = statistics.median(t.itl_ms for t in group)
            peak = (
                f"{max(t.peak_bytes for t in group) / MIB:.2f}"
                if args.device == "cuda" else "n/a"
            )
            print(
                f"| {input_tokens} | {output_tokens} | {mode} | "
                f"{output_tokens / seconds:.2f} | {ttft:.2f} | {itl:.2f} | "
                f"{peak} | {group[0].cache_allocated_bytes / MIB:.2f} | "
                f"{group[0].cache_bytes / MIB:.2f} |",
                flush=True,
            )
        if args.json:
            args.json.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
