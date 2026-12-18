import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel

from glassbox.runtime.gpt2.gpt2 import Gpt2


SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "bench_kv_cache.py"
spec = importlib.util.spec_from_file_location("bench_kv_cache", SCRIPT)
assert spec is not None and spec.loader is not None
bench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bench)


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> Gpt2:
    with torch.random.fork_rng():
        torch.manual_seed(7)
        config = GPT2Config(
            vocab_size=17, n_positions=32, n_embd=8, n_layer=2, n_head=2
        )
        reference = GPT2LMHeadModel(config).eval()
    monkeypatch.setattr(Gpt2, "_load_gpt2", lambda self, model_dir: reference)
    return Gpt2(config, Path("unused")).eval()


@pytest.mark.parametrize("output_tokens", [1, 4])
def test_measure_custom_cache(model: Gpt2, output_tokens: int) -> None:
    prompt = torch.tensor([[1, 2, 3]])
    cached = bench._measure(model, prompt, output_tokens, use_cache=True)
    uncached = bench._measure(model, prompt, output_tokens, use_cache=False)

    assert cached.generated_ids == uncached.generated_ids
    assert len(cached.generated_ids) == output_tokens
    # Two tensors per layer, with all heads and all forwarded tokens.
    expected_bytes = (
        2 * model.config.n_layer * model.config.n_embd
        * (prompt.shape[1] + output_tokens - 1)
        * next(model.parameters()).element_size()
    )
    assert cached.cache_bytes == expected_bytes
    assert uncached.cache_bytes == 0
    assert cached.seconds > 0
    assert cached.ttft_ms >= 0
    if output_tokens == 1:
        assert cached.itl_ms is None
    else:
        assert cached.itl_ms >= 0


def test_device_report_uses_custom_model(
    model: Gpt2, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    runtime = SimpleNamespace(set_device=lambda device: None, load=lambda name: model)
    tokenizer = SimpleNamespace(encode=lambda *args, **kwargs: [1, 2, 3])
    monkeypatch.setattr(bench, "Runtime", lambda: runtime)
    monkeypatch.setattr(bench.AutoTokenizer, "from_pretrained", lambda name: tokenizer)

    bench._bench_device("cpu", ((3, 2),), repeats=1)

    output = capsys.readouterr().out
    assert "torch.float32" in output
    assert "KV MiB" in output
    assert "Suite throughput (2 generated tokens)" in output
