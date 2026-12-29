import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import Cache

from glassbox.config import DEFAULT_MODEL
from glassbox.engine.engine import Engine
from glassbox.engine.exceptions import UnsupportedModelError


class FakeTokenizer:
    chat_template = None

    def __init__(self, prompt_ids: list[int], eos_token_id: int | list[int] | None) -> None:
        self.prompt_ids = prompt_ids
        self.eos_token_id = eos_token_id

    def __call__(
        self,
        text: str,
        return_tensors: str = "pt",
        add_special_tokens: bool = True,
    ) -> SimpleNamespace:
        del text, return_tensors, add_special_tokens
        input_ids = torch.tensor([self.prompt_ids])
        return SimpleNamespace(input_ids=input_ids, attention_mask=torch.ones_like(input_ids))

    def decode(self, token_ids: torch.Tensor, skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        return " ".join(str(int(token_id)) for token_id in token_ids.tolist())


class FakeRuntime:
    def __init__(self, next_ids: list[int]) -> None:
        self.next_ids = next_ids
        self.forward_calls = 0
        self.load_calls = 0
        self.device = "cpu"
        self.dtype = torch.float32
        self.model: object | None = None
        self.model_name: str | None = None
        self.model_load_seconds: float | None = None

    def set_device(self, device: str) -> None:
        self.device = device

    def load(self, model_name: str) -> object:
        self.load_calls += 1
        self.model_name = model_name
        self.model = SimpleNamespace(config=SimpleNamespace(n_positions=512))
        self.model_load_seconds = 0.1
        return self.model

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        past_key_values: Cache | None,
    ) -> SimpleNamespace:
        del attention_mask
        token_id = self.next_ids[self.forward_calls]
        self.forward_calls += 1
        vocab = max(self.next_ids) + 1
        logits = torch.full((input_ids.shape[0], input_ids.shape[1], vocab), -1.0)
        logits[:, -1, token_id] = 10.0
        return SimpleNamespace(
            logits=logits,
            past_key_values=past_key_values,
            gpu_memory_allocated_mb=None,
            gpu_peak_memory_allocated_mb=None,
            gpu_memory_reserved_mb=None,
        )

    def unload(self) -> None:
        self.model = None
        self.model_name = None
        self.model_load_seconds = None


def _engine(runtime: FakeRuntime) -> Engine:
    engine = Engine()
    engine.runtime = runtime  # type: ignore[assignment]
    return engine


def test_generate_rejects_unsupported_model_before_load() -> None:
    runtime = FakeRuntime(next_ids=[1])
    engine = _engine(runtime)

    with pytest.raises(UnsupportedModelError, match="other-model"):
        asyncio.run(engine.generate(model_name="other-model", text="Hello"))

    assert runtime.load_calls == 0


@pytest.mark.parametrize("prompt_length", [449, 500, 513])
def test_generate_rejects_excessive_budget_before_prefill(prompt_length: int) -> None:
    runtime = FakeRuntime(next_ids=[7])
    engine = _engine(runtime)
    engine.tokenizer = FakeTokenizer([1] * prompt_length, eos_token_id=7)  # type: ignore[assignment]
    engine.tokenizer_name = DEFAULT_MODEL

    with pytest.raises(ValueError, match="exceed model context length"):
        asyncio.run(engine.generate(model_name=DEFAULT_MODEL, text="Hello", max_tokens=64))

    assert runtime.forward_calls == 0


def test_generate_accepts_budget_at_context_limit() -> None:
    runtime = FakeRuntime(next_ids=[7] * 64)
    engine = _engine(runtime)
    engine.tokenizer = FakeTokenizer([1] * 448, eos_token_id=None)  # type: ignore[assignment]
    engine.tokenizer_name = DEFAULT_MODEL

    result = asyncio.run(
        engine.generate(model_name=DEFAULT_MODEL, text="Hello", max_tokens=64)
    )

    assert result.prompt_tokens + result.completion_tokens == 512
    assert runtime.forward_calls == 64


def test_greedy_appends_argmax_and_drops_the_prompt() -> None:
    prompt_ids = [1, 2, 3]
    runtime = FakeRuntime(next_ids=[7])
    engine = _engine(runtime)
    engine.tokenizer = FakeTokenizer(prompt_ids, eos_token_id=None)  # type: ignore[assignment]
    engine.tokenizer_name = DEFAULT_MODEL

    result = asyncio.run(
        engine.generate(
            model_name=DEFAULT_MODEL,
            text="Hello",
            max_tokens=1,
            temperature=1,
        )
    )

    assert result.completion_token_ids == (7,)
    assert set(prompt_ids).isdisjoint(result.completion_token_ids)
    assert result.generated_text == "7"
    assert result.finish_reason == "length"
    assert result.inter_token_latency is None


def test_eos_stops_early_including_on_the_last_step() -> None:
    runtime = FakeRuntime(next_ids=[4, 9, 3])
    tokenizer = FakeTokenizer([1], eos_token_id=9)
    engine = _engine(runtime)
    engine.tokenizer = tokenizer  # type: ignore[assignment]
    engine.tokenizer_name = DEFAULT_MODEL

    result = asyncio.run(
        engine.generate(model_name=DEFAULT_MODEL, text="Hello", max_tokens=5)
    )

    assert result.completion_token_ids == (4, 9)
    assert result.finish_reason == "stop"

    last_step = FakeRuntime(next_ids=[9])
    last_engine = _engine(last_step)
    last_engine.tokenizer = tokenizer  # type: ignore[assignment]
    last_engine.tokenizer_name = DEFAULT_MODEL
    last_result = asyncio.run(
        last_engine.generate(model_name=DEFAULT_MODEL, text="Hello", max_tokens=1)
    )
    assert last_result.completion_token_ids == (9,)
    assert last_result.finish_reason == "stop"


@pytest.mark.parametrize(
    ("eos_token_id", "max_tokens", "expected_finish_reason"),
    [(None, 3, "length"), (5, 5, "stop")],
)
def test_generate_times_first_and_final_tokens(
    monkeypatch: pytest.MonkeyPatch,
    eos_token_id: int | None,
    max_tokens: int,
    expected_finish_reason: str,
) -> None:
    prompt_ids = [8, 6]
    runtime = FakeRuntime(next_ids=[3, 4, 5])
    tokenizer = FakeTokenizer(prompt_ids, eos_token_id=eos_token_id)
    engine = _engine(runtime)
    engine.tokenizer = tokenizer  # type: ignore[assignment]
    engine.tokenizer_name = DEFAULT_MODEL

    selected_tokens = 0
    clock_read_steps: list[int] = []
    forward_elapsed_ms = (0, 80, 140, 220)
    select_next_token = engine.select_and_append_next_token

    def select_and_count_token(
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        nonlocal selected_tokens
        result = select_next_token(input_ids, attention_mask, logits)
        selected_tokens += 1
        return result

    def perf_counter() -> float:
        clock_read_steps.append(selected_tokens)
        elapsed_ms = forward_elapsed_ms[runtime.forward_calls] + 10 * selected_tokens
        return elapsed_ms / 1000

    monkeypatch.setattr(engine, "select_and_append_next_token", select_and_count_token)
    monkeypatch.setattr(
        "glassbox.engine.engine.time", SimpleNamespace(perf_counter=perf_counter)
    )

    result = asyncio.run(
        engine.generate(model_name=DEFAULT_MODEL, text="Hello", max_tokens=max_tokens)
    )

    assert result.completion_token_ids == (3, 4, 5)
    assert result.finish_reason == expected_finish_reason
    assert result.prompt_tokens == len(prompt_ids)
    assert result.completion_tokens == 3
    assert result.latency_ms == 250
    assert result.tokens_per_second == 12
    # The tokens are ready at 90, 160, and 250 ms.
    assert (result.time_to_first_token, result.inter_token_latency) == pytest.approx(
        (90, 80)
    )
    assert 2 not in clock_read_steps


def test_second_generate_reuses_the_tokenizer(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    tokenizer = FakeTokenizer([1], eos_token_id=None)
    vocab = {"H": 0, "e": 1, "He": 2}
    merges = [("H", "e")]
    model_dir = tmp_path / "gpt2"
    model_dir.mkdir()
    (model_dir / "vocab.json").write_text(json.dumps(vocab))
    (model_dir / "merges.txt").write_text("#version: 0.2\n\nH e\n")
    loads: list[tuple[dict[str, int], list[tuple[str, str]]]] = []

    def fake_tokenizer(
        *, vocab: dict[str, int], merges: list[tuple[str, str]]
    ) -> FakeTokenizer:
        loads.append((vocab, merges))
        return tokenizer

    monkeypatch.setattr(
        "glassbox.engine.engine.GPT2Tokenizer",
        fake_tokenizer,
    )
    runtime = FakeRuntime(next_ids=[2, 2])
    runtime.model_files_directory = tmp_path
    engine = _engine(runtime)

    asyncio.run(engine.generate(model_name=DEFAULT_MODEL, text="Hello", max_tokens=1))
    asyncio.run(engine.generate(model_name=DEFAULT_MODEL, text="Hello", max_tokens=1))

    assert loads == [(vocab, merges)]
    assert engine.tokenizer is tokenizer
    assert runtime.load_calls == 2


def test_generate_loads_local_tokenizer_vocabulary(tmp_path: Path) -> None:
    model_dir = tmp_path / "gpt2"
    model_dir.mkdir()
    (model_dir / "vocab.json").write_text(
        json.dumps({"H": 0, "e": 1, "l": 2, "o": 3, "<|endoftext|>": 4})
    )
    (model_dir / "merges.txt").write_text("#version: 0.2\n")
    runtime = FakeRuntime(next_ids=[2])
    runtime.model_files_directory = tmp_path
    engine = _engine(runtime)

    result = asyncio.run(
        engine.generate(model_name=DEFAULT_MODEL, text="Hello", max_tokens=1)
    )

    assert result.prompt_tokens == 5
    assert result.generated_text == "l"
    assert engine.tokenizer("Hello").input_ids == [0, 1, 2, 2, 3]
