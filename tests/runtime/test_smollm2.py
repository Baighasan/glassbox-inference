"""Compare the custom inference path with SmolLM2 using tiny CPU weights."""

from pathlib import Path

import pytest
import torch
from transformers import DynamicCache, LlamaConfig, LlamaForCausalLM

from glassbox.runtime.smollm2.smollm2 import SmolLM2


@pytest.fixture(params=[2, 4], ids=["grouped-query", "multi-head"])
def model(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> SmolLM2:
    with torch.random.fork_rng():
        torch.manual_seed(7)
        config = LlamaConfig(
            vocab_size=41,
            max_position_embeddings=32,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=request.param,
            bos_token_id=0,
            eos_token_id=0,
        )
        config._attn_implementation = "eager"
        reference = LlamaForCausalLM(config).eval()
    monkeypatch.setattr(SmolLM2, "_load_smollm2", lambda self, model_dir: reference)
    config.to_json_file(tmp_path / "config.json")
    return SmolLM2(tmp_path).eval()


@pytest.mark.parametrize("use_cache", [False, True])
@pytest.mark.parametrize("masked", [False, True])
def test_prefill_logits_match_reference(
    model: SmolLM2, use_cache: bool, masked: bool,
) -> None:
    input_ids = torch.tensor([[1, 7, 3, 12]])
    attention_mask = torch.tensor([[1, 0, 1, 1]]) if masked else None
    with torch.inference_mode():
        actual = model(input_ids, attention_mask, use_cache=use_cache)
        expected = model.model(
            input_ids, attention_mask=attention_mask, use_cache=use_cache
        )
    torch.testing.assert_close(actual.logits, expected.logits, atol=1e-6, rtol=1e-5)
    if use_cache:
        assert actual.past_key_values.get_seq_length() == input_ids.shape[1]
    else:
        assert actual.past_key_values is None


@pytest.mark.parametrize("chunk_size", [1, 2])
@pytest.mark.parametrize("masked", [False, True])
def test_static_dynamic_and_uncached_logits_match(
    model: SmolLM2, chunk_size: int, masked: bool,
) -> None:
    input_ids = torch.tensor([[1, 7, 3, 12, 9, 6, 8, 2]])
    attention_mask = torch.ones_like(input_ids)
    if masked:
        attention_mask[:, 1] = 0
    with torch.inference_mode():
        cache = None
        dynamic_cache = DynamicCache(config=model.config)
        chunks = [(0, 4)] + [
            (start, start + chunk_size)
            for start in range(4, input_ids.shape[1], chunk_size)
        ]
        for start, end in chunks:
            actual = model(
                input_ids[:, start:end], attention_mask[:, :end], cache
            )
            cache = actual.past_key_values
            dynamic = model.model(
                input_ids[:, start:end],
                attention_mask=attention_mask[:, :end],
                past_key_values=dynamic_cache,
                use_cache=True,
            )
            dynamic_cache = dynamic.past_key_values
            expected = model(
                input_ids[:, :end],
                attention_mask=attention_mask[:, :end],
                use_cache=False,
            )
            torch.testing.assert_close(
                actual.logits, expected.logits[:, start:end], atol=1e-6, rtol=1e-5
            )
            torch.testing.assert_close(
                actual.logits, dynamic.logits, atol=1e-6, rtol=1e-5
            )
            assert actual.past_key_values.get_seq_length() == end
            assert dynamic_cache.get_seq_length() == end
            assert expected.past_key_values is None
