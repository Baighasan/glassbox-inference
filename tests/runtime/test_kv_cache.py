import pytest
import torch

from glassbox.runtime.gpt2.kv_cache import KVCache


def test_cache_starts_empty() -> None:
    cache = KVCache(num_layers=3)

    assert cache.k_cache == [None, None, None]
    assert cache.v_cache == [None, None, None]
    assert cache.get_seq_length() == 0
    assert all(cache.get_seq_length(layer) == 0 for layer in range(3))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_updates_preserve_prefix_and_append_on_sequence_axis(dtype: torch.dtype) -> None:
    cache = KVCache(num_layers=2)
    keys = torch.arange(48, dtype=dtype).reshape(2, 3, 2, 4)
    values = keys + 100

    actual_keys, actual_values = cache.update(keys, values, layer_idx=0)
    torch.testing.assert_close(actual_keys, keys)
    torch.testing.assert_close(actual_values, values)
    assert cache.get_seq_length() == 2

    expected_keys, expected_values = keys, values
    for length in (1, 3):
        new_keys = torch.full((2, 3, length, 4), length, dtype=dtype)
        new_values = new_keys + 200
        expected_keys = torch.cat((expected_keys, new_keys), dim=2)
        expected_values = torch.cat((expected_values, new_values), dim=2)
        actual_keys, actual_values = cache.update(new_keys, new_values, layer_idx=0)

        torch.testing.assert_close(actual_keys, expected_keys)
        torch.testing.assert_close(actual_values, expected_values)
        assert actual_keys is cache.k_cache[0]
        assert actual_values is cache.v_cache[0]
        assert cache.get_seq_length() == expected_keys.shape[2]

    assert cache.k_cache[1] is None
    assert cache.v_cache[1] is None
    assert cache.get_seq_length(1) == 0


def test_layers_and_cache_instances_are_independent() -> None:
    cache = KVCache(num_layers=2)
    other = KVCache(num_layers=2)
    keys = torch.ones(1, 2, 3, 4)
    values = keys * 2
    cache.update(keys, values, layer_idx=1)
    cache.update(keys[:, :, :1], values[:, :, :1], layer_idx=0)

    assert cache.get_seq_length() == 1
    assert cache.get_seq_length(1) == 3
    torch.testing.assert_close(cache.k_cache[1], keys)
    torch.testing.assert_close(cache.v_cache[1], values)
    assert other.k_cache == [None, None]
    assert other.v_cache == [None, None]
