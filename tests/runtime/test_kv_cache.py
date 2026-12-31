import pytest
import torch

from glassbox.runtime.cache.static import StaticCache


def test_cache_starts_empty() -> None:
    cache = StaticCache(
        num_layers=3, batch_size=1, num_heads=2, max_seq_len=3,
        head_dim=4, dtype=torch.float32, device=torch.device("cpu"),
    )

    assert len(cache.k_cache) == len(cache.v_cache) == 3
    assert all(t.shape == (1, 2, 3, 4) for t in cache.k_cache + cache.v_cache)
    assert all(t.dtype == torch.float32 for t in cache.k_cache + cache.v_cache)
    assert all(t.device.type == "cpu" for t in cache.k_cache + cache.v_cache)
    assert cache.get_seq_length() == 0
    assert all(cache.get_seq_length(layer) == 0 for layer in range(3))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_updates_preserve_prefix_and_append_on_sequence_axis(dtype: torch.dtype) -> None:
    cache = StaticCache(
        num_layers=2, batch_size=2, num_heads=3, max_seq_len=6,
        head_dim=4, dtype=dtype, device=torch.device("cpu"),
    )
    keys = torch.arange(48, dtype=dtype).reshape(2, 3, 2, 4)
    values = keys + 100
    storage_addresses = [
        tensor.untyped_storage().data_ptr()
        for tensor in cache.k_cache + cache.v_cache
    ]

    actual_keys, actual_values = cache.update(keys, values, layer_idx=0)
    torch.testing.assert_close(actual_keys, keys)
    torch.testing.assert_close(actual_values, values)
    assert cache.get_seq_length() == 2

    expected_keys, expected_values = keys.clone(), values.clone()
    for length in (1, 3):
        previous_keys = actual_keys.clone()
        previous_values = actual_values.clone()
        previous_length = cache.get_seq_length()
        new_keys = torch.full((2, 3, length, 4), length, dtype=dtype)
        new_values = new_keys + 200
        expected_keys = torch.cat((expected_keys, new_keys), dim=2)
        expected_values = torch.cat((expected_values, new_values), dim=2)
        actual_keys, actual_values = cache.update(new_keys, new_values, layer_idx=0)

        torch.testing.assert_close(actual_keys, expected_keys, atol=0, rtol=0)
        torch.testing.assert_close(actual_values, expected_values, atol=0, rtol=0)
        assert torch.equal(actual_keys[:, :, :previous_length], previous_keys)
        assert torch.equal(actual_values[:, :, :previous_length], previous_values)
        assert actual_keys.data_ptr() == cache.k_cache[0].data_ptr()
        assert actual_values.data_ptr() == cache.v_cache[0].data_ptr()
        assert cache.get_seq_length() == expected_keys.shape[2]
        assert [
            tensor.untyped_storage().data_ptr()
            for tensor in cache.k_cache + cache.v_cache
        ] == storage_addresses

    assert cache.get_seq_length(1) == 0


@pytest.mark.parametrize("initial_length,append_length", [(0, 5), (3, 2), (4, 1)])
def test_capacity_overflow_leaves_cache_unchanged(
    initial_length: int, append_length: int,
) -> None:
    cache = StaticCache(
        num_layers=1, batch_size=2, num_heads=3, max_seq_len=4,
        head_dim=4, dtype=torch.float32, device=torch.device("cpu"),
    )
    # Initialize unused capacity so the entire allocation can be compared.
    cache.k_cache[0].fill_(-1)
    cache.v_cache[0].fill_(-2)
    if initial_length:
        keys = torch.ones(2, 3, initial_length, 4)
        cache.update(keys, keys * 2, layer_idx=0)
    previous_keys = cache.k_cache[0].clone()
    previous_values = cache.v_cache[0].clone()
    keys = torch.ones(2, 3, append_length, 4)

    with pytest.raises(ValueError, match="KV Cache capacity exceeded"):
        cache.update(keys, keys * 3, layer_idx=0)

    assert cache.get_seq_length() == initial_length
    assert torch.equal(cache.k_cache[0], previous_keys)
    assert torch.equal(cache.v_cache[0], previous_values)


def test_layers_and_cache_instances_are_independent() -> None:
    cache = StaticCache(
        num_layers=2, batch_size=1, num_heads=2, max_seq_len=3,
        head_dim=4, dtype=torch.float32, device=torch.device("cpu"),
    )
    other = StaticCache(
        num_layers=2, batch_size=1, num_heads=2, max_seq_len=3,
        head_dim=4, dtype=torch.float32, device=torch.device("cpu"),
    )
    keys = torch.ones(1, 2, 3, 4)
    values = keys * 2
    cache.update(keys, values, layer_idx=1)
    cache.update(keys[:, :, :1], values[:, :, :1], layer_idx=0)

    assert cache.get_seq_length() == 1
    assert cache.get_seq_length(1) == 3
    torch.testing.assert_close(cache.k_cache[1], keys)
    torch.testing.assert_close(cache.v_cache[1], values)
    assert all(other.get_seq_length(layer) == 0 for layer in range(2))
