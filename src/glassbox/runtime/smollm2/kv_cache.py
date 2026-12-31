import torch
from transformers import LlamaConfig

class KVCache:
    """Per-layer keys and values shaped (batch, heads, sequence, head_dim)."""

    def __init__(
        self,
        config: LlamaConfig,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        num_layers = config.num_hidden_layers
        num_heads = config.num_key_value_heads
        max_seq_len = config.max_position_embeddings
        head_dim = config.head_dim
        shape = (batch_size, num_heads, max_seq_len, head_dim)
        
        self.k_cache = [
            torch.empty(shape, dtype=dtype, device=device)
            for _ in range(num_layers)
        ]
        self.v_cache = [
            torch.empty(shape, dtype=dtype, device=device)
            for _ in range(num_layers)
        ]
        self.seq_lengths = [0] * num_layers

    def update(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        layer_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        start = self.seq_lengths[layer_idx]
        end = start + key.size(2)
        
        k_cache = self.k_cache[layer_idx]
        v_cache = self.v_cache[layer_idx]

        if end > k_cache.size(2):
            raise ValueError("KV Cache capacity exceeded")
        
        k_cache[:, :, start:end, :].copy_(key)
        v_cache[:, :, start:end, :].copy_(value)
        self.seq_lengths[layer_idx] = end
        
        return (
            k_cache[:, :, :end, :],
            v_cache[:, :, :end, :],
        )
    
    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.seq_lengths[layer_idx]
