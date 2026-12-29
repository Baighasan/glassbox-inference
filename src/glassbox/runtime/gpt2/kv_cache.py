import torch


class KVCache:
    """Per-layer keys and values shaped (batch, heads, sequence, head_dim)."""

    def __init__(
        self,
        num_layers,
        batch_size: int,
        num_heads: int,
        max_seq_len: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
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

        # if self.k_cache[layer_idx] is None:
        #     self.k_cache[layer_idx] = key
        # else:
        #     self.k_cache[layer_idx] = torch.concat([self.k_cache[layer_idx], key], dim=2)
        
        # if self.v_cache[layer_idx] is None:
        #     self.v_cache[layer_idx] = value
        # else:
        #     self.v_cache[layer_idx] = torch.concat([self.v_cache[layer_idx], value], dim=2)
        
        # return (self.k_cache[layer_idx], self.v_cache[layer_idx])
    
    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self.seq_lengths[layer_idx]
