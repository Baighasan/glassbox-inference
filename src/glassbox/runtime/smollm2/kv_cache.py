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