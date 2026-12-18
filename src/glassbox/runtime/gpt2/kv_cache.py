import logging
from safetensors.torch import load_file
import torch

class KVCache:
    def __init__(self, num_layers: int = 12):
        # layer index maps to value tensor
        self.k_cache: list[torch.Tensor | None] = [None] * num_layers
        self.v_cache: list[torch.Tensor | None] = [None] * num_layers
        
    def update(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        layer_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self.k_cache[layer_idx] is None:
            self.k_cache[layer_idx] = key
        else:
            self.k_cache[layer_idx] = torch.concat([self.k_cache[layer_idx], key], dim=2)
        
        if self.v_cache[layer_idx] is None:
            self.v_cache[layer_idx] = value
        else:
            self.v_cache[layer_idx] = torch.concat([self.v_cache[layer_idx], value], dim=2)
        
        return (self.k_cache[layer_idx], self.v_cache[layer_idx])
    
    def get_seq_length(self, layer_idx: int = 0) -> int:
        cached_key = self.k_cache[layer_idx]
        return cached_key.size(-2) if cached_key is not None else 0