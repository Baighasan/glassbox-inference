import logging
from safetensors.torch import load_file
import torch
import math
from transformers import Cache, DynamicCache, GPT2Config, GPT2LMHeadModel

from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class CompletionResult:
    logits: torch.Tensor
    past_key_values: Cache
    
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


class Gpt2(torch.nn.Module):
    def __init__(self, config: GPT2Config, model_dir: Path) -> None:
        super().__init__()
        self.model_name = "openai-community/gpt2"
        self.config = config
        self.model = self._load_gpt2(model_dir)
        

    def _load_gpt2(self, model_dir: Path) -> GPT2LMHeadModel:        
        model = GPT2LMHeadModel(self.config)
        
        # load weights / pretrained tensors
        logger.debug("Runtime: Loading model weights from %s", model_dir / "model.safetensors")
        weights = load_file(
            str(model_dir / "model.safetensors")
        )
        
        # map checkpoints keys to model parameter names
        expected_keys = model.state_dict().keys()
        
        logger.debug("Runtime: Mapping checkpoint keys to model parameter names")
        state_dict = {}
        for name, tensor in weights.items():
            if name not in expected_keys:
                name = f"transformer.{name}"
            
            # skip legacy attention mask buffers if not expected
            if name not in expected_keys and name.endswith((".attn.bias", ".attn.mask_bias")):
                continue
            
            state_dict[name] = tensor
            
        # gpt2 shares embedding and output weights
        if "lm_head.weight" not in state_dict:
            state_dict["lm_head.weight"] = state_dict["transformer.wte.weight"]
            
        # populate model parameters
        model.load_state_dict(state_dict, strict=True)
        
        # ensure weight sharing
        model.tie_weights()
        
        return model
        
    
    def forward(
            self, 
            input_ids: torch.LongTensor | None,
            attention_mask: torch.LongTensor = None, 
            past_key_values: KVCache | None = None,
            use_cache: bool = True
        ) -> CompletionResult:
        """Custom forward pass implementation. Returns logits as a tensor."""
        if use_cache and past_key_values is None:
            # past_key_values = DynamicCache(
            #     config=self.model.config
            # )
            past_key_values = KVCache()
        
        if not use_cache:
            past_key_values = None
        
        token_embeddings = self.model.transformer.wte(input_ids)
        
        past_length = (
            past_key_values.get_seq_length()
            if past_key_values is not None
            else 0
        )
        seq_len = input_ids.shape[1]
        position_ids = torch.arange(
            past_length,
            past_length + seq_len,
            device=input_ids.device
        )
        
        position_embeddings = self.model.transformer.wpe(position_ids)
        
        hidden_states = token_embeddings + position_embeddings
        
        n_embd = self.model.config.n_embd   # 768
        n_head = self.model.config.n_head   # 12
        head_dim = n_embd // n_head         # 64
        
        
        for layer_idx, block in enumerate(self.model.transformer.h):
            # attention layer
            normalized_states = block.ln_1(hidden_states)       # subtract each number by mean and divide by variance
            
            qkv = block.attn.c_attn(normalized_states)
            query, key, value = qkv.split(n_embd, dim=-1)
            batch_size, seq_len, _ = query.size()
            
            query = query.reshape(batch_size, seq_len, n_head, head_dim).transpose(1, 2)
            key = key.reshape(batch_size, seq_len, n_head, head_dim).transpose(1, 2)
            value = value.reshape(batch_size, seq_len, n_head, head_dim).transpose(1, 2)
            
            if past_key_values is not None:
                key, value = past_key_values.update(
                    key,
                    value,
                    layer_idx
                )
            
            attention_scores = query @ key.transpose(-1, -2)
            attention_scores /= math.sqrt(head_dim)         # keep spread from getting too wide
            
            key_length = key.shape[-2]
            casual_mask = torch.triu(
                torch.ones(
                    (seq_len, key_length),
                    dtype=torch.bool, 
                    device=attention_scores.device
                ),
                diagonal=past_length + 1
            )
            attention_scores = attention_scores.masked_fill(casual_mask, float('-inf'))
            if attention_mask is not None:
                attention_scores = attention_scores.masked_fill(
                    attention_mask[:, None, None, :] == 0,
                    float("-inf")
                )
            
            attention_weights = torch.softmax(attention_scores, dim=-1)

            attention_output = attention_weights @ value
            attention_output = attention_output.transpose(1, 2)
            attention_output = attention_output.contiguous().reshape(batch_size, seq_len, n_embd)
            
            attention_output = block.attn.c_proj(attention_output)
            
            hidden_states = hidden_states + attention_output
            
            
            # mlp layer
            normalized_states = block.ln_2(hidden_states)
            
            x = block.mlp.c_fc(normalized_states)
            x = block.mlp.act(x)
            mlp_output = block.mlp.c_proj(x)
            
            hidden_states = hidden_states + mlp_output
        
        hidden_states = self.model.transformer.ln_f(hidden_states)
        logits = self.model.lm_head(hidden_states)
        
        
        
        return CompletionResult(
            logits=logits,
            past_key_values=past_key_values
        )
        
        # return self.model(
        #     input_ids=input_ids,
        #     attention_mask=attention_mask,
        #     past_key_values=past_key_values,
        #     use_cache=use_cache
        # )