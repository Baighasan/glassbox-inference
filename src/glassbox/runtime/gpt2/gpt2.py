import logging
from safetensors.torch import load_file
import torch
import math
from transformers import GPT2Config, GPT2LMHeadModel

from dataclasses import dataclass
from pathlib import Path

from glassbox.runtime.cache.static import StaticCache

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class CompletionResult:
    logits: torch.Tensor
    past_key_values: StaticCache | None

class Gpt2(torch.nn.Module):
    def __init__(self, model_dir: Path) -> None:
        super().__init__()
        self.model_name = "openai-community/gpt2"
        self.config = GPT2Config.from_json_file(str(model_dir / "config.json"))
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
            input_ids: torch.LongTensor,
            attention_mask: torch.LongTensor | None = None, 
            past_key_values: StaticCache | None = None,
            use_cache: bool = True
        ) -> CompletionResult:
        """Custom forward pass implementation. Returns logits as a tensor."""
        if use_cache and past_key_values is None:
            past_key_values = StaticCache(
                num_layers=self.config.n_layer,
                batch_size=input_ids.shape[0],
                num_heads=self.config.n_head,
                max_seq_len=self.config.n_positions,
                head_dim=self.config.n_embd // self.config.n_head,
                dtype=self.model.transformer.wte.weight.dtype,
                device=self.model.transformer.wte.weight.device,
            )
        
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
        
        if past_length + seq_len > self.config.n_positions:
            raise ValueError("Model context length exceeded")
        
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
            
            # apply diagonal casual mask to prevent peeking into future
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
            
            # apply attention mask for padding tokens
            if attention_mask is not None:
                attention_scores = attention_scores.masked_fill(
                    attention_mask[:, None, None, :] == 0,
                    float("-inf")
                )
                
            # apply mask for fully masked row
            fully_masked = torch.isneginf(attention_scores).all(dim=-1, keepdim=True)
            safe_scores = attention_scores.masked_fill(fully_masked, 0.0)
            
            attention_weights = torch.softmax(safe_scores, dim=-1)
            
            attention_weights = attention_weights.masked_fill(fully_masked, 0.0)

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
