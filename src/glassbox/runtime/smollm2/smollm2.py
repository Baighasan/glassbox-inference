import logging
import math
import torch

from safetensors.torch import load_file
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
from pathlib import Path
from dataclasses import dataclass

from glassbox.runtime.cache.static import StaticCache

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class CompletionResult:
    logits: torch.Tensor
    past_key_values: StaticCache | None

class SmolLM2(torch.nn.Module):
    def __init__(self, model_dir: Path) -> None:
        super().__init__()
        self.model_name = "HuggingFaceTB/SmolLM2-360M-Instruct"
        self.config = LlamaConfig.from_json_file(str(model_dir / "config.json"))
        self.model = self._load_smollm2(model_dir)
        
    def _load_smollm2(self, model_dir: Path) -> LlamaForCausalLM:
        model = LlamaForCausalLM(self.config)
        
        # load weights / pretrained tensors
        logger.debug("Runtime: Loading model weights from %s", model_dir / "model.safetensors")
        weights = load_file(
            str(model_dir / "model.safetensors")
        )
        
        # Checkpoints can omit the duplicate output weight when embeddings
        # and the output projection share the same parameter.
        if self.config.tie_word_embeddings and "lm_head.weight" not in weights:
            weights["lm_head.weight"] = weights["model.embed_tokens.weight"]
        
        model.load_state_dict(weights, strict=True)
        model.tie_weights()
        
        return model

    def forward(
        self, 
        input_ids: torch.LongTensor,
        attention_mask: torch.LongTensor | None = None, 
        past_key_values: StaticCache | None = None,
        use_cache: bool = True
    ) -> CompletionResult:
        if use_cache and past_key_values is None:
            past_key_values = StaticCache(
                num_layers=self.config.num_hidden_layers,
                batch_size=input_ids.shape[0],
                num_heads=self.config.num_key_value_heads,
                max_seq_len=self.config.max_position_embeddings,
                head_dim=self.config.head_dim,
                dtype=self.model.model.embed_tokens.weight.dtype,
                device=self.model.model.embed_tokens.weight.device,
            )
            
        if not use_cache:
            past_key_values = None
            
        past_length = (
            past_key_values.get_seq_length()
            if past_key_values is not None
            else 0
        )
        seq_len = input_ids.shape[1]
        
        if past_length + seq_len > self.config.max_position_embeddings:
            raise ValueError("Model context length exceeded")
        
        backbone = self.model.model
        hidden_states = backbone.embed_tokens(input_ids)
        
        batch_size, seq_len = input_ids.shape

        num_heads = self.config.num_attention_heads
        num_kv_heads = self.config.num_key_value_heads
        head_dim = self.config.hidden_size // num_heads
        num_kv_groups = num_heads // num_kv_heads
        
        position_ids = torch.arange(
            past_length,
            past_length + seq_len,
            device=hidden_states.device,
        ).unsqueeze(0)

        cos, sin = backbone.rotary_emb(hidden_states, position_ids)
        
        for layer_idx, block in enumerate(backbone.layers):
            normalized_states = block.input_layernorm(hidden_states)
            
            attention = block.self_attn
            
            query = attention.q_proj(normalized_states)
            key = attention.k_proj(normalized_states)
            value = attention.v_proj(normalized_states)
            
            query = query.view(
                batch_size, seq_len, num_heads, head_dim
            ).transpose(1, 2)

            key = key.view(
                batch_size, seq_len, num_kv_heads, head_dim
            ).transpose(1, 2)

            value = value.view(
                batch_size, seq_len, num_kv_heads, head_dim
            ).transpose(1, 2)
            
            query, key = apply_rotary_pos_emb(query, key, cos, sin)
            
            if past_key_values is not None:
                key, value = past_key_values.update(
                    key,
                    value,
                    layer_idx
                )
            
            key = key.repeat_interleave(num_kv_groups, dim=1)
            value = value.repeat_interleave(num_kv_groups, dim=1)
            
            attention_scores = (
                query @ key.transpose(-1, -2)
            ) / math.sqrt(head_dim)
            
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
                expected_shape = (batch_size, past_length + seq_len)

                if attention_mask.shape != expected_shape:
                    raise ValueError(
                        f"Expected attention mask shape {expected_shape}, "
                        f"got {attention_mask.shape}"
                    )
                
                attention_scores = attention_scores.masked_fill(
                    attention_mask[:, None, None, :] == 0,
                    float("-inf")
                )
                
            # apply mask for fully masked row
            fully_masked = torch.isneginf(attention_scores).all(dim=-1, keepdim=True)
            safe_scores = attention_scores.masked_fill(fully_masked, 0.0)

            attention_weights = torch.softmax(
                safe_scores,
                dim=-1,
                dtype=self.model.model.embed_tokens.weight.dtype,
            )
            
            attention_weights = attention_weights.masked_fill(
                fully_masked, 0.0
            )
            
            attention_output = attention_weights @ value
            
            attention_output = (
                attention_output.transpose(1, 2)
                .contiguous()
                .view(batch_size, seq_len, num_heads * head_dim)
            )

            attention_output = attention.o_proj(attention_output)
            
            hidden_states = hidden_states + attention_output

            normalized_states = block.post_attention_layernorm(hidden_states)
            mlp_output = block.mlp(normalized_states)
            hidden_states = hidden_states + mlp_output
        
        hidden_states = backbone.norm(hidden_states)
        logits = self.model.lm_head(hidden_states)
        
        return CompletionResult(
            logits=logits,
            past_key_values=past_key_values
        )
