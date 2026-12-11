import logging
import torch
from transformers import Cache, GPT2Config, GPT2LMHeadModel
from transformers.modeling_outputs import CausalLMOutputWithCrossAttentions

logger = logging.getLogger(__name__)

class Gpt2:
    def __init__(self, config: GPT2Config):
        self.config = config
        self.model = GPT2LMHeadModel(config)
    
    def __call__(
            self, 
            input_ids: torch.LongTensor,
            attention_mask: torch.LongTensor = None, 
            past_key_values: Cache = None,
            use_cache: bool = True
        ) -> CausalLMOutputWithCrossAttentions:
        return self.model(input_ids=input_ids, attention_mask=attention_mask, past_key_values=past_key_values, use_cache=use_cache)
    
    def eval(self) -> None:
        self.model.eval()
        
    def get_state_keys(self) -> list[str]:
        return self.model.state_dict().keys()

    def load_state_dict(self, state_dict: dict[str, torch.Tensor], strict: bool = True) -> None:
        self.model.load_state_dict(state_dict, strict=strict)

    def parameters(self):
        return self.model.parameters()
    
    def tie_weights(self) -> None:
        self.model.tie_weights()
        
    def to(self, device: str, dtype: torch.dtype) -> None:
        self.model.to(device=device, dtype=dtype)
        