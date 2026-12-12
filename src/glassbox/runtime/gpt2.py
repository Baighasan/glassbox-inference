import logging
from safetensors.torch import load_file
import torch
from transformers import Cache, GPT2Config, GPT2LMHeadModel
from transformers.modeling_outputs import CausalLMOutputWithCrossAttentions

from pathlib import Path

logger = logging.getLogger(__name__)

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
            past_key_values: Cache = None,
            use_cache: bool = True
        ) -> CausalLMOutputWithCrossAttentions:
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache
        )
        