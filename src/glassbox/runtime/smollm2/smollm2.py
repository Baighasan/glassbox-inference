import logging
import torch

from safetensors.torch import load_file
from transformers import LlamaConfig, LlamaForCausalLM
from pathlib import Path
from dataclasses import dataclass

from glassbox.runtime.smollm2.kv_cache import KVCache

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class CompletionResult:
    logits: torch.Tensor
    past_key_values: KVCache | None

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
        input_ids: torch.LongTensor | None,
        attention_mask: torch.LongTensor = None, 
        past_key_values: KVCache | None = None,
        use_cache: bool = True
    ) -> CompletionResult:
        pass
