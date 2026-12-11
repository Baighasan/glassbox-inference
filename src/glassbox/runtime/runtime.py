import os
import json
from typing import Any
import urllib.request

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from glassbox.runtime.gpt2 import Gpt2

import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedModel, Cache

from glassbox.config import (
    DEFAULT_DEVICE,
    Device,
)


logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class CompletionResult:
    logits: torch.Tensor
    past_key_values: Cache
    gpu_memory_allocated_mb: float | None
    gpu_peak_memory_allocated_mb: float | None
    gpu_memory_reserved_mb: float | None


class Runtime:
    """Owns model weights forward pass."""

    def __init__(self) -> None:
        self.model: Gpt2 | None = None
        self.model_name: str | None = None
        self.model_load_seconds: float | None = None
        self.device: Device = DEFAULT_DEVICE
        self.dtype: torch.dtype = torch.float32
        
        self.model_files_directory: Path | None = Path("~/.cache/glassbox/models").expanduser()
        if not self.model_files_directory.exists():
            self.model_files_directory.mkdir(parents=True, exist_ok=True)
            logger.debug("Runtime: Created model files directory at %s", self.model_files_directory)
        

    def set_device(self, device: Device) -> None:
        #self.dtype = torch.float16 if device == "cuda" else torch.float32 # TODO optimize fp16 on quadro t2000, default to fp32 for now
        self.device = device
        logger.debug("Runtime: Device set to %s", device)
        

    def load(self, model_name: str) -> Gpt2:
        """Load weights for model_name, reusing them when that model is already resident (default gpt2 for now)."""
        if self.model is not None and self.model_name == model_name:
            # if model already loaded on requested device
            if self._weights_are_placed():
                logger.debug("Runtime: Model %s already loaded on device %s with dtype %s, reusing", model_name, self.device, self.dtype)
                return self.model
            
            started_at = time.perf_counter()
            
            # move weights to requested device
            self.model.to(device=self.device, dtype=self.dtype)
            logger.debug("Runtime: Moved model %s to device %s with dtype %s", model_name, self.device, self.dtype)
            
            self.model_load_seconds = time.perf_counter() - started_at
            return self.model
        
        # Path: load model weights from disk and place them on the requested device
        started_at = time.perf_counter()
        
        # download weights if not already cached
        model_dir = Path(f"{self.model_files_directory}/{model_name.partition('/')[2]}").expanduser()
        if not model_dir.is_dir():
            logger.debug("Runtime: Model %s not found in cache, downloading from Hugging Face Hub", model_name)
            self._download_model_files(model_name, model_dir)

        
        # read config
        logger.debug("Runtime: Loading model config from %s", model_dir / "config.json")
        config = GPT2Config.from_json_file(
            str(model_dir / "config.json")
        )
        
        # instantiate model architecture
        logger.debug("Runtime: Instantiating model architecture for %s", model_name)
        model = Gpt2(config)
        
        # load weights / pretrained tensors
        logger.debug("Runtime: Loading model weights from %s", model_dir / "model.safetensors")
        weights = load_file(
            str(model_dir / "model.safetensors"),
            device=self.device
        )
        
        # map checkpoints keys to model parameter names
        expected_keys = model.get_state_keys()
        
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
        
        # move model to target device and dtype
        model.to(device=self.device, dtype=self.dtype)
        
        model.eval()  # set to evaluation mode
        
        self.model = model
        self.model_name = model_name
        self.model_load_seconds = time.perf_counter() - started_at
        
        return model

    def _weights_are_placed(self) -> bool:
        """Return whether the resident weights already use the selected device and dtype."""
        if self.model is None:
            return False
        parameter = next(self.model.parameters(), None)
        if parameter is None:
            return False
        return parameter.device.type == self.device and parameter.dtype == self.dtype

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, past_key_values: Cache | None) -> CompletionResult:
        """Return logits and device memory stats for the given inputs."""
        input_ids = input_ids.to(self.device)
        attention_mask = attention_mask.to(self.device)
        logger.debug("Runtime: set input_ids and attention_mask to device %s", self.device)

        gpu_memory_allocated_mb = None
        gpu_peak_memory_allocated_mb = None
        gpu_memory_reserved_mb = None

        with torch.inference_mode():
            if self.device == "cuda":
                logger.debug("Runtime: Resetting peak memory stats on CUDA device")
                torch.cuda.reset_peak_memory_stats()

            logger.debug("Runtime: Beginning forward pass on model %s", self.model_name)
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=True
            )
            logger.debug("Runtime: Completed forward pass on model %s", self.model_name)

            if self.device == "cuda":
                logger.debug("Runtime: Synchronizing CUDA device to measure memory usage")
                torch.cuda.synchronize()
                gpu_memory_allocated_mb = torch.cuda.memory_allocated() / (1024**2)
                gpu_peak_memory_allocated_mb = torch.cuda.max_memory_allocated() / (1024**2)
                gpu_memory_reserved_mb = torch.cuda.memory_reserved() / (1024**2)

        return CompletionResult(
            logits=outputs.logits,
            past_key_values=outputs.past_key_values,
            gpu_memory_allocated_mb=gpu_memory_allocated_mb,
            gpu_peak_memory_allocated_mb=gpu_peak_memory_allocated_mb,
            gpu_memory_reserved_mb=gpu_memory_reserved_mb,
        )

    def unload(self) -> None:
        """Drop the loaded weights."""
        self.model = None
        self.model_name = None
        self.model_load_seconds = None
        logger.debug("Runtime: Unloaded model weights from device %s", self.device)

    def _download_model_files(self, model_name:str, model_dir: Path) -> None:
        """Download the given model from Hugging Face manually using urllib.

        Retrieves config.json, model.safetensors, vocab.json, and merges.txt from the Hugging Face Hub and saves them to the model files directory.
        """
        os.makedirs(model_dir, exist_ok=True)
        base_url = f"https://huggingface.co/{model_name}/resolve/main"
        
        files = [
            "config.json",          # architectural blueprint
            "model.safetensors",    # trained parameters
            "vocab.json",           # token to id lookup table
            "merges.txt",           # byte pair encoding merges (subword splitting rules)
        ]
        
        for filename in files:
            url = f"{base_url}/{filename}"
            dest_path = os.path.join(model_dir, filename)

            if not os.path.exists(dest_path):
                logger.debug(f"Runtime: Downloading {filename}...")
                urllib.request.urlretrieve(url, dest_path)
            else:
                logger.debug(f"Runtime: {filename} already exists.")

    def _download_model_files_with_hf_hub(self, model_name: str) -> None:
        """Download the given model from Hugging Face using the Hugging Face Hub."""
        config_path = hf_hub_download(repo_id=model_name, filename="config.json")
        weights_path = hf_hub_download(repo_id=model_name, filename="model.safetensors")

        logger.debug(f"Config saved at: {config_path}")
        logger.debug(f"Weights saved at: {weights_path}")