import os
import urllib.request

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from glassbox.engine.exceptions import UnsupportedModelError
from glassbox.runtime.gpt2.gpt2 import Gpt2

import torch
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from glassbox.config import (
    DEFAULT_DEVICE,
    Device,
)
from glassbox.runtime.cache.static import StaticCache
from glassbox.runtime.smollm2.smollm2 import SmolLM2


logger = logging.getLogger(__name__)

MODEL_CLASSES = {
    "openai-community/gpt2": Gpt2,
    "HuggingFaceTB/SmolLM2-360M-Instruct": SmolLM2,
}

@dataclass(frozen=True)
class CompletionResult:
    logits: torch.Tensor
    past_key_values: StaticCache | None
    gpu_memory_allocated_mb: float | None
    gpu_peak_memory_allocated_mb: float | None
    gpu_memory_reserved_mb: float | None


class Runtime:
    """Owns model weights forward pass."""

    def __init__(self) -> None:
        self.model: torch.nn.Module | None = None
        self.model_name: str | None = None
        self.model_load_seconds: float | None = None
        self.device: Device = DEFAULT_DEVICE
        self.dtype: torch.dtype = torch.float32
        
        self.model_files_directory: Path | None = Path("~/.cache/glassbox/models").expanduser()
        if not self.model_files_directory.exists():
            self.model_files_directory.mkdir(parents=True, exist_ok=True)
            logger.debug("Runtime: Created model files directory at %s", self.model_files_directory)
        

    def set_device(self, device: Device) -> None:
        self.device = device
        logger.debug("Runtime: Device set to %s", device)
        

    def load(self, model_name: str) -> torch.nn.Module:
        """Load weights for model_name, reusing them when that model is already resident"""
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

        model_class = MODEL_CLASSES.get(model_name)
        if model_class is None:
            raise UnsupportedModelError(model_name)
        
        # Repair incomplete caches as well as downloading new models.
        model_dir = Path(f"{self.model_files_directory}/{model_name.partition('/')[2]}").expanduser()
        self._download_model_files(model_name, model_dir)

        logger.debug("Runtime: Instantiating config and model architecture for %s", model_name)
        model = model_class(model_dir)
        
        model.to(device=self.device, dtype=self.dtype)
        model.eval() 
        
        self.model = model
        self.model_name = model_name
        self.model_load_seconds = time.perf_counter() - started_at
        
        return self.model

    def _weights_are_placed(self) -> bool:
        """Return whether the resident weights already use the selected device and dtype."""
        if self.model is None:
            return False
        parameter = next(self.model.parameters(), None)
        if parameter is None:
            return False
        return parameter.device.type == self.device and parameter.dtype == self.dtype

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, past_key_values: StaticCache | None) -> CompletionResult:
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

    def _download_model_files(self, model_name: str, model_dir: Path) -> None:
        """Fetch missing weights, config, and serialized tokenizer assets."""
        os.makedirs(model_dir, exist_ok=True)
        base_url = f"https://huggingface.co/{model_name}/resolve/main"
        
        files = [
            "config.json",          # architectural blueprint
            "model.safetensors",    # trained parameters
        ]
        
        for filename in files:
            url = f"{base_url}/{filename}"
            dest_path = os.path.join(model_dir, filename)

            if not os.path.exists(dest_path):
                logger.debug(f"Runtime: Downloading {filename}...")
                urllib.request.urlretrieve(url, dest_path)
            else:
                logger.debug(f"Runtime: {filename} already exists.")

        tokenizer_files = ("tokenizer.json", "tokenizer_config.json")
        if not all((model_dir / name).is_file() for name in tokenizer_files):
            logger.debug("Runtime: Downloading tokenizer for %s", model_name)
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            # Preserve special tokens and chat templates as well as vocabulary.
            tokenizer.save_pretrained(model_dir)

    def _download_model_files_with_hf_hub(self, model_name: str) -> None:
        """Download the given model from Hugging Face using the Hugging Face Hub."""
        config_path = hf_hub_download(repo_id=model_name, filename="config.json")
        weights_path = hf_hub_download(repo_id=model_name, filename="model.safetensors")

        logger.debug(f"Config saved at: {config_path}")
        logger.debug(f"Weights saved at: {weights_path}")
