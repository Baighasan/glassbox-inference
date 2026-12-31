from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from glassbox.config import DEFAULT_MODEL
from glassbox.runtime import runtime as runtime_module
from glassbox.runtime.runtime import Runtime


def test_load_keeps_load_time_when_weights_are_already_placed() -> None:
    runtime = Runtime()
    module = torch.nn.Linear(4, 4)
    runtime.model = module  # type: ignore[assignment]
    runtime.model_name = DEFAULT_MODEL
    runtime.model_load_seconds = 1.25

    loaded = runtime.load(DEFAULT_MODEL)

    assert loaded is module
    assert runtime.model_load_seconds == 1.25
    assert next(module.parameters()).dtype == torch.float32


def test_load_records_time_to_move_resident_weights() -> None:
    runtime = Runtime()
    module = torch.nn.Linear(4, 4)
    runtime.model = module  # type: ignore[assignment]
    runtime.model_name = DEFAULT_MODEL
    runtime.model_load_seconds = 1.25
    runtime.dtype = torch.float16

    runtime.load(DEFAULT_MODEL)

    assert runtime.model_load_seconds is not None
    assert runtime.model_load_seconds < 1.25
    assert next(module.parameters()).dtype == torch.float16


@pytest.mark.parametrize("existing_cache", [False, True])
def test_load_downloads_tokenizer_for_new_and_incomplete_caches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, existing_cache: bool
) -> None:
    model_name = "HuggingFaceTB/SmolLM2-360M-Instruct"
    model_dir = tmp_path / "SmolLM2-360M-Instruct"
    if existing_cache:
        model_dir.mkdir()
        for name in ("config.json", "model.safetensors", "vocab.json", "merges.txt"):
            (model_dir / name).write_text("cached")

    download = Mock(side_effect=lambda url, path: Path(path).write_text("downloaded"))
    monkeypatch.setattr(runtime_module.urllib.request, "urlretrieve", download)
    tokenizer = Mock()
    fetch_tokenizer = Mock(return_value=tokenizer)
    monkeypatch.setattr(
        runtime_module.AutoTokenizer, "from_pretrained", fetch_tokenizer
    )
    model_factory = Mock(return_value=torch.nn.Linear(4, 4))
    monkeypatch.setitem(runtime_module.MODEL_CLASSES, model_name, model_factory)
    runtime = Runtime()
    runtime.model_files_directory = tmp_path

    runtime.load(model_name)

    assert download.call_count == (0 if existing_cache else 2)
    fetch_tokenizer.assert_called_once_with(model_name)
    tokenizer.save_pretrained.assert_called_once_with(model_dir)
    model_factory.assert_called_once_with(model_dir)


def test_complete_cache_requires_no_downloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in (
        "config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"
    ):
        (tmp_path / name).write_text("cached")
    download = Mock(side_effect=AssertionError("Unexpected download"))
    monkeypatch.setattr(runtime_module.urllib.request, "urlretrieve", download)
    monkeypatch.setattr(runtime_module.AutoTokenizer, "from_pretrained", download)

    Runtime()._download_model_files(DEFAULT_MODEL, tmp_path)

    download.assert_not_called()
