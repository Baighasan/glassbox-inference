import logging
import sys
from unittest.mock import Mock

import pytest
import uvicorn

from glassbox import main
from glassbox.logging import ComponentFormatter


@pytest.mark.parametrize(
    ("argv", "reload_dirs", "glassbox_level", "uvicorn_level"),
    [([], None, None, None), (["--reload"], ["src"], "DEBUG", "debug")],
)
def test_main_starts_uvicorn(
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    reload_dirs: list[str] | None,
    glassbox_level: str | None,
    uvicorn_level: str | None,
) -> None:
    monkeypatch.delenv("GLASSBOX_LOGGING_LEVEL", raising=False)
    monkeypatch.delenv("UVICORN_LOG_LEVEL", raising=False)
    if glassbox_level is not None:
        monkeypatch.setenv("GLASSBOX_LOGGING_LEVEL", glassbox_level)
    if uvicorn_level is not None:
        monkeypatch.setenv("UVICORN_LOG_LEVEL", uvicorn_level)

    run = Mock()
    monkeypatch.setattr(uvicorn, "run", run)

    main(argv)

    run.assert_called_once()
    args, kwargs = run.call_args
    assert args == ("glassbox.server.app:app",)
    assert kwargs["host"] == "127.0.0.1"
    assert kwargs["port"] == 8000
    assert kwargs["reload"] is (reload_dirs is not None)
    assert kwargs["reload_dirs"] == reload_dirs
    assert kwargs["log_config"]["loggers"]["glassbox"]["level"] == (
        glassbox_level or "INFO"
    )
    assert kwargs["log_level"] == uvicorn_level


@pytest.mark.parametrize("is_terminal", [True, False])
def test_component_log_colors(
    monkeypatch: pytest.MonkeyPatch, is_terminal: bool
) -> None:
    monkeypatch.setattr(sys, "stderr", Mock(isatty=Mock(return_value=is_terminal)))
    run = Mock()
    monkeypatch.setattr(uvicorn, "run", run)

    main([])

    config = run.call_args.kwargs["log_config"]
    [handler] = config["loggers"]["glassbox"]["handlers"]
    formatter_config = config["formatters"][config["handlers"][handler]["formatter"]]
    assert formatter_config["()"] == "glassbox.logging.ComponentFormatter"
    formatter = ComponentFormatter(
        fmt=formatter_config["fmt"], use_colors=formatter_config["use_colors"]
    )

    for prefix, color in [("Engine:", "\x1b[36m"), ("Runtime:", "\x1b[35m")]:
        record = logging.LogRecord(
            "glassbox", logging.DEBUG, __file__, 0, f"{prefix} Model %s", ("gpt2",),
            None,
        )
        label = f"{color}{prefix}\x1b[0m" if is_terminal else prefix
        output = formatter.format(record)
        assert output.endswith(f"{label} Model gpt2")
        assert record.message == f"{prefix} Model gpt2"
        if not is_terminal:
            assert "\x1b[" not in output
