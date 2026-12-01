from copy import copy
from logging import LogRecord

from uvicorn.logging import DefaultFormatter


_PREFIX_COLORS = {"Engine": "\x1b[36m", "Runtime": "\x1b[35m"}
_RESET_COLOR = "\x1b[0m"


class ComponentFormatter(DefaultFormatter):
    """Color the component prefix alongside Uvicorn's log level."""

    def formatMessage(self, record: LogRecord) -> str:
        if self.use_colors:
            prefix, colon, message = record.message.partition(":")
            color = _PREFIX_COLORS.get(prefix)
            if colon and color is not None:
                record = copy(record)
                record.message = f"{color}{prefix}{colon}{_RESET_COLOR}{message}"
        return super().formatMessage(record)
