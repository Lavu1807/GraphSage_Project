import json
import logging
from datetime import datetime


class JSONFormatter(logging.Formatter):
    """Formats logs as JSON including execution_id for correlation."""

    def format(self, record):
        log_obj = {
            "timestamp": datetime.fromtimestamp(record.created).isoformat(),
            "module": record.module,
            "function": record.funcName,
            "level": record.levelname,
            "execution_id": getattr(record, "execution_id", "GLOBAL"),
            "message": record.getMessage(),
        }
        if record.exc_info:
            log_obj["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_obj)


class StructuredFormatter(logging.Formatter):
    """Human-readable structured formatter."""

    def format(self, record):
        exec_id = getattr(record, "execution_id", "GLOBAL")
        time_str = datetime.fromtimestamp(record.created).isoformat(
            sep=" ", timespec="milliseconds"
        )
        msg = f"[{time_str}] [{record.levelname:^8}] [{exec_id}] [{record.module}:{record.funcName}] - {record.getMessage()}"
        if record.exc_info:
            msg += "\n" + self.formatException(record.exc_info)
        return msg
