import logging
import logging.config
import traceback

import yaml

from utils.config_loader import resolve_path


class ApplicationLoggerFilter(logging.Filter):
    namespaces = ("evaluation", "pipelines", "rag", "utils")

    def filter(self, record):
        return record.name in ("__main__", "main") or any(
            record.name == namespace or record.name.startswith(namespace + ".")
            for namespace in self.namespaces
        )


class SafeExceptionFormatter(logging.Formatter):
    def format(self, record):
        if record.exc_info:
            record.exc_text = self.formatException(record.exc_info)
        elif record.exc_text:
            record.exc_text = "[exception details omitted]"
        return super().format(record)

    def formatException(self, exc_info):
        frames = traceback.extract_tb(exc_info[2])
        stack = [
            f"  in {frame.name}, line {frame.lineno}"
            for frame in frames
        ]
        return "\n".join(
            ["Traceback (exception details omitted):"]
            + stack
            + [exc_info[0].__name__]
        )


def setup_logging(
    config_path: str = "config/logging.yaml",
) -> None:

    path = resolve_path(config_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Logging configuration not found: {path}"
        )

    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("Invalid logging configuration")

    formatter = config.get("formatters", {}).get("standard")
    if formatter is not None and "()" not in formatter and "class" not in formatter:
        formatter["()"] = SafeExceptionFormatter

    for handler in config.get("handlers", {}).values():

        if "filename" in handler:
            log_path = resolve_path(handler["filename"])
            log_path.parent.mkdir(
                parents=True,
                exist_ok=True,
            )
            handler["filename"] = str(log_path)

    logging.config.dictConfig(config)